import { playNote } from './sampler.js';
import { TAPE_RATE } from './tape.js';

const LOOKAHEAD = 1.5; // enough to survive slowed-down timers in a background tab
const BLOCK = TAPE_RATE / 2;

/** How loud a part's notes should be: matched to the audio they replace. */
export const notesGain = (part) =>
  (part.voice?.gain ?? 1) * Math.min(2, Math.max(0.5, (part.tape?.loudness || 0.5) / 0.5)) * part.volume;

/**
 * Plays every part in lockstep: its notes, its real audio, or both.
 * A part is { notes, voice, tape, source: 'notes'|'real'|'both'|'off', volume }.
 */
export class Player {
  constructor(onChange) {
    this.onChange = onChange;
    this.parts = [];
    this.original = null; // Tape of the untouched song
    this.comparing = false;
    this.position = 0;
    this.duration = 0;
    this.ready = 0; // seconds available so far
    this.playing = false;
    this.waiting = false; // reached the end of what's ready
  }

  context() {
    if (!this.ctx) {
      this.ctx = new AudioContext({ sampleRate: TAPE_RATE });
      // Four parts at once can overshoot: squeeze the peaks, then round off what's left.
      this.output = this.ctx.createDynamicsCompressor();
      this.output.threshold.value = -14;
      this.output.ratio.value = 6;
      this.output.attack.value = 0.002;
      this.output.release.value = 0.15;
      const trim = this.ctx.createGain();
      trim.gain.value = 0.35; // the curve below spans -2 to 2
      const limiter = this.ctx.createWaveShaper();
      limiter.curve = Float32Array.from({ length: 2049 }, (_, i) => {
        const x = (i / 1024 - 1) * 2;
        const a = Math.abs(x);
        return Math.sign(x) * (a < 0.7 ? a : 0.7 + 0.28 * Math.tanh((a - 0.7) / 0.28));
      });
      this.master = this.ctx.createGain();
      this.master.connect(this.output);
      this.output.connect(trim).connect(limiter).connect(this.ctx.destination);
      this.originalBus = this.ctx.createGain();
      this.originalBus.connect(this.ctx.destination);
      this.buses = new Map();
    }
    return this.ctx;
  }

  busesFor(part) {
    if (!this.buses.has(part)) {
      const bus = { notes: this.ctx.createGain(), real: this.ctx.createGain() };
      bus.notes.gain.value = bus.real.gain.value = 0;
      bus.notes.connect(this.master);
      bus.real.connect(this.master);
      this.buses.set(part, bus);
    }
    return this.buses.get(part);
  }

  setParts(parts, original) {
    this.pause();
    for (const bus of this.buses?.values() ?? []) { bus.notes.disconnect(); bus.real.disconnect(); }
    this.buses?.clear();
    this.parts = parts;
    this.original = original;
    this.comparing = false;
    this.position = 0;
    this.ready = 0;
  }

  /** Applies volumes and which source each part plays. */
  mix() {
    if (!this.ctx) return;
    const set = (gain, value) => gain.setTargetAtTime(value, this.ctx.currentTime, 0.015);
    set(this.originalBus.gain, this.comparing ? 0.9 : 0);
    // Without drums a mix is far quieter than the song, so bring it up to match.
    const hasDrums = this.parts.some((p) => p.kind === 'drums' && p.source !== 'off');
    set(this.master.gain, hasDrums ? 1 : 2.2);
    for (const part of this.parts) {
      const bus = this.busesFor(part);
      const plays = (kind) => !this.comparing && (part.source === kind || part.source === 'both');
      set(bus.notes.gain, plays('notes') ? notesGain(part) : 0);
      set(bus.real.gain, plays('real') ? part.volume * (part.source === 'both' ? 0.7 : 1) : 0);
    }
  }

  get time() {
    if (!this.playing || this.waiting) return this.position;
    return Math.min(this.ready, Math.max(this.position, this.ctx.currentTime - this.zero));
  }

  async play() {
    if (this.playing && !this.waiting) return;
    const ctx = this.context();
    this.playing = true;
    this.waiting = false;
    await ctx.resume();
    if (!this.playing) return; // paused while the audio device was waking up
    if (this.position >= this.duration - 0.05) this.position = 0;
    this.zero = ctx.currentTime + 0.08 - this.position;
    this.sources = new Set();
    this.notesUntil = this.position;
    this.sampleAt = Math.round(this.position * TAPE_RATE);
    this.mix();
    this.schedule(this.position);
    clearInterval(this.timer);
    this.timer = setInterval(() => this.tick(), 100);
    this.onChange();
  }

  tick() {
    if (this.waiting) return;
    if (this.time < this.ready) { this.schedule(); return; }
    const finished = this.ready >= this.duration - 0.05;
    this.position = this.ready;
    this.stopSources();
    if (finished) this.pause();
    else this.waiting = true;
    this.onChange();
  }

  /** More of the song has arrived. */
  extend(ready) {
    this.ready = ready;
    if (this.waiting) this.play();
  }

  track(source) {
    this.sources.add(source);
    source.addEventListener('ended', () => this.sources.delete(source));
  }

  schedule(resumeFrom = -1) {
    const now = this.ctx.currentTime;
    const until = Math.min(this.ready, now - this.zero + LOOKAHEAD);
    for (const part of this.parts) {
      if (!part.voice) continue;
      const { notes: output } = this.busesFor(part);
      for (const note of part.notes) {
        if (note.start >= until) break;
        const cutIn = note.start < resumeFrom && note.start + note.duration > resumeFrom && !part.voice.instrument.kit;
        if (note.start < this.notesUntil && !cutIn) continue;
        const offset = cutIn ? resumeFrom - note.start : 0;
        const when = Math.max(now, this.zero + note.start + offset);
        playNote(this.ctx, output, part.voice, note, when, offset).forEach((s) => this.track(s));
      }
    }
    this.notesUntil = Math.max(this.notesUntil, until);

    // Real audio goes out in back-to-back blocks, so it can start before the song is finished.
    const lastSample = Math.floor(until * TAPE_RATE);
    while (this.sampleAt < lastSample) {
      const size = Math.min(BLOCK, lastSample - this.sampleAt);
      const when = this.zero + this.sampleAt / TAPE_RATE;
      const tapes = this.parts.filter((p) => p.tape).map((p) => [p.tape, this.busesFor(p).real]);
      if (this.original) tapes.push([this.original, this.originalBus]);
      for (const [tape, output] of tapes) {
        if (this.sampleAt >= tape.length) continue;
        const source = this.ctx.createBufferSource();
        source.buffer = tape.read(this.sampleAt, size);
        source.connect(output);
        source.start(Math.max(now, when));
        this.track(source);
      }
      this.sampleAt += size;
    }
  }

  stopSources() {
    for (const s of this.sources ?? []) s.stop();
    this.sources = new Set();
  }

  pause() {
    if (!this.playing) return;
    this.position = this.time;
    this.playing = this.waiting = false;
    clearInterval(this.timer);
    this.stopSources();
    this.onChange();
  }

  /** Applies a change, carrying on from the same spot if it was playing. */
  restart(change) {
    const was = this.playing;
    this.pause();
    change();
    if (was) this.play();
  }

  seek(time) {
    this.restart(() => { this.position = Math.min(this.ready, Math.max(0, time)); });
  }
}
