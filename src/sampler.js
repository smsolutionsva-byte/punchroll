import { KITS, PITCHED } from './synths.js';

// Plays notes with recorded samples of a General MIDI instrument, or generated sounds.
const SOURCE = 'https://gleitz.github.io/midi-js-soundfonts/FluidR3_GM';
const NOTE_NAMES = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B'];
const noteName = (pitch) => NOTE_NAMES[pitch % 12] + (Math.floor(pitch / 12) - 1);

// Samples are about 3 s long. Held notes on sustaining instruments repeat this
// stretch from the middle of the sample, crossfaded so the joins don't click.
const HOLD_FROM = 0.7;
const HOLD_TO = 2.3;
const FADE = 0.25;

const files = new Map();
function loadFile(instrument) {
  if (!files.has(instrument.file)) {
    const promise = fetch(`${SOURCE}/${instrument.file}-mp3.js`)
      .then((r) => {
        if (!r.ok) throw new Error(`Sample download failed (${r.status})`);
        return r.text();
      })
      .then((text) => {
        const encoded = new Map();
        for (const [, name, data] of text.matchAll(/"([A-G]b?\d)":\s*"data:audio\/mp3;base64,([^"]+)"/g)) {
          encoded.set(name, data);
        }
        return { encoded, decoding: new Map(), buffers: new Map() };
      });
    promise.catch(() => files.delete(instrument.file));
    files.set(instrument.file, promise);
  }
  return files.get(instrument.file);
}

const generated = new Map(); // instrument id -> pitch -> AudioBuffer
function generate(instrument, pitches) {
  if (!generated.has(instrument.id)) generated.set(instrument.id, new Map());
  const buffers = generated.get(instrument.id);
  const kit = KITS[instrument.kit];
  for (const pitch of kit ? Object.keys(kit).map(Number) : new Set(pitches)) {
    if (buffers.has(pitch)) continue;
    const data = kit ? kit[pitch]() : PITCHED[instrument.synth](pitch);
    const buffer = new AudioBuffer({ length: data.length, sampleRate: 44100 });
    buffer.copyToChannel(data, 0);
    buffers.set(pitch, buffer);
  }
  return buffers;
}

/** Gets an instrument ready to play the given pitches, downloading it if needed. */
export async function loadInstrument(instrument, pitches) {
  if (instrument.synth || instrument.kit) {
    return { instrument, buffers: generate(instrument, pitches), gain: 0.4 };
  }
  const { encoded, decoding, buffers } = await loadFile(instrument);
  const decoder = new OfflineAudioContext(1, 1, 44100);
  await Promise.all([...new Set(pitches)].map((pitch) => {
    // Two parts can ask for the same instrument at once: share the work.
    if (!decoding.has(pitch)) {
      const data = encoded.get(noteName(pitch));
      if (!data) return undefined;
      const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
      decoding.set(pitch, decoder.decodeAudioData(bytes.buffer).then((buffer) => buffers.set(pitch, buffer)));
    }
    return decoding.get(pitch);
  }));
  return { instrument, buffers, gain: 0.4 / averagePeak(buffers) };
}

// Sample sets are recorded at very different levels, so even them out.
function averagePeak(buffers) {
  let sum = 0;
  for (const buffer of buffers.values()) {
    const data = buffer.getChannelData(0);
    let peak = 0;
    for (let i = 0; i < data.length; i += 4) peak = Math.max(peak, Math.abs(data[i]));
    sum += peak;
  }
  return Math.max(0.02, sum / buffers.size || 0);
}

/**
 * Schedules one note. `offset` skips into the note when playback starts midway.
 * Returns the audio sources so the caller can stop them.
 */
export function playNote(ctx, output, { instrument, buffers }, note, when, offset = 0) {
  const buffer = buffers.get(note.pitch);
  if (!buffer) return [];
  // Drum hits always ring out in full, however short the note.
  const length = (instrument.kit ? buffer.duration : note.duration) - offset;
  const release = instrument.sustain ? 0.12 : 0.3;
  const end = when + length;

  const envelope = ctx.createGain();
  const level = 0.15 + 0.85 * note.velocity;
  envelope.gain.setValueAtTime(offset > 0 ? 0 : level, when);
  if (offset > 0) envelope.gain.linearRampToValueAtTime(level, when + 0.01);
  envelope.gain.setValueAtTime(level, Math.max(end, when + 0.01));
  envelope.gain.linearRampToValueAtTime(0, Math.max(end, when + 0.01) + release);
  envelope.connect(output);

  const sources = [];
  const grain = (at, from, until, fadeIn, fadeOut) => {
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    const gain = ctx.createGain();
    if (fadeIn) {
      gain.gain.setValueAtTime(0, at);
      gain.gain.linearRampToValueAtTime(1, at + FADE);
    }
    if (fadeOut) {
      gain.gain.setValueAtTime(1, until - FADE);
      gain.gain.linearRampToValueAtTime(0, until);
    }
    source.connect(gain).connect(envelope);
    source.start(at, from);
    source.stop(until);
    sources.push(source);
  };

  const stopAt = end + release + 0.02;
  if (!instrument.sustain || length + release <= HOLD_TO) {
    if (offset < buffer.duration) grain(when, instrument.sustain ? 0 : offset, stopAt, false, false);
  } else {
    let at = when;
    let from = 0;
    while (at < end + release) {
      const until = at + (HOLD_TO - from);
      const last = until >= end + release;
      grain(at, from, last ? stopAt : until, at > when, !last);
      at = until - FADE;
      from = HOLD_FROM;
    }
  }
  const last = sources.at(-1);
  if (last) last.onended = () => envelope.disconnect();
  return sources;
}

/**
 * Adds the notes to a stereo pair of channels. Browsers slow down sharply when one
 * offline context holds thousands of notes, so render short stretches and add
 * them together.
 */
export async function renderNotes(channels, rate, voice, notes, gain) {
  const stretch = 5; // seconds
  const endOf = (n) => n.start + n.duration + 0.5;
  const total = channels[0].length;
  for (let i = 0; i < notes.length;) {
    const from = Math.floor(notes[i].start / stretch) * stretch;
    const group = [];
    while (i < notes.length && notes[i].start < from + stretch) group.push(notes[i++]);
    const seconds = Math.max(...group.map(endOf)) - from;
    const ctx = new OfflineAudioContext(2, Math.ceil(seconds * rate), rate);
    const level = ctx.createGain();
    level.gain.value = gain;
    level.connect(ctx.destination);
    for (const note of group) playNote(ctx, level, voice, note, note.start - from);
    const part = await ctx.startRendering();
    channels.forEach((channel, c) => {
      const data = part.getChannelData(c);
      const at = from * rate;
      for (let k = 0; k < data.length && at + k < total; k++) channel[at + k] += data[k];
    });
  }
}
