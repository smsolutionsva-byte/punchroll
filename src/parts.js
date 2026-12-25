// A part is one instrument's worth of the song: what was heard, the notes found
// in it, and how it should be played back.
import { bassFrames, findBass } from './bass.js';
import { drumFrames, findDrums } from './drums.js';
import { cleanNotes, extractNotes, findOnsetPeaks, KEYS, removeShadows, SECONDS_PER_FRAME } from './extract.js';
import { DRUM_FAMILY, familyOf, instrumentById } from './instruments.js';
import { pitchRange } from './roll.js';
import { Tape, TAPE_RATE } from './tape.js';
import { createTranscription, MODEL_RATE } from './transcribe.js';

function createPart(id, label, kind, instrumentId, source, tape) {
  return {
    id, label, kind, source, tape,
    instrument: instrumentById(instrumentId),
    get paper() { return familyOf(this.instrument).paper; },
    volume: 1, sensitivity: 50, shortest: 120,
    voice: null, notes: [], range: [48, 72],
    lowest: 0, heard: null,
  };
}

/** The whole song as one part. */
export function singlePart(tape, mono) {
  const part = createPart('song', 'Notes', 'notes', 'acoustic_grand_piano', 'notes', tape);
  part.heard = createTranscription(mono);
  return [part];
}

/** Empty parts for a song about to be split. */
export function splitParts(length) {
  const drums = createPart('drums', 'Drums', 'drums', DRUM_FAMILY.instruments[0].id, 'notes', new Tape(length));
  drums.heard = emptyFeatures(['kick', 'snare', 'hat', 'body'], drumFrames(length));
  const bass = createPart('bass', 'Bass', 'bass', 'bass808', 'notes', new Tape(length));
  bass.heard = emptyFeatures(['level', 'pitch'], bassFrames(Math.floor(length / 8)));
  const melody = createPart('other', 'Melody', 'notes', 'cowbell', 'notes', new Tape(length));
  const vocals = createPart('vocals', 'Vocals', 'notes', 'choir_aahs', 'real', new Tape(length));
  melody.lowest = 45; // below this it's bass that slipped through
  vocals.lowest = 40;
  for (const part of [melody, vocals]) {
    part.mono = new Float32Array(Math.floor(length / 2));
    part.heard = createTranscription(part.mono);
  }
  return [drums, bass, melody, vocals];
}

function emptyFeatures(names, count) {
  return { done: 0, tracks: Object.fromEntries(names.map((n) => [n, new Float32Array(count)])) };
}

export function addFeatures(part, { from, ...tracks }) {
  for (const [name, values] of Object.entries(tracks)) {
    const track = part.heard.tracks[name];
    track.set(values.subarray(0, track.length - from), from);
    part.heard.done = Math.min(track.length, from + values.length);
  }
}

/** Halves the sample rate for the note model, smoothing first so nothing aliases. */
export function fillMono(part, start, end) {
  const [l, r] = part.tape.channels;
  const at = (i) => ((l[i] ?? 0) + (r[i] ?? 0)) / 65536;
  const last = Math.min(part.mono.length, end >> 1);
  for (let i = Math.max(0, (start >> 1) - 2); i < last; i++) {
    const m = 2 * i;
    part.mono[i] = 0.5 * at(m) + 0.28125 * (at(m - 1) + at(m + 1)) - 0.03125 * (at(m - 3) + at(m + 3));
  }
}

/** Works out the part's notes from everything heard so far. */
export function findNotes(part) {
  const sensitivity = part.sensitivity / 100;
  const { heard } = part;
  if (part.kind === 'notes') {
    const frames = heard.frames.subarray(0, heard.done * KEYS);
    const onsets = heard.onsets.subarray(0, heard.done * KEYS);
    if (part.peaksFor !== heard.done) { part.peaks = findOnsetPeaks(frames, onsets); part.peaksFor = heard.done; }
    const settings = {
      onsetThreshold: 0.85 - 0.7 * sensitivity, // 50% gives Basic Pitch's own defaults
      frameThreshold: 0.5 - 0.4 * sensitivity,
      minFrames: Math.round(part.shortest / 1000 / SECONDS_PER_FRAME),
    };
    const notes = cleanNotes(extractNotes(frames, part.peaks, settings), onsets, settings);
    part.notes = removeShadows(notes.filter((n) => n.pitch >= part.lowest));
  } else {
    const heardSoFar = Object.fromEntries(Object.entries(heard.tracks).map(([k, v]) => [k, v.subarray(0, heard.done)]));
    part.notes = part.kind === 'drums'
      ? findDrums(heardSoFar, TAPE_RATE, { sensitivity })
      : findBass(heardSoFar, { sensitivity, minDuration: part.shortest / 1500 });
  }
  // Splitting leaves faint traces of other parts behind; those aren't notes.
  part.notes = part.notes.filter((n) => part.tape.peakBetween(n.start, n.start + Math.max(0.06, n.duration)) > 0.03);
  part.range = pitchRange(part.notes, part.id === 'song' ? 24 : 14);
}

export { MODEL_RATE };
