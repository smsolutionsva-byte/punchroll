import test from 'node:test';
import assert from 'node:assert/strict';
import midiPkg from '@tonejs/midi';
import { audioToWav, partsToMidi } from '../src/export.js';
import { DRUM_FAMILY, instrumentById, INSTRUMENTS, STYLES } from '../src/instruments.js';

const notes = [
  { pitch: 60, start: 0.013, duration: 0.5, velocity: 0.8 },
  { pitch: 64, start: 0.013, duration: 1.25, velocity: 0.4 },
  { pitch: 60, start: 65.5, duration: 0.2, velocity: 1 },
];

test('MIDI keeps the notes, timing and chosen instrument', () => {
  const violin = INSTRUMENTS.find((i) => i.file === 'violin');
  const midi = new midiPkg.Midi(partsToMidi([{ label: 'Violin', notes, instrument: violin }], { name: 'Song', bpm: 130 }));
  assert.equal(midi.tracks[0].instrument.name, 'violin');
  assert.equal(midi.tracks[0].notes.length, 3);
  notes.forEach((n, i) => {
    const got = midi.tracks[0].notes[i];
    assert.equal(got.midi, n.pitch);
    assert.ok(Math.abs(got.time - n.start) < 0.003);
    assert.ok(Math.abs(got.duration - n.duration) < 0.003);
    assert.ok(Math.abs(got.velocity - n.velocity) < 0.01);
  });
});

test('a split song gets a track per part, with drums on the drum channel', () => {
  const part = (label, id) => ({ label, notes, instrument: instrumentById(id) });
  const midi = new midiPkg.Midi(partsToMidi([part('Bass', 'bass808'), part('Drums', 'kit808'), part('Melody', 'cowbell')], { bpm: 130 }));
  assert.deepEqual(midi.tracks.map((t) => t.name), ['Bass', 'Drums', 'Melody']);
  assert.deepEqual(midi.tracks.map((t) => t.channel), [0, 9, 1]);
  assert.equal(Math.round(midi.header.tempos[0].bpm), 130);
});

test('styles only use instruments that exist', () => {
  for (const style of STYLES) for (const part of ['drums', 'bass', 'other', 'vocals']) {
    const instrument = instrumentById(style[part][0]);
    assert.ok(instrument, `${style.name} ${part}`);
    assert.equal(DRUM_FAMILY.instruments.includes(instrument), part === 'drums');
  }
});

test('every instrument has a distinct, valid General MIDI number', () => {
  const programs = INSTRUMENTS.map((i) => i.program);
  assert.equal(new Set(programs).size, programs.length);
  assert.ok(programs.every((p) => Number.isInteger(p) && p >= 0 && p < 128));
});

test('WAV has a correct header and is scaled without clipping', () => {
  const wav = audioToWav([Float32Array.of(0, 2, -1), Float32Array.of(0, 0, 0.5)], 44100);
  const view = new DataView(wav.buffer);
  assert.equal(wav.length, 44 + 12);
  assert.equal(view.getUint32(40, true), 12);
  assert.equal(view.getInt16(44 + 4, true), Math.round(0.95 * 32767));
  assert.equal(view.getInt16(44 + 8, true), Math.round(-0.475 * 32767));
});
