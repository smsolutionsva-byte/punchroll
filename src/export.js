import midiPkg from '@tonejs/midi';
const { Midi } = midiPkg;

/** @param parts {{ label, notes, instrument }[]}: one MIDI track each */
export function partsToMidi(parts, { name = '', bpm = 120 } = {}) {
  const midi = new Midi();
  midi.header.setTempo(bpm);
  midi.header.name = name;
  let channel = 0;
  for (const { label, notes, instrument } of parts) {
    const track = midi.addTrack();
    track.name = label;
    if (instrument.kit) track.channel = 9; // General MIDI keeps this one for drums
    else {
      if (channel === 9) channel++;
      track.channel = channel++;
    }
    track.instrument.number = instrument.program;
    for (const n of notes) {
      track.addNote({ midi: n.pitch, time: n.start, duration: n.duration, velocity: n.velocity });
    }
  }
  return midi.toArray();
}

/** 16-bit PCM WAV, scaled so the loudest sample sits just under full volume. */
export function audioToWav(channels, sampleRate) {
  const length = channels[0].length;
  const bytes = length * channels.length * 2;
  const view = new DataView(new ArrayBuffer(44 + bytes));
  const text = (at, s) => [...s].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
  text(0, 'RIFF'); view.setUint32(4, 36 + bytes, true); text(8, 'WAVEfmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, channels.length, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * channels.length * 2, true);
  view.setUint16(32, channels.length * 2, true); view.setUint16(34, 16, true);
  text(36, 'data'); view.setUint32(40, bytes, true);

  let peak = 0;
  for (const c of channels) for (let i = 0; i < length; i++) peak = Math.max(peak, Math.abs(c[i]));
  const gain = peak > 0 ? (0.95 * 32767) / peak : 0;
  let at = 44;
  for (let i = 0; i < length; i++) {
    for (const c of channels) { view.setInt16(at, Math.round(c[i] * gain), true); at += 2; }
  }
  return new Uint8Array(view.buffer);
}
