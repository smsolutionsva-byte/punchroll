/** Stereo audio at 44.1 kHz that can still be filling up while it plays. */
export const TAPE_RATE = 44100;
const PEAKS_PER_SECOND = 50;

export class Tape {
  constructor(length) {
    this.length = length;
    this.channels = [new Int16Array(length), new Int16Array(length)]; // half the memory of floats
    this.peaks = new Uint8Array(Math.ceil((length / TAPE_RATE) * PEAKS_PER_SECOND));
    this.loudness = 0;
  }

  static fromAudio(audio) {
    const tape = new Tape(audio.length);
    const get = (c) => Int16Array.from(audio.getChannelData(c), (v) => Math.max(-1, Math.min(1, v)) * 32767);
    const left = get(0);
    tape.write(0, [left, audio.numberOfChannels > 1 ? get(1) : left]);
    return tape;
  }

  write(at, [left, right]) {
    this.channels[0].set(left, at);
    this.channels[1].set(right, at);
    const step = TAPE_RATE / PEAKS_PER_SECOND;
    const last = Math.min(this.peaks.length, Math.ceil((at + left.length) / step));
    for (let p = Math.floor(at / step); p < last; p++) {
      let peak = 0;
      const end = Math.min(this.length, (p + 1) * step);
      for (let i = p * step; i < end; i += 6) peak = Math.max(peak, Math.abs(this.channels[0][i]));
      this.peaks[p] = peak >> 7;
    }
    // How loud this part gets, so its replacement can be set to match.
    const sorted = Uint8Array.from(this.peaks.subarray(0, last)).sort();
    this.loudness = sorted[Math.floor(0.95 * (sorted.length - 1))] / 255;
  }

  peakAt(seconds) {
    return (this.peaks[Math.floor(seconds * PEAKS_PER_SECOND)] ?? 0) / 255;
  }

  peakBetween(start, end) {
    let peak = 0;
    for (let p = Math.floor(start * PEAKS_PER_SECOND); p <= end * PEAKS_PER_SECOND; p++) peak = Math.max(peak, this.peaks[p] ?? 0);
    return peak / 255;
  }

  read(from, length) {
    const size = Math.max(1, Math.min(length, this.length - from));
    const buffer = new AudioBuffer({ length: size, numberOfChannels: 2, sampleRate: TAPE_RATE });
    this.channels.forEach((channel, c) => {
      const out = buffer.getChannelData(c);
      for (let i = 0; i < size; i++) out[i] = channel[from + i] / 32768;
    });
    return buffer;
  }

  addTo(channels, gain) {
    this.channels.forEach((channel, c) => {
      const out = channels[c];
      for (let i = 0; i < Math.min(out.length, channel.length); i++) out[i] += (channel[i] / 32768) * gain;
    });
  }
}
