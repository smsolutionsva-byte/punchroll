// Takes a song through the splitter a stretch at a time and joins the results.
export const SPLIT_RATE = 44100;
export const STEMS = ['drums', 'bass', 'other', 'vocals']; // the model's output order

export const SEGMENT = 485100; // 11 s
const EDGE = 11025; // the model is least sure at the ends of a segment: skip them
const FADE = 44100;
const STEP = SEGMENT - 2 * EDGE - FADE;

/**
 * Segments overlap and crossfade; each finished stretch is handed over straight
 * away so it can be used while the rest runs.
 * @param separate takes left and right, resolves to [left, right] for each stem
 * @param onPiece ({ start, end, stems: { drums: [left, right], ... }, progress })
 */
export async function splitAudio([left, right], separate, onPiece) {
  const length = left.length;
  let mean = 0;
  for (let i = 0; i < length; i++) mean += (left[i] + right[i]) / 2;
  mean /= length;
  let variance = 0;
  for (let i = 0; i < length; i++) variance += ((left[i] + right[i]) / 2 - mean) ** 2;
  const spread = Math.sqrt(variance / length) + 1e-8;

  const count = length <= SEGMENT ? 1 : Math.ceil((length - SEGMENT) / STEP) + 1;
  let tails = null; // the previous segment's last second, waiting to be crossfaded
  for (let k = 0; k < count; k++) {
    const offset = k * STEP;
    const size = Math.min(SEGMENT, length - offset);
    const input = [left, right].map((c) => {
      const x = new Float32Array(size);
      for (let i = 0; i < size; i++) x[i] = (c[offset + i] - mean) / spread;
      return x;
    });
    const output = await separate(...input);

    const last = k === count - 1;
    const from = k === 0 ? 0 : EDGE;
    const to = last ? size : STEP + EDGE;
    const stems = {};
    const nextTails = {};
    STEMS.forEach((stem, s) => {
      const audio = output[s];
      for (const channel of audio) for (let i = 0; i < size; i++) channel[i] *= spread;
      stems[stem] = audio.map((channel, c) => {
        const piece = channel.slice(from, to);
        for (let i = 0; tails && i < Math.min(FADE, piece.length); i++) {
          const mix = i / FADE;
          piece[i] = piece[i] * mix + tails[stem][c][i] * (1 - mix);
        }
        return piece;
      });
      if (!last) nextTails[stem] = audio.map((channel) => channel.slice(to, to + FADE));
    });
    tails = nextTails;
    await onPiece({ start: offset + from, end: offset + to, stems, progress: (k + 1) / count });
  }
}
