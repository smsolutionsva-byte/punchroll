/**
 * Finds the beat: the tempo whose sixteenth-note grid the notes line up with
 * best. Returns null when nothing fits well, as with free or live timing.
 */
export function findTempo(notes) {
  const times = notes.map((n) => n.start);
  if (times.length < 16) return null;
  const weights = notes.map((n) => n.velocity);
  const total = weights.reduce((a, b) => a + b, 0);

  const fit = (bpm, count, perBeat) => {
    let x = 0, y = 0;
    const turn = (2 * Math.PI * bpm * perBeat) / 60;
    for (let i = 0; i < count; i++) {
      x += weights[i] * Math.cos(turn * times[i]);
      y += weights[i] * Math.sin(turn * times[i]);
    }
    return Math.hypot(x, y);
  };
  const score = (bpm, count) => fit(bpm, count, 4) + 0.5 * fit(bpm, count, 2) + 0.5 * fit(bpm, count, 1);

  // Search the opening coarsely, then sharpen on longer and longer stretches.
  const countWithin = (seconds) => {
    const n = times.findIndex((t) => t > times[0] + seconds);
    return n < 0 ? times.length : Math.max(16, n);
  };
  let best = 0, bestScore = -1;
  const search = (from, to, step, count) => {
    bestScore = -1;
    for (let bpm = from; bpm <= to; bpm += step) {
      const s = score(bpm, count);
      if (s > bestScore) { bestScore = s; best = bpm; }
    }
  };
  search(75, 175, 0.1, countWithin(20));
  for (const [seconds, width, step] of [[60, 0.4, 0.02], [Infinity, 0.1, 0.005]]) {
    search(best - width, best + width, step, countWithin(seconds));
  }
  if (fit(best, times.length, 4) < 0.55 * total) return null;
  return Math.abs(best - Math.round(best)) < 0.06 ? Math.round(best) : Number(best.toFixed(2));
}
