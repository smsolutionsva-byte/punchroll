// Draws the player-piano roll: paper feeding right to left into the keys, with
// a hole punched for each note. A split song gets one strip of paper per part.
import { CLAP, DRUM_NAMES, HAT, KICK, OPEN_HAT, SNARE } from './drums.js';

const CASE = '#221c58';
const PIXELS_PER_SECOND = 110;
const isBlack = (pitch) => [1, 3, 6, 8, 10].includes(pitch % 12);

const FONT = {
  D: ['1111.', '1...1', '1...1', '1...1', '1...1', '1...1', '1111.'],
  R: ['1111.', '1...1', '1...1', '1111.', '1.1..', '1..1.', '1...1'],
  O: ['.111.', '1...1', '1...1', '1...1', '1...1', '1...1', '.111.'],
  P: ['1111.', '1...1', '1...1', '1111.', '1....', '1....', '1....'],
  A: ['.111.', '1...1', '1...1', '11111', '1...1', '1...1', '1...1'],
  S: ['.1111', '1....', '1....', '.111.', '....1', '....1', '1111.'],
  N: ['1...1', '11..1', '1.1.1', '1.1.1', '1..11', '1...1', '1...1'],
  G: ['.1111', '1....', '1....', '1..11', '1...1', '1...1', '.111.'],
  ' ': ['..', '..', '..', '..', '..', '..', '..'],
};

function fit(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const { clientWidth: w, clientHeight: h } = canvas;
  const pw = Math.round(w * ratio), ph = Math.round(h * ratio);
  if (canvas.width !== pw || canvas.height !== ph) { canvas.width = pw; canvas.height = ph; }
  const c = canvas.getContext('2d');
  c.setTransform(ratio, 0, 0, ratio, 0, 0);
  c.clearRect(0, 0, w, h);
  return { c, w, h };
}

function hole(c, x, y, w, h) {
  c.beginPath();
  c.roundRect(x, y, Math.max(w, h), h, h / 2);
  c.fill();
}

function drawPaper(c, x, y, w, h, paper, shift = 0, small = false) {
  if (w <= 0) return;
  c.fillStyle = paper;
  c.fillRect(x, y, w, h);
  // Sprocket holes along both edges move with the paper.
  c.fillStyle = CASE;
  const gap = small ? 18 : 26;
  const inset = small ? 5 : 9;
  for (let px = x + gap - (((shift % gap) + gap) % gap); px < x + w; px += gap) {
    c.beginPath();
    c.arc(px, y + inset, small ? 2 : 3.5, 0, 7);
    c.arc(px, y + h - inset, small ? 2 : 3.5, 0, 7);
    c.fill();
  }
}

export function drawBlank(canvas, paper, dragging) {
  const { c, w, h } = fit(canvas);
  drawPaper(c, 0, 0, w, h, paper);
  const lines = w > 720 ? ['DROP A SONG'] : ['DROP', 'A SONG'];
  const widthOf = (line) => [...line].reduce((n, ch) => n + FONT[ch][0].length + 1, -1);
  const columns = Math.max(...lines.map(widthOf));
  const rows = lines.length * 7 + (lines.length - 1) * 2;
  const cell = Math.min((w * 0.86) / columns, (h - 60) / rows);
  const size = cell * 0.74;
  c.fillStyle = dragging ? '#fff' : CASE;
  let y = (h - rows * cell) / 2;
  for (const line of lines) {
    let x = Math.max((w - columns * cell) / 2, 0);
    for (const ch of line) {
      const glyph = FONT[ch];
      glyph.forEach((row, r) => {
        for (const run of row.matchAll(/1+/g)) {
          hole(c, x + run.index * cell, y + r * cell, (run[0].length - 1) * cell + size, size);
        }
      });
      x += (glyph[0].length + 1) * cell;
    }
    y += 9 * cell;
  }
}

/** A song that's open but not read yet: its whole shape, printed across the paper. */
export function drawWave(canvas, paper, tape, seconds) {
  const { c, w, h } = fit(canvas);
  drawPaper(c, 0, 0, w, h, paper);
  c.fillStyle = CASE;
  const gap = 9, margin = Math.max(24, w * 0.04);
  const bars = Math.floor((w - margin * 2) / gap);
  for (let i = 0; i < bars; i++) {
    const peak = tape.peakBetween((i / bars) * seconds, ((i + 1) / bars) * seconds);
    const tall = Math.max(5, peak * (h - 90));
    c.beginPath();
    c.roundRect(margin + i * gap, (h - tall) / 2, 5, tall, 2.5);
    c.fill();
  }
}

export function pitchRange(notes, least = 24) {
  let low = 127, high = 0;
  for (const n of notes) { low = Math.min(low, n.pitch); high = Math.max(high, n.pitch); }
  if (low > high) return [48, 48 + least];
  const spare = Math.max(0, least - (high - low));
  return [low - 1 - Math.floor(spare / 2), high + 1 + Math.ceil(spare / 2)];
}

const DRUM_ROWS = [OPEN_HAT, HAT, CLAP, SNARE, KICK];

/** Where each strip sits. Drums need fewer rows, so they get a thinner one. */
export function laneLayout(parts, height) {
  const gap = parts.length > 1 ? 6 : 0;
  const share = parts.map((p) => (p.kind === 'drums' ? 0.75 : p.id === 'other' ? 1.3 : 1));
  const total = share.reduce((a, b) => a + b, 0);
  let y = 0;
  return share.map((s) => {
    const lane = { y, h: ((height - gap * (parts.length - 1)) * s) / total };
    y += lane.h + gap;
    return lane;
  });
}

function drawKeys(c, y, keys, [low, high], rowOf, step, sounding, paper) {
  c.fillStyle = '#f1efff';
  c.fillRect(0, y, keys - 6, (high - low + 1) * step);
  const row = (p, width) => c.fillRect(0, rowOf(p), width, step);
  for (let p = low; p <= high; p++) {
    if (sounding.has(p) && !isBlack(p)) { c.fillStyle = paper; row(p, keys - 6); }
    c.fillStyle = CASE;
    if (isBlack(p)) c.fillRect(0, rowOf(p) + step / 2 - 0.5, keys - 6, 1); // gap between the white keys
    else if (p % 12 === 0 || p % 12 === 5) c.fillRect(0, rowOf(p) + step - 0.5, keys - 6, 1);
  }
  for (let p = low; p <= high; p++) {
    if (!isBlack(p)) continue;
    c.fillStyle = sounding.has(p) ? paper : '#0f0b33';
    row(p, keys * 0.58);
  }
}

function drawDrumNames(c, keys, rowOf, step, sounding, paper) {
  c.textAlign = 'right';
  c.textBaseline = 'middle';
  c.font = `600 ${Math.min(13, step * 0.95)}px 'Gabarito Variable', sans-serif`;
  for (const pitch of DRUM_ROWS) {
    c.fillStyle = sounding.has(pitch) ? '#ffffff' : '#a9a1e6';
    c.fillText(DRUM_NAMES[pitch], keys - 12, rowOf(pitch) + step / 2 + 1);
  }
}

export function drawRoll(canvas, { parts, time, ready, playing }) {
  const { c, w, h } = fit(canvas);
  const keys = Math.max(64, Math.min(84, w * 0.16));
  const shift = time * PIXELS_PER_SECOND;
  const small = parts.length > 1;
  // The paper only exists as far as the song has been read.
  const paperEnd = Math.min(w, keys + (ready - time) * PIXELS_PER_SECOND);

  laneLayout(parts, h).forEach(({ y, h: height }, index) => {
    const part = parts[index];
    const { paper, notes, source, tape } = part;
    const drums = part.kind === 'drums';
    const live = playing && source !== 'off';
    c.globalAlpha = source === 'off' ? 0.3 : 1;
    drawPaper(c, keys, y, paperEnd - keys, height, paper, shift, small);

    const top = y + (small ? 11 : 20);
    const range = drums ? [0, DRUM_ROWS.length - 1] : part.range;
    const step = (height - 2 * (top - y)) / (range[1] - range[0] + 1);
    const rowOf = drums ? (p) => top + DRUM_ROWS.indexOf(p) * step : (p) => top + (range[1] - p) * step;
    const sounding = new Set();
    const size = Math.max(2.5, step * (drums ? 0.62 : 0.76));

    if (source === 'real' && tape) {
      // Playing the recording: show its shape instead of its notes.
      c.fillStyle = CASE;
      const middle = y + height / 2;
      for (let x = keys + 4 - (shift % 6); x < paperEnd; x += 6) {
        if (x < keys) continue;
        const tall = Math.max(2, tape.peakAt(time + (x - keys) / PIXELS_PER_SECOND) * (height - 26));
        c.beginPath();
        c.roundRect(x, middle - tall / 2, 3.5, tall, 1.75);
        c.fill();
      }
    } else {
      for (const n of notes) {
        const x = keys + n.start * PIXELS_PER_SECOND - shift;
        const length = drums ? size : n.duration * PIXELS_PER_SECOND - 2;
        if (x > paperEnd) break; // sorted by start
        if (x + length < keys) continue;
        const active = live && n.start <= time && n.start + n.duration > time;
        if (active) sounding.add(n.pitch);
        c.fillStyle = active ? (drums ? '#8f84ff' : '#ffffff') : CASE;
        hole(c, x, rowOf(n.pitch) + (step - size) / 2, length, size);
      }
    }

    // The keys sit on top, hiding paper that has already been played.
    c.fillStyle = CASE;
    c.fillRect(0, y, keys, height);
    if (drums) drawDrumNames(c, keys, rowOf, step, sounding, paper);
    else drawKeys(c, top, keys, range, rowOf, step, sounding, paper);
    c.globalAlpha = 1;
  });
}

export function drawMap(canvas, { parts, time, duration, ready }) {
  const { c, w, h } = fit(canvas);
  c.fillStyle = '#2a2368';
  c.fillRect(0, 0, w, h);
  c.fillStyle = '#332b78';
  c.fillRect(0, 0, (ready / duration) * w, h);
  const played = (time / duration) * w;
  laneLayout(parts, h - 6).forEach(({ y, h: height }, index) => {
    const { notes, paper, source, kind, range } = parts[index];
    const [low, high] = kind === 'drums' ? [KICK, OPEN_HAT] : range;
    const step = height / (high - low + 1);
    c.fillStyle = paper;
    for (const n of notes) {
      const x = (n.start / duration) * w;
      c.globalAlpha = source === 'off' ? 0.15 : x < played ? 1 : 0.55;
      c.fillRect(x, 3 + y + (high - n.pitch) * step, Math.max(1.5, (n.duration / duration) * w), Math.max(1.5, step));
    }
  });
  c.globalAlpha = 1;
  c.fillStyle = '#fff';
  c.fillRect(Math.min(w - 3, played), 0, 3, h);
}

export const secondsPerPixel = 1 / PIXELS_PER_SECOND;
