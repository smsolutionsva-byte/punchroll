import '@fontsource-variable/gabarito';
import './style.css';
import { audioToWav, partsToMidi } from './export.js';
import { DRUM_FAMILY, FAMILIES, familyOf, instrumentById, INSTRUMENTS, STYLES } from './instruments.js';
import { isolate } from './isolate.js';
import { addFeatures, fillMono, findNotes, MODEL_RATE, singlePart, splitParts } from './parts.js';
import { notesGain, Player } from './player.js';
import { drawBlank, drawMap, drawRoll, drawWave, laneLayout, secondsPerPixel } from './roll.js';
import { loadInstrument, renderNotes } from './sampler.js';
import { Tape, TAPE_RATE } from './tape.js';
import { findTempo } from './tempo.js';
import { loadModel } from './transcribe.js';

const $ = (id) => document.getElementById(id);
const player = new Player(() => syncTransport());

const state = {
  phase: 'empty', // empty | choose | opening | working | ready
  name: '',
  audio: null, // the decoded song
  original: null, // the same song, ready to play and draw
  parts: [],
  selected: null,
  style: null,
  bpm: null,
  dragging: false,
};
let job = new AbortController(); // cancelled whenever another song is opened

function say(text, isError = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', isError);
}

function setPhase(phase) {
  state.phase = phase;
  const playable = phase === 'working' || phase === 'ready';
  $('intro').hidden = phase !== 'empty';
  $('choose').hidden = phase !== 'choose';
  $('controls').hidden = $('overview').hidden = !playable;
  $('roll').classList.toggle('ready', playable);
  $('roll').classList.toggle('tall', playable && state.parts.length > 1);
  $('save-midi').disabled = $('save-wav').disabled = phase !== 'ready';
}

// ---------- Opening a song ----------

async function openSong(blob, filename, mode) {
  job.abort();
  job = new AbortController();
  const { signal } = job;
  player.setParts([], null);
  Object.assign(state, { name: filename.replace(/\.[^.]+$/, ''), parts: [], style: null, bpm: null, audio: null, original: null });
  $('song').textContent = state.name;
  setPhase('opening');
  say('Opening the song…');
  try {
    const bytes = await blob.arrayBuffer();
    const audio = await new OfflineAudioContext(2, 1, TAPE_RATE).decodeAudioData(bytes);
    if (signal.aborted) return;
    state.audio = audio;
    state.original = Tape.fromAudio(audio);
    if (mode) read(mode);
    else { say(''); setPhase('choose'); getSplitter(); }
  } catch (error) {
    if (signal.aborted) return;
    console.error(error);
    $('song').textContent = '';
    setPhase('empty');
    say("That file isn't audio this browser can read. MP3, WAV, M4A, FLAC and OGG all work.", true);
  }
}

async function read(mode) {
  const { audio, original } = state;
  const { signal } = job;
  try {
    if (mode === 'full') await readFull(audio, original, signal);
    else await readSingle(audio, original, signal);
    if (signal.aborted) return;
    state.audio = null;
    finishReading();
  } catch (error) {
    if (signal.aborted) return;
    console.error(error);
    player.setParts([], null);
    state.parts = [];
    setPhase('choose');
    say('Reading that song failed. Close other heavy tabs or apps, then try again.', true);
  }
}

function begin(parts, original) {
  state.parts = parts;
  state.selected = parts.find((p) => p.id === 'other') ?? parts[0];
  player.setParts(parts, original);
  player.duration = original.length / TAPE_RATE;
  $('seek').max = player.duration;
  $('styles').hidden = parts.length === 1;
}

async function readSingle(audio, original, signal) {
  setPhase('opening');
  say('Getting ready to listen…');
  const ctx = new OfflineAudioContext(1, Math.ceil(audio.duration * MODEL_RATE), MODEL_RATE);
  const source = ctx.createBufferSource();
  source.buffer = audio;
  source.connect(ctx.destination);
  source.start();
  const mono = (await ctx.startRendering()).getChannelData(0);
  signal.throwIfAborted();

  begin(singlePart(original, mono), original);
  const [part] = state.parts;
  await part.heard.advance(mono.length, {
    signal,
    onStep: ({ progress }) => {
      arrived(progress * player.duration);
      say(`Punching the notes… ${Math.round(progress * 100)}%`);
    },
  });
}

let splitter;
let songsSplit = 0;
const splitterSettings = {
  weightsUrl: new URL(`${import.meta.env.BASE_URL}model/scnet/scnet.bin`, location.href).href,
  only: new URLSearchParams(location.search).get('engine'), // ?engine=cpu or gpu, for comparing them
};
/** Starting the splitter takes a few seconds the first time, so it's done while the song is being looked at. */
function getSplitter() {
  if (!splitter) {
    splitter = new Worker(new URL('./split/split.worker.js', import.meta.url), { type: 'module' });
    splitter.postMessage({ type: 'prepare', ...splitterSettings });
  }
  return splitter;
}

async function readFull(audio, original, signal) {
  setPhase('opening');
  say('Splitting the song into parts. The first stretch takes the longest…');
  const left = audio.getChannelData(0).slice();
  const right = audio.numberOfChannels > 1 ? audio.getChannelData(1).slice() : left.slice();
  begin(splitParts(audio.length), original);
  const [drums, bass, melody, vocals] = state.parts;

  const worker = getSplitter();
  const id = ++songsSplit;
  const started = performance.now();
  let queue = Promise.resolve();
  try {
    await new Promise((resolve, reject) => {
      signal.addEventListener('abort', () => reject(signal.reason));
      worker.onerror = (e) => reject(new Error(e.message || 'The splitter failed to start'));
      worker.onmessage = ({ data }) => {
        if (data.id !== id) return; // left over from the song before
        if (data.type === 'error') reject(new Error(data.message));
        else if (data.type === 'done') queue.then(resolve, reject);
        else queue = queue.then(() => addPiece(data));
        queue.catch(reject);
      };
      worker.postMessage({ type: 'split', id, left, right, ...splitterSettings }, [left.buffer, right.buffer]);
    });
  } catch (error) {
    if (signal.aborted) worker.postMessage({ type: 'cancel' });
    else { worker.terminate(); splitter = null; } // start fresh next time
    throw error;
  }

  async function addPiece({ start, end, audio: stems, progress, drums: hits, bass: line }) {
    signal.throwIfAborted();
    for (const part of state.parts) part.tape.write(start, stems[part.id]);
    addFeatures(drums, hits);
    addFeatures(bass, line);
    for (const part of [melody, vocals]) {
      const finished = end >= audio.length;
      fillMono(part, start, finished ? end : end - 8);
      await part.heard.advance(finished ? part.mono.length : (end >> 1) - 8, { signal });
    }
    arrived(end / TAPE_RATE);
    const left = ((performance.now() - started) / progress) * (1 - progress) / 1000;
    if (progress < 1) say(`Split ${Math.round(progress * 100)}%, about ${roughly(left)} to go. Press play to hear what's done.`);
  }
}

const roughly = (s) => (s < 90 ? `${Math.max(5, Math.round(s / 5) * 5)} seconds` : `${Math.round(s / 60)} minutes`);

/** Another stretch of the song is in: refresh the notes and let it be played. */
function arrived(ready) {
  for (const part of state.parts) { findNotes(part); loadVoice(part); }
  if (state.phase === 'opening') {
    setPhase('working');
    renderPanels();
    if (state.parts.length > 1) useStyle(STYLES[0]);
  }
  player.extend(ready);
}

function finishReading() {
  player.extend(player.duration);
  const beat = state.parts.filter((p) => p.kind !== 'notes').flatMap((p) => p.notes);
  const notes = (beat.length > 30 ? beat : state.parts.flatMap((p) => p.notes)).sort((a, b) => a.start - b.start);
  state.bpm = findTempo(notes);
  setPhase('ready');
  describe();
}

function describe() {
  if (state.phase !== 'ready') return;
  const count = state.parts.reduce((n, p) => n + p.notes.length, 0);
  $('save-midi').disabled = count === 0;
  if (!count) say('No notes found. Raise the sensitivity to pick up quieter ones.');
  else say(`${count.toLocaleString()} ${count === 1 ? 'note' : 'notes'}${state.bpm ? `, ${state.bpm} BPM` : ''}`);
}

// ---------- Instruments and styles ----------

async function loadVoice(part) {
  const { instrument } = part;
  try {
    const voice = await loadInstrument(instrument, part.notes.map((n) => n.pitch));
    if (part.instrument !== instrument) return true; // changed again meanwhile
    if (part.voice?.instrument !== instrument) player.restart(() => { part.voice = voice; });
    return true;
  } catch (error) {
    if (part.instrument !== instrument) return true;
    console.error(error);
    if (part.voice?.instrument !== instrument) player.restart(() => { part.voice = null; });
    say(`Couldn't download the ${instrument.label.toLowerCase()} sound. Check your connection, then pick it again. Saving MIDI still works.`, true);
    return false;
  }
}

async function setInstrument(part, instrument) {
  part.instrument = instrument;
  renderPanels();
  if (state.phase === 'ready' && !instrument.kit && !instrument.synth) say(`Fetching the ${instrument.label.toLowerCase()}…`);
  if (await loadVoice(part)) describe();
}

async function useStyle(style) {
  state.style = style;
  for (const part of state.parts) {
    const [id, source] = style[part.id];
    part.instrument = instrumentById(id);
    part.source = source;
  }
  player.mix();
  renderPanels();
  if (state.phase === 'ready') say(`Fetching the ${style.name.toLowerCase()} sounds…`);
  const loaded = await Promise.all(state.parts.map(loadVoice));
  if (state.style === style && loaded.every(Boolean)) describe();
}

// ---------- Panels ----------

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}
function radio(name, value, label, checked) {
  return el('label', {}, el('input', { type: 'radio', name, value, checked }), el('span', { textContent: label }));
}
const clear = (fieldset) => fieldset.querySelectorAll('label').forEach((l) => l.remove());

function renderPanels() {
  const { selected, parts } = state;
  if (!selected) return;
  // Rebuilding would drop keyboard focus, so put it back on the same control.
  const focused = document.activeElement?.closest?.('#parts, #families, #instruments, #style-list')
    ? [document.activeElement.name || document.activeElement.className, document.activeElement.value] : null;
  document.documentElement.style.setProperty('--paper', selected.kind === 'drums' ? '#c9c2ff' : selected.paper);

  $('style-list').replaceChildren(...STYLES.map((style) => {
    const button = el('button', { type: 'button', textContent: style.name, className: `style-${style.name}`, onclick: () => useStyle(style) });
    button.setAttribute('aria-pressed', state.style === style);
    return button;
  }));

  $('parts').replaceChildren(...parts.map((part) => {
    const name = el('button', { type: 'button', className: `name name-${part.id}`, onclick: () => select(part) },
      part.label, el('small', { textContent: part.instrument.label }));
    name.setAttribute('aria-pressed', part === selected);
    const source = el('fieldset', { className: 'source' }, el('legend', { className: 'offscreen', textContent: `What ${part.label.toLowerCase()} plays` }),
      ...[['notes', 'Notes'], ['real', 'Real'], ['both', 'Both'], ['off', 'Off']]
        .map(([value, label]) => radio(`source-${part.id}`, value, label, part.source === value)));
    source.addEventListener('change', (e) => {
      part.source = e.target.value;
      state.style = null;
      player.mix();
      renderPanels();
    });
    const volume = el('input', { type: 'range', min: 0, max: 1.5, step: 0.01, value: part.volume, name: `volume-${part.id}`, title: `${part.label} volume`, ariaLabel: `${part.label} volume` });
    volume.addEventListener('input', () => { part.volume = Number(volume.value); player.mix(); });
    const row = el('div', { className: `part${part === selected ? ' selected' : ''}${part.source === 'off' ? ' off' : ''}` }, name, source, volume);
    row.style.setProperty('--dye', part.paper);
    return row;
  }));

  const families = selected.kind === 'drums' ? [DRUM_FAMILY] : FAMILIES;
  const family = familyOf(selected.instrument);
  $('picker-title').textContent = parts.length > 1 ? `${selected.label} instrument` : 'Instrument';
  clear($('families'));
  if (families.length > 1) {
    $('families').append(...families.map((f) => {
      const label = radio('family', f.id, f.name, f === family);
      label.style.setProperty('--dye', f.paper);
      return label;
    }));
  }
  clear($('instruments'));
  $('instruments').append(...family.instruments.map((i) => radio('instrument', i.id, i.label, i === selected.instrument)));

  $('clean-title').textContent = parts.length > 1 ? `Clean up the ${selected.label.toLowerCase()}` : 'Clean up the notes';
  $('sensitivity').value = selected.sensitivity;
  $('shortest').value = selected.shortest;
  $('shortest-row').hidden = selected.kind === 'drums';
  showSliders();

  if (focused) {
    const [name, value] = focused;
    const again = [...document.querySelectorAll('#controls input, #controls button')]
      .find((n) => (n.name || n.className) === name && n.value === value);
    again?.focus({ preventScroll: true });
  }
}

function showSliders() {
  $('sensitivity-out').textContent = `${$('sensitivity').value}%`;
  $('shortest-out').textContent = `${$('shortest').value} ms`;
}

function select(part) {
  state.selected = part;
  renderPanels();
}

$('families').addEventListener('change', (e) => {
  state.style = null;
  setInstrument(state.selected, FAMILIES.find((f) => f.id === e.target.value).instruments[0]);
});
// `click` rather than `change`, so picking the same one again retries a failed download.
$('instruments').addEventListener('click', (e) => {
  if (e.target.name !== 'instrument') return;
  state.style = null;
  setInstrument(state.selected, instrumentById(e.target.value));
});

let refine;
for (const id of ['sensitivity', 'shortest']) {
  $(id).addEventListener('input', () => {
    const part = state.selected;
    part[id] = Number($(id).value);
    showSliders();
    clearTimeout(refine);
    refine = setTimeout(async () => {
      player.restart(() => findNotes(part));
      if (await loadVoice(part)) describe(); // may need new pitches
    }, 80);
  });
}

// ---------- Playback ----------

function syncTransport() {
  $('play').classList.toggle('playing', player.playing);
  $('play').setAttribute('aria-label', player.playing ? 'Pause' : 'Play');
  $('compare').setAttribute('aria-pressed', player.comparing);
}
function togglePlay() {
  if (player.playing) player.pause(); else player.play();
}
$('play').addEventListener('click', togglePlay);
$('compare').addEventListener('click', () => {
  player.comparing = !player.comparing;
  player.mix();
  syncTransport();
});
$('seek').addEventListener('input', (e) => player.seek(Number(e.target.value)));
addEventListener('keydown', (e) => {
  if (e.code !== 'Space' || $('controls').hidden || e.target.closest?.('button, input, label')) return;
  e.preventDefault();
  togglePlay();
});

let drag;
$('roll').addEventListener('pointerdown', (e) => {
  if (state.phase === 'empty') { $('file').click(); return; }
  if ($('controls').hidden) return;
  drag = { x: e.clientX, time: player.time, resume: player.playing, moved: false };
  $('roll').setPointerCapture(e.pointerId);
});
$('roll').addEventListener('pointermove', (e) => {
  if (!drag || (!drag.moved && Math.abs(e.clientX - drag.x) < 4)) return;
  if (!drag.moved) { drag.moved = true; player.pause(); }
  player.seek(drag.time + (drag.x - e.clientX) * secondsPerPixel);
});
$('roll').addEventListener('pointerup', (e) => {
  if (!drag) return;
  if (drag.moved) { if (drag.resume) player.play(); } else {
    const y = e.clientY - $('roll').getBoundingClientRect().top;
    const index = laneLayout(state.parts, $('roll').clientHeight).findLastIndex((lane) => y >= lane.y);
    if (state.parts[index]) select(state.parts[index]);
  }
  drag = null;
});
$('roll').addEventListener('pointercancel', () => { drag = null; });

// ---------- Saving ----------

function download(bytes, type, extension) {
  const label = state.parts.length === 1 ? state.parts[0].instrument.label : state.style?.name ?? 'Punchroll';
  const url = URL.createObjectURL(new Blob([bytes], { type }));
  const a = Object.assign(document.createElement('a'), { href: url, download: `${state.name} (${label}).${extension}` });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
  say(`Saved ${a.download}`);
}

$('save-midi').addEventListener('click', () => {
  // A part playing its real audio still has notes worth having; one that's off is left out.
  const audible = state.parts.filter((p) => p.source !== 'off' && p.notes.length);
  if (!audible.length) { say('Every part is off. Turn one on to save it.', true); return; }
  const tracks = audible.map((p) => ({ label: state.parts.length > 1 ? p.label : p.instrument.label, notes: p.notes, instrument: p.instrument }));
  download(partsToMidi(tracks, { name: state.name, bpm: state.bpm ?? 120 }), 'audio/midi', 'mid');
});

$('save-wav').addEventListener('click', async () => {
  $('save-wav').disabled = true;
  say('Mixing the WAV…');
  try {
    const length = Math.ceil((player.duration + 1) * TAPE_RATE);
    const channels = [new Float32Array(length), new Float32Array(length)];
    for (const part of state.parts) {
      if (part.source === 'notes' || part.source === 'both') {
        part.voice ??= await loadInstrument(part.instrument, part.notes.map((n) => n.pitch));
        await renderNotes(channels, TAPE_RATE, part.voice, part.notes, notesGain(part));
      }
      if (part.source === 'real' || part.source === 'both') part.tape.addTo(channels, part.volume * (part.source === 'both' ? 0.7 : 1));
    }
    download(audioToWav(channels, TAPE_RATE), 'audio/wav', 'wav');
  } catch (error) {
    console.error(error);
    say("Couldn't make the WAV. Check your connection and try again.", true);
  }
  $('save-wav').disabled = state.phase !== 'ready';
});

// ---------- Getting songs in ----------

$('choose-full').addEventListener('click', () => read('full'));
$('choose-single').addEventListener('click', () => read('single'));
$('file').addEventListener('change', (e) => {
  const [file] = e.target.files;
  if (file) openSong(file, file.name);
  e.target.value = '';
});
async function openExample(file, title, mode) {
  try {
    const response = await fetch(`${import.meta.env.BASE_URL}${file}`);
    if (!response.ok) throw new Error(response.status);
    openSong(await response.blob(), title, mode);
  } catch (error) {
    console.error(error);
    say("The example didn't load. Try your own song instead.", true);
  }
}
$('example-phonk').addEventListener('click', () => openExample('phonk.mp3', 'Phonk beat.mp3', 'full'));
$('example-bach').addEventListener('click', () => openExample('example.mp3', 'Bach, Prelude in C.mp3', 'single'));

addEventListener('dragover', (e) => { e.preventDefault(); state.dragging = true; });
addEventListener('dragleave', (e) => { if (!e.relatedTarget) state.dragging = false; });
addEventListener('drop', (e) => {
  e.preventDefault();
  state.dragging = false;
  const [file] = e.dataTransfer.files;
  if (file) openSong(file, file.name);
});

// ---------- Drawing ----------

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
function draw() {
  if ($('controls').hidden) {
    if (state.original && !state.dragging) drawWave($('roll'), '#a3d9ee', state.original, state.original.length / TAPE_RATE);
    else drawBlank($('roll'), '#a3d9ee', state.dragging);
  } else {
    const { time, ready, duration, playing } = player;
    drawRoll($('roll'), { parts: state.parts, time, ready, playing });
    drawMap($('map'), { parts: state.parts, time, ready, duration });
    $('seek').value = time;
    const label = player.waiting ? 'Waiting for more…' : `${clock(time)} / ${clock(duration)}`;
    if ($('time').textContent !== label) $('time').textContent = label;
  }
  requestAnimationFrame(draw);
}
$('count').textContent = INSTRUMENTS.length;
draw();

isolate(() => state.phase === 'empty');

// Warm up while the page is being read. If it fails, opening a song retries it.
setTimeout(() => loadModel().catch(console.error), 300);
