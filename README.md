# Punchroll

Drop in a song, swap its instruments, and save it as MIDI or WAV.
Everything runs in the browser; your audio is never uploaded.

**Try it: https://smsolutionsva-byte.github.io/punchroll/**

## Run it

```
npm install
npm run dev
```

`npm run build` makes a static site in `dist/` that any web host can serve. `npm test` runs the tests.

Every push to `main` is tested and published to GitHub Pages by `.github/workflows/deploy.yml`.

Using several processor cores needs the two headers listed in `vite.config.js`. On hosts that can't send them, `public/isolate.js` adds them in the browser, which reloads the page once on the first visit.

## Two ways to read a song

**A full mix** splits the song into drums, bass, melody and vocals, then finds the notes in each. Every part gets its own instrument and volume, and can play its notes, its real audio, both, or nothing. Use it for phonk, mashups, and anything with a beat.

**One instrument** treats everything as a single part. Use it for solo piano, guitar, or humming.

## What to expect

- Splitting a 3-minute song takes about 2½ minutes on a 2019 laptop with basic built-in graphics. The first stretch is ready after about 10 seconds, and you can play what's finished while the rest is worked on.
- It uses the graphics card where the browser allows (WebGPU), and the processor otherwise. Both give the same result. Add `?engine=cpu` or `?engine=gpu` to the address to force one.
- "Melody" is everything that isn't drums, bass or vocals. If a mashup stacks two lead sounds, both end up there, on one instrument.
- Vocals play as real audio by default, because sung notes come out rougher than played ones.
- Drums are sorted into kick, snare, clap, hi-hat and open hat. Toms and cymbals land on the nearest of those.
- MIDI is saved with a track per part, and the song's tempo if a steady one is found (120 BPM otherwise). Notes keep the recording's exact timing.
- Parts switched off are left out of the MIDI. Parts set to "Real" are still included as notes.
- Most instrument sounds (about 2.5 MB each) download the first time you pick them. The 808 bass, cowbell and drum kits are generated, so they work offline.

## How it works

| File | Job |
|---|---|
| `src/split/` | Splits the song with the SCNet model, a stretch at a time, in the background. `net.js` describes the network; `gpu.js` and `cpu.js` both run it; `separator.js` picks between them |
| `engine/` | The processor's maths, in Rust. `sh engine/build.sh` rebuilds the two `.wasm` files in `src/split/` |
| `tools/pack-model.mjs` | Turns the published model (`scnet.int8.onnx` from the link below, saved in `tools/`) into `public/model/scnet/scnet.bin` |
| `src/transcribe.js`, `src/extract.js` | Find notes with the Basic Pitch model, then remove chopped-up and ghost notes |
| `src/drums.js`, `src/bass.js`, `src/tempo.js` | Find drum hits, the bass line, and the BPM |
| `src/parts.js` | Keeps each part's audio, notes and settings together |
| `src/player.js`, `src/sampler.js`, `src/synths.js` | Play and render the parts |
| `src/export.js` | Writes MIDI and WAV files |
| `src/roll.js`, `src/main.js` | Draw the paper roll and connect it all to the page |

## Credits

- Splitter: [SCNet](https://huggingface.co/audiojs/scnet), MIT (licence in `public/model/scnet/LICENSE`)
- Note model and note-finding method: [Basic Pitch](https://github.com/spotify/basic-pitch-ts) by Spotify, Apache 2.0 (licence in `public/model/LICENSE`)
- Instrument samples: [FluidR3 GM](https://github.com/gleitz/midi-js-soundfonts), CC BY 3.0
- Examples: Bach, Prelude in C major, BWV 846, rendered with those samples; the phonk beat was made for this project
