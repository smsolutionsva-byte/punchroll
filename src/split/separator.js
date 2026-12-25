// Splits one segment of audio, on whatever this computer does fastest. Both
// engines run the same network and agree to within rounding, so switching
// between them never changes what's heard.
import { CpuEngine } from './cpu.js';
import { GpuEngine } from './gpu.js';

const SPEED_TEST = { rows: 57, times: 476, from: 128, to: 256 };
const TESTS_PER_RUN = 260; // measured: the whole network takes this many times as long

export class Separator {
  /**
   * @param options.records the network's weights
   * @param options.engineBytes the CPU engine, built for this browser
   * @param options.threads how many processor threads to use
   * @param options.makeWorker starts another thread
   * @param options.only 'gpu' or 'cpu', to skip the choosing
   */
  static async start(options) {
    const separator = new Separator();
    separator.options = options;
    if (options.only !== 'cpu') {
      try {
        separator.gpu = await GpuEngine.start({ records: options.records });
      } catch (error) {
        if (options.only) throw error;
        separator.note = `No GPU: ${error.message}`;
      }
    }
    // With a graphics card, the processor only turns audio into spectrograms and back.
    separator.cpu = await separator.startCpu(!!separator.gpu);
    return separator;
  }

  startCpu(audioOnly) {
    const { records, engineBytes, threads, makeWorker } = this.options;
    return CpuEngine.start({ records, bytes: engineBytes, size: threads, makeWorker, audioOnly });
  }

  get name() { return this.gpu?.name ?? this.cpu.name; }

  async separate(left, right) {
    if (this.gpu) {
      const spectrum = this.cpu.listen(left, right);
      const began = performance.now();
      try {
        await this.gpu.run(spectrum, this.cpu.stems);
        const took = performance.now() - began;
        const stems = this.cpu.play(left.length);
        if (!addsUp(left, stems)) throw new Error("The graphics card's answer was wrong");
        if (!this.compared && !this.options.only) {
          this.compared = true;
          const alone = this.cpu.speedTest(SPEED_TEST) * TESTS_PER_RUN;
          if (alone < 0.8 * took) await this.leaveGpu(`the processor is faster (${Math.round(alone)} ms against ${Math.round(took)} ms)`);
        }
        return stems;
      } catch (error) {
        if (this.options.only) throw error;
        await this.leaveGpu(error.message);
      }
    }
    this.cpu.listen(left, right);
    this.cpu.run();
    return this.cpu.play(left.length);
  }

  /** Carries on with the processor alone. */
  async leaveGpu(reason) {
    this.note = `Left the GPU: ${reason}`;
    this.gpu.stop();
    this.gpu = null;
    this.cpu.stop();
    this.cpu = await this.startCpu(false);
  }

  stop() { this.gpu?.stop(); this.cpu.stop(); }
}

/**
 * The parts should add back up to something like the song. A graphics driver
 * that gets its sums wrong gives something else entirely.
 */
export function addsUp(mix, stems) {
  let song = 0, difference = 0;
  for (let i = 0; i < mix.length; i += 7) {
    let sum = 0;
    for (const [left] of stems) sum += left[i];
    song += mix[i] ** 2;
    difference += (sum - mix[i]) ** 2;
  }
  return difference <= 0.5 * song + 1e-3 * mix.length / 7; // false for NaN too
}
