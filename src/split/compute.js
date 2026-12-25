// One thread's side of a crew: its own instance of the engine on the common memory.
const STACK = 65536;
const SCRATCH = 1 << 21; // working space for each thread
const NEXT = 0, ARRIVED = 1, ROUND = 2;

/** Each thread's stack and scratch. Everything from `end` on is free for tensors. */
export function layout(size, index = 0) {
  const start = 1 << 17; // the engine's constants sit below this
  const scratch = start + size * STACK;
  return { stackTop: start + (index + 1) * STACK, scratch: scratch + index * SCRATCH, end: scratch + size * SCRATCH };
}

export function compute({ module, memory, control, size, index }) {
  const { exports } = new WebAssembly.Instance(module, { env: { memory } });
  const { stackTop, scratch } = layout(size, index);
  exports.__stack_pointer.value = stackTop;

  function meet() {
    if (size === 1) { control[NEXT] = 0; return; }
    const round = Atomics.load(control, ROUND);
    if (Atomics.add(control, ARRIVED, 1) === size - 1) {
      Atomics.store(control, ARRIVED, 0);
      Atomics.store(control, NEXT, 0);
      Atomics.add(control, ROUND, 1);
      Atomics.notify(control, ROUND);
      return;
    }
    for (let i = 0; i < 2000; i++) if (Atomics.load(control, ROUND) !== round) return;
    while (Atomics.load(control, ROUND) === round) Atomics.wait(control, ROUND, round);
  }

  return (steps) => {
    for (const { fn, args, chunks } of steps) {
      const work = exports[fn];
      for (;;) {
        const chunk = size === 1 ? control[NEXT]++ : Atomics.add(control, NEXT, 1);
        if (chunk >= chunks) break;
        work(chunk, scratch, ...args);
      }
      meet();
    }
  };
}
