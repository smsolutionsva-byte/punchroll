import { compute } from './compute.js';

let work;
const known = new Map();
onmessage = ({ data }) => {
  if (data.module) { work = compute(data); postMessage('ready'); }
  if (data.steps) known.set(data.id, data.steps);
  if (data.run) work(known.get(data.run));
};
