import type { DistParams, DistributionType } from '../types';
import { domainOf, isDiscrete, moments, pdf } from './distributions.ts';

// Act IV, the central limit theorem, computed rather than simulated. The law is put
// on a lattice (its integers if discrete, 80 bins if not) and
// convolved with itself: sums[n - 1] is the exact distribution of X1 + ... + Xn for
// that lattice law. Standardising each sum by its own mean and sd puts them all on
// one axis, where they walk toward the standard normal.

const BINS = 80;
const SUB = 4; // pdf samples per bin
const TRIM = 1e-12; // mass this far below the peak is dropped from the ends

// P(S = start + k * step) = mass[k]
export interface Lattice {
  mass: Float64Array;
  start: number;
  step: number;
}

export function lattice(type: DistributionType, params: DistParams): Lattice {
  let [lo, hi] = domainOf(type);
  // The plate's window cuts off tails; the lattice reaches 7 sd past the mean
  // wherever the law has mass beyond the window (pareto's tail is capped).
  const [m, sd] = moments(type, params);
  const width = hi - lo;
  if (pdf(type, lo - width * 0.05, params) > 0) lo = Math.min(lo, m - 7 * sd);
  if (pdf(type, hi + width * 0.05, params) > 0) hi = Math.min(Math.max(hi, m + 7 * sd), hi + 2 * width);

  let mass: Float64Array;
  let start: number;
  let step: number;
  if (isDiscrete(type)) {
    step = 1;
    start = Math.max(0, Math.ceil(lo));
    mass = new Float64Array(Math.floor(hi) - start + 1);
    for (let k = 0; k < mass.length; k++) mass[k] = pdf(type, start + k, params);
  } else {
    step = (hi - lo) / BINS;
    start = lo + step / 2;
    mass = new Float64Array(BINS);
    for (let k = 0; k < BINS; k++) {
      let v = 0;
      for (let j = 0; j < SUB; j++) v += pdf(type, lo + (k + (j + 0.5) / SUB) * step, params);
      mass[k] = v;
    }
  }
  let total = 0;
  for (const v of mass) total += v;
  for (let k = 0; k < mass.length; k++) mass[k] /= total;
  return trim({ mass, start, step });
}

// The law of S + X, for S on the same lattice step as X.
export function convolve(s: Lattice, x: Lattice): Lattice {
  const a = x.mass;
  const b = s.mass;
  const mass = new Float64Array(a.length + b.length - 1);
  for (let i = 0; i < b.length; i++) {
    const bi = b[i];
    if (bi === 0) continue;
    for (let j = 0; j < a.length; j++) mass[i + j] += bi * a[j];
  }
  return trim({ mass, start: s.start + x.start, step: x.step });
}

// The laws of the first `count` partial sums: out[n - 1] is the law of X1 + ... + Xn.
export function sums(law: Lattice, count: number): Lattice[] {
  const out = [law];
  for (let n = 1; n < count; n++) out.push(convolve(out[n - 1], law));
  return out;
}

export function latticeMoments({ mass, start, step }: Lattice): [mean: number, sd: number] {
  let mean = 0;
  for (let k = 0; k < mass.length; k++) mean += mass[k] * (start + k * step);
  let v = 0;
  for (let k = 0; k < mass.length; k++) v += mass[k] * (start + k * step - mean) ** 2;
  return [mean, Math.sqrt(v)];
}

// Half-width of the standardised axis the plate shows, in sd.
export const Z_RANGE = 4;

// The standardised law sampled across the plate into `out`, normalised to a peak
// of 1 like every other ridge. A discrete lattice draws as a comb of stems while
// they are far enough apart to read, then melts into its outline.
export function standardProfile(s: Lattice, discrete: boolean, out: Float32Array): Float32Array {
  const [mean, sd] = latticeMoments(s);
  const { mass, start, step } = s;
  const samplesPerStep = (step / sd) * ((out.length - 1) / (2 * Z_RANGE));
  const comb = discrete ? Math.min(1, Math.max(0, (samplesPerStep - 3) / 6)) : 0;
  let max = 0;
  for (let i = 0; i < out.length; i++) {
    const z = -Z_RANGE + (2 * Z_RANGE * i) / (out.length - 1);
    const u = (mean + z * sd - start) / step;
    const k0 = Math.floor(u);
    const at = (k: number) => (k >= 0 && k < mass.length ? mass[k] : 0);
    const smooth = at(k0) + (at(k0 + 1) - at(k0)) * (u - k0);
    let v = smooth;
    if (comb > 0) {
      const k = Math.round(u);
      const stem = at(k) * Math.max(0, 1 - Math.abs(u - k) / 0.42);
      v = smooth + (stem - smooth) * comb;
    }
    out[i] = v;
    if (v > max) max = v;
  }
  if (max > 0) for (let i = 0; i < out.length; i++) out[i] /= max;
  return out;
}

function trim(s: Lattice): Lattice {
  const { mass } = s;
  let max = 0;
  for (const m of mass) if (m > max) max = m;
  const floor = max * TRIM;
  let a = 0;
  let b = mass.length - 1;
  while (a < b && mass[a] <= floor) a++;
  while (b > a && mass[b] <= floor) b--;
  if (a === 0 && b === mass.length - 1) return s;
  return { mass: mass.slice(a, b + 1), start: s.start + a * s.step, step: s.step };
}

// Builds the partial-sum laws a few convolutions per frame, so a phone never pays
// for the whole stack at once. `ready` is the newest complete stack.
export class SumStack {
  ready: Lattice[] = [];
  private next: Lattice[] = [];
  private law: Lattice | null = null;
  private count: number;

  constructor(count: number) {
    this.count = count;
  }

  step(fresh: () => Lattice, budget: number) {
    for (let i = 0; i < budget; i++) {
      if (!this.law) {
        this.law = fresh();
        this.next = [this.law];
      } else {
        this.next.push(convolve(this.next[this.next.length - 1], this.law));
      }
      if (this.next.length >= this.count) {
        this.ready = this.next;
        this.law = null;
      }
    }
  }
}
