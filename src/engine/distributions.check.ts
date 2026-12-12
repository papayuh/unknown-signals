// Sanity check for the distribution math: every density integrates to ~1 and the
// sampler agrees with the stated moments. Run with `npm run check`.
import { ALL_DISTRIBUTIONS, draw, driftKnobs, moments, paramsAt, pdf } from './distributions.ts';
import { createRNG } from './seeds.ts';
import { Hand } from './hand.ts';
import { type Lattice, lattice, latticeMoments, sums } from './limit.ts';

const DISCRETE = new Set(['poisson', 'binomial']);
const rng = createRNG(7);
let failures = 0;

for (const type of ALL_DISTRIBUTIONS) {
  for (const time of [0, 13, 40]) {
    const p = paramsAt(type, time);
    let mass = 0;
    if (DISCRETE.has(type)) {
      for (let k = 0; k <= 60; k++) mass += pdf(type, k, p);
    } else {
      const dx = 1e-3;
      for (let x = -20 + dx / 2; x < 60; x += dx) mass += pdf(type, x, p) * dx;
    }

    const n = 40000;
    let sum = 0, sq = 0;
    for (let i = 0; i < n; i++) {
      const v = draw(type, rng, p);
      sum += v;
      sq += v * v;
    }
    const mean = sum / n;
    const sd = Math.sqrt(sq / n - mean * mean);
    const [m, s] = moments(type, p);

    // Pareto's density has a long tail past the integration window and heavy sample noise.
    const tailSlack = type === 'pareto' ? 0.02 : 0.005;
    const ok = Math.abs(mass - 1) < tailSlack
      && Math.abs(mean - m) < 0.05 * Math.max(1, Math.abs(m))
      && Math.abs(sd - s) < (type === 'pareto' ? 0.3 : 0.06) * s;
    if (!ok) failures++;
    console.log(`${ok ? 'ok  ' : 'FAIL'} ${type.padEnd(12)} t=${String(time).padEnd(3)} mass=${mass.toFixed(4)} mean=${mean.toFixed(3)}/${m.toFixed(3)} sd=${sd.toFixed(3)}/${s.toFixed(3)}`);
  }
}

// Act IV: the n-fold sums are real laws (mass 1, mean and sd scaling as n and √n),
// the lattice law matches the true law and its sampler, and every sum walks toward
// the standard normal.
const N = 64;
const phi = (z: number) => Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);
const distanceToNormal = (s: Lattice) => {
  const [m, sd] = latticeMoments(s);
  let l1 = 0;
  for (let k = 0; k < s.mass.length; k++) l1 += Math.abs(s.mass[k] - phi((s.start + k * s.step - m) / sd) * s.step / sd);
  return l1;
};

for (const type of ALL_DISTRIBUTIONS) {
  for (const time of [0, 13, 40]) {
    const p = paramsAt(type, time);
    const all = sums(lattice(type, p), N);
    const [m1, s1] = latticeMoments(all[0]);
    let sumsOk = true;
    for (let n = 1; n <= N; n++) {
      const s = all[n - 1];
      let mass = 0;
      for (const v of s.mass) mass += v;
      const [m, sd] = latticeMoments(s);
      sumsOk &&= Math.abs(mass - 1) < 1e-9
        && Math.abs(m - n * m1) < 1e-6 * Math.max(1, Math.abs(n * m1))
        && Math.abs(sd - Math.sqrt(n) * s1) < 1e-6 * Math.sqrt(n) * s1;
    }

    // Binning and the cut tails cost a little; heavy tails (lognormal, pareto) more.
    const [mt, st] = moments(type, p);
    const sdSlack = type === 'pareto' ? 0.6 : type === 'lognormal' ? 0.08 : 0.03;
    const lawOk = Math.abs(m1 - mt) < (type === 'pareto' ? 0.06 : 0.02) * Math.max(1, Math.abs(mt))
      && Math.abs(s1 - st) < sdSlack * st;

    // Sums of real draws have the spread the convolution says they do.
    const n = 16;
    const reps = 4000;
    let sum = 0, sq = 0;
    for (let r = 0; r < reps; r++) {
      let x = 0;
      for (let i = 0; i < n; i++) x += draw(type, rng, p);
      sum += x;
      sq += x * x;
    }
    const sampleSd = Math.sqrt(sq / reps - (sum / reps) ** 2);
    const [, sn] = latticeMoments(all[n - 1]);
    const drawsOk = type === 'pareto' || Math.abs(sampleSd - sn) < (type === 'lognormal' ? 0.1 : 0.06) * sn;

    const d1 = distanceToNormal(all[0]);
    const dN = distanceToNormal(all[N - 1]);
    // Pareto near α = 2 is barely finite-variance: it converges, slowly.
    const limitOk = dN < 0.5 * d1 && (type === 'pareto' || dN < 0.1);

    const ok = sumsOk && lawOk && drawsOk && limitOk;
    if (!ok) failures++;
    console.log(`${ok ? 'ok  ' : 'FAIL'} sum of ${type.padEnd(12)} t=${String(time).padEnd(3)} lattice mean=${m1.toFixed(3)}/${mt.toFixed(3)} sd=${s1.toFixed(3)}/${st.toFixed(3)} draws sd(S${n})=${sampleSd.toFixed(3)}/${sn.toFixed(3)} L1 to N(0,1): n=1 ${d1.toFixed(3)} → n=${N} ${dN.toFixed(3)}`);
  }
}

// Exponential sums have a closed form: S_n ~ gamma(n, 1/λ).
{
  const lambda = 1.3;
  const all = sums(lattice('exponential', { lambda }), 12);
  const s = all[11];
  let l1 = 0;
  for (let k = 0; k < s.mass.length; k++) l1 += Math.abs(s.mass[k] - pdf('gamma', s.start + k * s.step, { k: 12, theta: 1 / lambda }) * s.step);
  const ok = l1 < 0.03;
  if (!ok) failures++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} sum of 12 exponential(λ=${lambda}) vs gamma(12, 1/λ): L1=${l1.toFixed(4)}`);
}

// The hand: knobs set while held are what the law uses now, and ridges looking back
// past the moment it was grabbed still see the drift.
{
  const hand = new Hand();
  let time = 0;
  let now = 0;
  for (; time < 20; time += 1 / 60, now += 1000 / 60) hand.update(time, now);
  const grabbed = time;
  hand.set(0.8, -0.6);
  hand.held = true;
  for (; time < 25; time += 1 / 60, now += 1000 / 60) hand.update(time, now);
  const [a, b] = hand.knobsAt('gamma', time);
  const [pa, pb] = hand.knobsAt('gamma', grabbed - 2);
  const [da, db] = driftKnobs('gamma', grabbed - 2);
  const ok = Math.abs(a - 0.8) < 0.01 && Math.abs(b + 0.6) < 0.01 && pa === da && pb === db;
  if (!ok) failures++;
  console.log(`${ok ? 'ok  ' : 'FAIL'} hand: now (${a.toFixed(2)}, ${b.toFixed(2)}), before the grab (${pa.toFixed(2)}, ${pb.toFixed(2)}) = drift`);
}

if (failures) throw new Error(`${failures} check(s) failed`);
