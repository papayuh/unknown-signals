import p5 from 'p5';
import type {
  AudioFeatures, DistParams, DistributionType, PlateDrive, Regime, SeededRNG, VisualParams,
} from '../../types';
import { isDiscrete, profile, sample } from '../../engine/distributions';
import { type Lattice, SumStack, Z_RANGE, lattice, standardProfile } from '../../engine/limit';
import { reduceMotion } from '../../utils';

const POINTS_PER_LINE = 160;
// Each ridge back from the front shows the density this many seconds earlier.
const LAG_PER_LINE = 1.2;
// Space under the plate for the rug of samples.
export const RUG = 16;
// Partial-sum convolutions per law per frame (act IV).
const SUM_BUDGET = 8;

export type Law = (type: DistributionType, time: number) => DistParams;

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface PlateGeometry {
  left: number;
  width: number;
  boxTop: number; // top of the whole plate, network included
  top: number; // baseline of the back ridge
  bottom: number; // baseline of the front ridge
  peak: number;
  lines: number;
}

// The plate fills the stage the layout leaves for it, a little taller than wide,
// centred. Act III lowers the ridges to make room for the network above them.
export function plateGeometry(stage: Box, netAmt: number): PlateGeometry {
  const width = Math.min(stage.w, stage.h * 0.95);
  const height = Math.min(stage.h, width * 1.35);
  const left = stage.x + (stage.w - width) / 2;
  const boxTop = stage.y + (stage.h - height) / 2;
  const peak = height * 0.2;
  return {
    left,
    width,
    boxTop,
    top: boxTop + peak + height * 0.22 * netAmt,
    bottom: boxTop + height - RUG,
    peak,
    lines: Math.max(32, Math.min(64, Math.round(height / 9))),
  };
}

// The plate: a stack of ridges in white on black, each one hiding the ones behind.
// Acts I-III draw the live density of the current law (each ridge further back is
// the same law seconds earlier); act II adds displacement from sampled noise, act III
// from the network's outputs. Act IV replaces the history with the central limit:
// ridge n from the back is the standardised law of a sum of n draws.
export class RidgelineLayer {
  private offsets: Float32Array[] = [];
  private shapeA = new Float32Array(POINTS_PER_LINE);
  private shapeB = new Float32Array(POINTS_PER_LINE);
  private sumA = new Float32Array(POINTS_PER_LINE);
  private sumB = new Float32Array(POINTS_PER_LINE);
  private ys = new Float32Array(POINTS_PER_LINE);
  private stacks = new Map<DistributionType, SumStack>();

  draw(
    p: p5,
    params: VisualParams,
    audio: AudioFeatures,
    regime: Regime,
    rng: SeededRNG,
    frame: number,
    drive: PlateDrive,
    plate: PlateGeometry,
    law: Law,
  ) {
    const ctx = p.drawingContext as CanvasRenderingContext2D;
    const { left, width, top, bottom, peak, lines } = plate;
    if (this.offsets.length !== lines) {
      this.offsets = Array.from({ length: lines }, () => new Float32Array(POINTS_PER_LINE));
      this.stacks.clear();
    }
    const limit = this.updateSums(regime, drive.limit, lines);

    const spacing = (bottom - top) / (lines - 1);
    // Tuned on a plate with ~100 px peaks; scaled so the noise stays in the plate's air.
    const displacementScale = (22 + params.displacement * 74 + params.midMorph * 44) * 0.6 * (peak / 100);
    const jitterScale = reduceMotion ? 0 : params.jitter * 6 + params.trebleFragmentation * 9;
    const wobble = reduceMotion ? 0 : spacing * 0.12;
    const net = drive.net;
    const lineWidth = Math.max(0.9, Math.min(1.6, width / 420));
    const xAt = (j: number) => left + (j / (POINTS_PER_LINE - 1)) * width;
    let baseY = bottom;

    ctx.lineJoin = 'round';
    ctx.lineWidth = lineWidth;
    ctx.fillStyle = '#000';

    for (let i = 0; i < lines; i++) {
      let drawn = 0;
      const lineProgress = i / (lines - 1);
      const shape = this.lawShape(regime, regime.time - (lines - 1 - i) * LAG_PER_LINE, law);
      if (limit > 0.001) {
        const sums = this.sumShape(regime, i);
        for (let j = 0; j < POINTS_PER_LINE; j++) shape[j] += (sums[j] - shape[j]) * limit;
      }

      baseY = top + spacing * i * (1 + params.bassWarp * 0.06 * drive.noise)
        + Math.sin(frame * 0.006 + lineProgress * Math.PI * 2) * wobble;
      const offsets = this.offsets[i];

      for (let j = 0; j < POINTS_PER_LINE; j++) {
        const t = j / (POINTS_PER_LINE - 1);
        const density = shape[j];
        let y = baseY - density * peak;

        if (drive.noise > 0.001) {
          const noiseVal = p.noise(t * 3.2 + frame * 0.0024, lineProgress * 5 + frame * 0.0018, frame * 0.0008);
          const envelope = Math.sin(t * Math.PI) ** 1.85;
          // Neighbouring points share some of each draw, so it reads as a waveform.
          drawn = drawn * 0.45 + sample(regime.primary, rng, regime.params) * 0.55;
          // Noise lives mostly inside the curve: it fills the distribution.
          const displacement = ((noiseVal - 0.45) * 0.8 + drawn * 0.16 * (1 + audio.volume * 2.2))
            * displacementScale * envelope * (0.25 + density) * drive.noise;
          offsets[j] = offsets[j] * (0.88 + params.decay * 0.08) + displacement * 0.08;
          y -= displacement + offsets[j] * 0.34;
          y += (rng.next() - 0.5) * jitterScale * (0.4 + audio.treble * 2.8) * drive.noise;
        }

        if (drive.netAmt > 0.001) {
          const k = t * (net.length - 1);
          const k0 = Math.floor(k);
          const v = net[k0] + (net[Math.min(net.length - 1, k0 + 1)] - net[k0]) * (k - k0);
          y -= v * (0.2 + density) * peak * 0.6 * drive.netAmt;
        }

        this.ys[j] = y;
      }

      // Hide the ridges behind, then ink this one.
      ctx.beginPath();
      ctx.moveTo(xAt(0), this.ys[0]);
      for (let j = 1; j < POINTS_PER_LINE; j++) ctx.lineTo(xAt(j), this.ys[j]);
      ctx.lineTo(left + width, baseY + spacing);
      ctx.lineTo(left, baseY + spacing);
      ctx.closePath();
      ctx.fill();

      ctx.beginPath();
      ctx.moveTo(xAt(0), this.ys[0]);
      for (let j = 1; j < POINTS_PER_LINE; j++) ctx.lineTo(xAt(j), this.ys[j]);
      ctx.strokeStyle = `rgba(255, 255, 255, ${0.62 + lineProgress * 0.38})`;
      ctx.stroke();
    }

    // Act IV: the limit itself, dashed over the front ridge.
    if (limit > 0.01) {
      ctx.save();
      ctx.setLineDash([2, 4]);
      ctx.strokeStyle = `rgba(255, 255, 255, ${0.55 * limit})`;
      ctx.beginPath();
      for (let j = 0; j < POINTS_PER_LINE; j++) {
        const z = -Z_RANGE + (2 * Z_RANGE * j) / (POINTS_PER_LINE - 1);
        ctx.lineTo(xAt(j), baseY - Math.exp((-z * z) / 2) * peak);
      }
      ctx.stroke();
      ctx.restore();
    }
  }

  // The density of the current law at an earlier engine time, blended mid-glide.
  private lawShape(regime: Regime, time: number, law: Law): Float32Array {
    const shape = profile(regime.primary, law(regime.primary, time), this.shapeA);
    if (regime.secondary) {
      const other = profile(regime.secondary, law(regime.secondary, time), this.shapeB);
      for (let j = 0; j < POINTS_PER_LINE; j++) shape[j] += (other[j] - shape[j]) * regime.blend;
    }
    return shape;
  }

  // Keep a partial-sum stack building for each law on the plate. Returns how much
  // of act IV can be shown: none until the first stack is complete.
  private updateSums(regime: Regime, amount: number, lines: number): number {
    if (amount < 0.001) {
      this.stacks.clear();
      return 0;
    }
    const live: [DistributionType, () => Lattice][] = [
      [regime.primary, () => lattice(regime.primary, regime.params)],
    ];
    if (regime.secondary) {
      const { secondary, secondaryParams } = regime;
      live.push([secondary, () => lattice(secondary, secondaryParams!)]);
    }
    for (const type of this.stacks.keys()) {
      if (!live.some(([t]) => t === type)) this.stacks.delete(type);
    }
    for (const [type, fresh] of live) {
      let stack = this.stacks.get(type);
      if (!stack) this.stacks.set(type, (stack = new SumStack(lines)));
      stack.step(fresh, SUM_BUDGET);
    }
    return this.ready(regime.primary) ? amount : 0;
  }

  private ready(type: DistributionType | null): boolean {
    return !!type && this.stacks.get(type)?.ready.length === this.offsets.length;
  }

  private sumShape(regime: Regime, i: number): Float32Array {
    const shape = standardProfile(
      this.stacks.get(regime.primary)!.ready[i], isDiscrete(regime.primary), this.sumA,
    );
    // A law that has just joined the glide shows once its stack is built.
    if (regime.secondary && this.ready(regime.secondary)) {
      const other = standardProfile(
        this.stacks.get(regime.secondary)!.ready[i], isDiscrete(regime.secondary), this.sumB,
      );
      for (let j = 0; j < POINTS_PER_LINE; j++) shape[j] += (other[j] - shape[j]) * regime.blend;
    }
    return shape;
  }
}
