import type { DistParams, DistributionType } from '../types';
import { driftKnobs, paramsFromKnobs } from './distributions.ts';

// A hand on the parameters. Dragging the plate sets the law's two knobs instead of
// the slow drift; let go and they hold a while, then drift on. Each ridge shows the
// law some seconds earlier, so the knobs are remembered against engine time: what
// you drew walks back through the stack.

const STEP = 0.1; // seconds per remembered knob setting
const SIZE = 1024; // ~100 s, more than the deepest ridge looks back
const HOLD = 6000; // ms the knobs stay where they were left

export class Hand {
  held = false;
  private a = 0;
  private b = 0;
  private targetA = 0;
  private targetB = 0;
  private weight = 0;
  private releasedAt = -Infinity;
  private ka = new Float32Array(SIZE);
  private kb = new Float32Array(SIZE);
  private kw = new Float32Array(SIZE);
  private written = -1;

  // a, b in [-1, 1]
  set(a: number, b: number) {
    this.targetA = Math.max(-1, Math.min(1, a));
    this.targetB = Math.max(-1, Math.min(1, b));
    if (this.weight < 0.01) {
      this.a = this.targetA;
      this.b = this.targetB;
    }
  }

  release(now: number) {
    this.held = false;
    this.releasedAt = now;
  }

  // Once per frame, with the engine clock (seconds) and wall clock (ms).
  update(time: number, now: number) {
    const on = this.held || now - this.releasedAt < HOLD;
    this.weight += ((on ? 1 : 0) - this.weight) * (on ? 0.12 : 0.015);
    this.a += (this.targetA - this.a) * 0.2;
    this.b += (this.targetB - this.b) * 0.2;
    const step = Math.floor(time / STEP);
    for (let s = Math.max(this.written + 1, step - SIZE + 1); s <= step; s++) {
      const i = s % SIZE;
      this.ka[i] = this.a;
      this.kb[i] = this.b;
      this.kw[i] = this.weight;
    }
    this.written = Math.max(this.written, step);
  }

  // While the hand is off, the same knobs the drift would give.
  knobsAt(type: DistributionType, time: number): [number, number] {
    const drift = driftKnobs(type, time);
    const s = Math.floor(time / STEP);
    if (s < 0 || this.written < 0 || s <= this.written - SIZE) return drift;
    // The engine clock can step past the last write before this frame's update.
    const i = Math.min(s, this.written) % SIZE;
    const w = this.kw[i];
    return [drift[0] + (this.ka[i] - drift[0]) * w, drift[1] + (this.kb[i] - drift[1]) * w];
  }

  paramsAt(type: DistributionType, time: number): DistParams {
    const [a, b] = this.knobsAt(type, time);
    return paramsFromKnobs(type, a, b);
  }
}
