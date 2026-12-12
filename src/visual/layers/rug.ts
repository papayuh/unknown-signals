import type { AudioFeatures, PlateDrive, Regime, SeededRNG, VisualParams } from '../../types';
import { draw, toUnit } from '../../engine/distributions';
import { RUG, type PlateGeometry } from './ridgelines';

const MAX = 256;

// Acts II and III: every draw from the law prints a tick on the axis under the plate,
// a rug plot of the samples the noise is made from. Ticks fade in a second or two.
export class RugLayer {
  private x = new Float32Array(MAX);
  private life = new Float32Array(MAX);
  private head = 0;

  draw(
    ctx: CanvasRenderingContext2D,
    params: VisualParams,
    audio: AudioFeatures,
    regime: Regime,
    rng: SeededRNG,
    drive: PlateDrive,
    plate: PlateGeometry,
  ) {
    const amount = Math.min(1, drive.noise + drive.netAmt);
    let count = 1 + Math.floor(params.burstProbability * 6);
    if (audio.onset) count += 6 + Math.floor(params.burstMagnitude * 10);
    count = Math.round(count * amount);

    for (let i = 0; i < count; i++) {
      const fromSecondary = regime.secondary && rng.next() < regime.blend;
      const type = fromSecondary ? regime.secondary! : regime.primary;
      const u = toUnit(type, draw(type, rng, fromSecondary ? regime.secondaryParams! : regime.params));
      if (u < 0 || u > 1) continue;
      this.x[this.head] = u;
      this.life[this.head] = 1;
      this.head = (this.head + 1) % MAX;
    }

    const y = plate.bottom + RUG * 0.35;
    ctx.lineWidth = 1;
    for (let i = 0; i < MAX; i++) {
      const life = this.life[i];
      if (life <= 0) continue;
      this.life[i] = life - 0.012;
      ctx.strokeStyle = `rgba(255, 255, 255, ${life * 0.8 * amount})`;
      ctx.beginPath();
      const x = plate.left + this.x[i] * plate.width;
      ctx.moveTo(x, y);
      ctx.lineTo(x, y + RUG * 0.55 * life);
      ctx.stroke();
    }
  }
}
