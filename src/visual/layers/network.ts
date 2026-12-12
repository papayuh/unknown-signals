import { LAYERS, TinyNet } from '../../engine/network';
import type { PlateGeometry } from './ridgelines';

// The act III network drawn as a diagram in the room above the ridges: inputs (log
// spectrum bands) at the top, outputs sitting over the stretch of plate they bend.
// Each edge is weight x activation: the stronger the signal, the whiter the line.
export function drawNetwork(ctx: CanvasRenderingContext2D, net: TinyNet, amount: number, plate: PlateGeometry) {
  if (amount < 0.01) return;
  const last = LAYERS.length - 1;
  const room = plate.top - plate.peak - plate.boxTop;
  const rowY = (l: number) => plate.boxTop + room * (0.08 + (l / last) * 0.72);
  const mid = plate.left + plate.width / 2;
  const nodeX = (l: number, i: number) => {
    const u = i / (LAYERS[l] - 1);
    const half = l === last ? 0.5 : 0.3 + l * 0.06;
    return mid + (u - 0.5) * 2 * half * plate.width;
  };

  ctx.save();
  ctx.lineWidth = 0.6;
  for (let l = 0; l < last; l++) {
    const w = net.weights[l];
    const x = net.activations[l];
    const fanIn = LAYERS[l];
    for (let j = 0; j < LAYERS[l + 1]; j++) {
      for (let i = 0; i < fanIn; i++) {
        const signal = Math.abs(w[j * fanIn + i] * x[i]);
        ctx.strokeStyle = `rgba(255, 255, 255, ${amount * (0.04 + Math.min(0.6, signal * 1.2))})`;
        ctx.beginPath();
        ctx.moveTo(nodeX(l, i), rowY(l));
        ctx.lineTo(nodeX(l + 1, j), rowY(l + 1));
        ctx.stroke();
      }
    }
  }

  // Outputs reach down toward the plate.
  const out = net.activations[last];
  ctx.setLineDash([2, 5]);
  for (let j = 0; j < out.length; j++) {
    const x = nodeX(last, j);
    ctx.strokeStyle = `rgba(255, 255, 255, ${amount * (0.08 + Math.abs(out[j]) * 0.3)})`;
    ctx.beginPath();
    ctx.moveTo(x, rowY(last));
    ctx.lineTo(x, plate.top - plate.peak * 0.9);
    ctx.stroke();
  }
  ctx.setLineDash([]);

  ctx.fillStyle = '#fff';
  for (let l = 0; l <= last; l++) {
    const a = net.activations[l];
    for (let i = 0; i < a.length; i++) {
      ctx.globalAlpha = amount * (0.45 + Math.min(0.55, Math.abs(a[i]) * 0.6));
      ctx.beginPath();
      ctx.arc(nodeX(l, i), rowY(l), 1.2 + Math.min(2, Math.abs(a[i]) * 2), 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();
}
