import p5 from 'p5';
import type { AudioFeatures, PlateDrive, Regime, VisualParams } from '../types';
import { getDistributionCharacter } from '../engine/distributions';
import type { TinyNet } from '../engine/network';
import { SeedManager } from '../engine/seeds';
import { lerp } from '../utils';
import { drawNetwork } from './layers/network';
import { type Box, type Law, type PlateGeometry, RidgelineLayer, plateGeometry } from './layers/ridgelines';
import { RugLayer } from './layers/rug';

// White ink on black and nothing else: the plate of ridges is the whole picture.

export class Renderer {
  private ridges = new RidgelineLayer();
  private rug = new RugLayer();
  private seeds: SeedManager;
  private frame = 0;
  private currentParams: VisualParams = {
    decay: 0.78,
    jitter: 0.06,
    displacement: 0.24,
    burstProbability: 0.04,
    burstMagnitude: 0.2,
    bassWarp: 0,
    midMorph: 0,
    trebleFragmentation: 0,
  };

  // The rectangle the page layout leaves for the plate, in canvas pixels.
  stage: Box = { x: 0, y: 0, w: 0, h: 0 };
  plate: PlateGeometry = plateGeometry(this.stage, 0);

  constructor(seeds: SeedManager) {
    this.seeds = seeds;
  }

  draw(p: p5, audio: AudioFeatures, regime: Regime, drive: PlateDrive, net: TinyNet, law: Law) {
    this.frame++;
    this.smoothParams(this.computeParams(regime, audio));
    const params = this.currentParams;
    const ctx = p.drawingContext as CanvasRenderingContext2D;

    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, p.width, p.height);

    const plate = (this.plate = plateGeometry(this.stage, drive.netAmt));
    this.ridges.draw(p, params, audio, regime, this.seeds.stream('ridges'), this.frame, drive, plate, law);
    this.rug.draw(ctx, params, audio, regime, this.seeds.stream('rug'), drive, plate);
    drawNetwork(ctx, net, drive.netAmt, plate);
  }

  private computeParams(regime: Regime, audio: AudioFeatures): VisualParams {
    const primaryChar = getDistributionCharacter(regime.primary);
    const secondaryChar = regime.secondary
      ? getDistributionCharacter(regime.secondary)
      : primaryChar;
    const b = (key: keyof typeof primaryChar) => lerp(primaryChar[key], secondaryChar[key], regime.blend);

    return {
      decay: 0.68 + (1 - b('decayRate')) * 0.18 + audio.volume * 0.1,
      jitter: 0.03 + b('tailWeight') * 0.11 + audio.treble * 0.1,
      displacement: 0.18 + b('spread') * 0.26 + b('tailWeight') * 0.08 + audio.bass * 0.18,
      burstProbability: 0.018 + b('burstiness') * 0.08,
      burstMagnitude: 0.12 + b('tailWeight') * 0.24 + b('eventiness') * 0.08,
      bassWarp: audio.bass,
      midMorph: audio.mid,
      trebleFragmentation: audio.treble,
    };
  }

  private smoothParams(target: VisualParams) {
    const params = this.currentParams;
    for (const key of Object.keys(target) as (keyof VisualParams)[]) {
      params[key] = lerp(params[key], target[key], 0.08);
    }
  }
}
