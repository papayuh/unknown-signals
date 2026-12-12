import './styles.css';
import p5 from 'p5';
import { AudioAnalyzer } from './audio/analyzer';
import { canCaptureTab, canMonitor, captureDisplayAudio, captureMonitor } from './audio/capture';
import { NoiseSynth } from './audio/synth';
import { describe } from './engine/distributions';
import { Hand } from './engine/hand';
import { MarkovEngine } from './engine/markov';
import { LAYERS, TinyNet } from './engine/network';
import { SeedManager } from './engine/seeds';
import { Renderer } from './visual/renderer';
import { plateGeometry } from './visual/layers/ridgelines';
import type { AudioFeatures, DistributionType, PlateDrive } from './types';
import { lerp, reduceMotion } from './utils';

// Four acts:
//   I   silence — the distributions themselves, drawn as densities
//   II  noise   — sound synthesised from their samples shakes the plate
//   III this computer — live audio through a tiny net whose weights are samples
//   IV  the limit — sums of draws, standardised, walking toward the normal
type Act = 0 | 1 | 2 | 3;

const audio = new AudioAnalyzer();
const seeds = new SeedManager();
const markov = new MarkovEngine(seeds.stream('markov'));
const synth = new NoiseSynth(seeds.stream('synth'));
const net = new TinyNet(seeds.stream('net'));
const renderer = new Renderer(seeds);
const hand = new Hand();
const law = (type: DistributionType, time: number) => hand.paramsAt(type, time);
markov.law = law;

// Where nothing can be captured (phones, Safari), act III listens to act II's noise.
const selfListen = !canCaptureTab && !canMonitor;

const drive: PlateDrive = {
  noise: 0, net: new Float32Array(LAYERS[LAYERS.length - 1]), netAmt: 0, limit: 0,
};
const TARGETS: Record<Act, { noise: number; net: number; limit: number }> = {
  0: { noise: 0, net: 0, limit: 0 },
  1: { noise: reduceMotion ? 0.35 : 1, net: 0, limit: 0 },
  2: { noise: reduceMotion ? 0.2 : 0.45, net: 1, limit: 0 },
  3: { noise: 0, net: 0, limit: 1 },
};
// While nobody touches anything, the piece drifts silence -> noise -> limit -> silence.
const IDLE: Partial<Record<Act, [seconds: number, next: Act]>> = {
  0: [30, 1],
  1: [40, 3],
  3: [40, 0],
};

let act: Act = 0;
let actStarted = performance.now();
let wandering = !reduceMotion;
let stream: MediaStream | null = null;
let printDensity = 0; // non-zero while a print frame is pending

const calm: AudioFeatures = {
  volume: 0, bass: 0, mid: 0, treble: 0, onset: false, spectralCentroid: 0, spectralFlux: 0,
};

const ui = buildUI();

const sketch = (p: p5) => {
  p.setup = () => {
    p.pixelDensity(Math.min(2, window.devicePixelRatio || 1));
    p.createCanvas(p.windowWidth, p.windowHeight);
    p.colorMode(p.RGB, 255, 255, 255, 255);
    bindHand((p.drawingContext as CanvasRenderingContext2D).canvas);
  };

  p.draw = () => {
    const idle = IDLE[act];
    if (wandering && idle && (performance.now() - actStarted) / 1000 > idle[0]) setAct(idle[1]);

    const dt = Math.min(0.1, p.deltaTime / 1000);
    let features = calm;
    if (act === 2 && audio.active) {
      features = audio.getFeatures();
      drive.net.set(net.forward(audio.bands));
    } else if (act !== 2 || selfListen) {
      const synthFeatures = synth.pump(dt, markov.regime);
      if (act === 1 || act === 2) features = synthFeatures;
      if (act === 2) drive.net.set(net.forward(synth.bands));
    }
    net.update(markov.regime);

    const target = TARGETS[act];
    drive.noise = lerp(drive.noise, target.noise, 0.03);
    drive.netAmt = lerp(drive.netAmt, target.net, 0.03);
    drive.limit = lerp(drive.limit, target.limit, 0.04);

    // Reduced motion: the laws still drift, at a third of the pace.
    markov.update(features, reduceMotion ? dt / 3 : dt);
    hand.update(markov.regime.time, performance.now());
    renderer.draw(p, features, markov.regime, drive, net, law);

    if (printDensity) savePrint(p);

    if (p.frameCount % 6 === 0) updateReadout(features);
  };

  p.windowResized = () => {
    p.resizeCanvas(p.windowWidth, p.windowHeight);
  };

  p.keyPressed = () => {
    if (p.key >= '1' && p.key <= '4') chooseAct(Number(p.key) - 1 as Act);
    if (p.key === 'p' || p.key === 'P') requestPrint(p);
    const nudge = ({ ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] } as const)[
      p.key as 'ArrowLeft'
    ];
    if (nudge) {
      const r = markov.regime;
      const [a, b] = hand.knobsAt(r.primary, r.time);
      hand.set(a + nudge[0] * 0.1, b + nudge[1] * 0.1);
      hand.release(performance.now());
      wandering = false;
      return false;
    }
  };
};

// Drag the plate: across sets the law's first parameter, up and down its second.
function bindHand(canvas: HTMLCanvasElement) {
  const knobs = (e: PointerEvent) => {
    const { left, width, boxTop, bottom } = renderer.plate;
    hand.set(((e.clientX - left) / width) * 2 - 1, 1 - ((e.clientY - boxTop) / (bottom - boxTop)) * 2);
  };
  canvas.addEventListener('pointerdown', (e) => {
    wandering = false;
    knobs(e);
    hand.held = true;
    document.body.classList.add('is-held');
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (hand.held) knobs(e);
  });
  const up = () => {
    hand.release(performance.now());
    document.body.classList.remove('is-held');
  };
  canvas.addEventListener('pointerup', up);
  canvas.addEventListener('pointercancel', up);
}

// Act III needs a stream; asking for it is the way in.
function chooseAct(next: Act) {
  wandering = false;
  if (next === 2 && !audio.active && !selfListen) void listen(openDefault);
  else setAct(next);
}

function setAct(next: Act) {
  act = next;
  actStarted = performance.now();
  const noisy = next === 1 || (next === 2 && selfListen);
  if (!noisy && synth.audible) void toggleHear(false);
  document.body.dataset.act = String(next);
  ui.acts.forEach((b, i) => b.setAttribute('aria-pressed', String(i === next)));
  ui.caption.textContent = caption(next);
}

function caption(a: Act): string {
  return [
    'each line is a probability density. the lines behind it are the same law, seconds earlier. drag across the plate to set its parameters.',
    'sound made only from samples of that law. it shakes the plate, and every sample lands as a tick underneath.',
    selfListen
      ? 'this device can’t share its sound, so a tiny network listens to act ii’s noise. its weights are samples of the law.'
      : 'whatever this computer is playing, through a tiny network whose weights are samples of the law.',
    `add up n draws and rescale. one draw at the back, ${renderer.plate.lines} at the front: every law here walks toward the same bell.`,
  ][a];
}

async function toggleHear(on = !synth.audible) {
  if (on) wandering = false;
  await synth.setAudible(on);
  ui.hear.setAttribute('aria-pressed', String(synth.audible));
  ui.hear.textContent = synth.audible ? 'hush' : 'hear it';
}

const openDefault = canCaptureTab ? captureDisplayAudio : captureMonitor;

async function listen(open: () => Promise<MediaStream | null>) {
  if (!canCaptureTab && !canMonitor) return;
  wandering = false;
  note('');
  try {
    const next = await open();
    if (!next) {
      note('no “monitor of …” device listed.');
      return;
    }
    stream?.getTracks().forEach((t) => t.stop());
    stream = next;
    audio.attach(stream);
    stream.getAudioTracks()[0].addEventListener('ended', stopListening);
    document.body.classList.add('is-live');
    setAct(2);
  } catch (err) {
    const name = (err as Error).name;
    const message = (err as Error).message;
    note(message === 'no-audio'
      ? 'no sound came through. pick a tab and tick “share tab audio”.'
      : name === 'NotAllowedError'
        ? 'sharing was cancelled.'
        : `could not listen: ${message}`);
  }
}

function stopListening() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  audio.detach();
  document.body.classList.remove('is-live');
  note('stopped listening.');
  setAct(1);
}

function requestPrint(p: p5) {
  if (ui.print.disabled) return;
  // Render the next frame at 3x, save it, then drop back.
  ui.print.disabled = true;
  printDensity = p.pixelDensity();
  p.pixelDensity(3);
}

function savePrint(p: p5) {
  const canvas = (p.drawingContext as CanvasRenderingContext2D).canvas;
  const restore = printDensity;
  printDensity = 0;
  canvas.toBlob((blob) => {
    if (blob) {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `unknown-signals-${markov.regime.primary}-${Date.now()}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }
    p.pixelDensity(restore);
    ui.print.disabled = false;
  }, 'image/png');
}

function updateReadout(f: AudioFeatures) {
  const r = markov.regime;
  const now = describe(r.primary, r.params);
  ui.law.textContent = [
    `p(x) = ${now} → ridge height`,
    `x ~ ${now} → noise → ridge displacement`,
    `W ~ ${now} → net ${LAYERS.join('·')} → ridge displacement`,
    `Zₙ = (X₁ + … + Xₙ − nμ) / σ√n,  X ~ ${now}`,
  ][act];
  ui.blend.textContent = r.secondary && r.blend > 0.02
    ? `+ ${Math.round(r.blend * 100)}% ${describe(r.secondary, r.secondaryParams!)}`
    : '';
  ui.live.textContent = act === 0
    ? 'each ridge back is the law 1.2 s earlier'
    : act === 3
      ? `n = 1 at the back … ${renderer.plate.lines} at the front · dashed: N(0, 1)`
      : `vol ${f.volume.toFixed(2)}  bass ${f.bass.toFixed(2)}  mid ${f.mid.toFixed(2)}  hi ${f.treble.toFixed(2)}`;
}

function note(text: string) {
  ui.note.textContent = text;
}

function buildUI() {
  const shell = document.createElement('div');
  shell.id = 'signal-ui';
  shell.innerHTML = `
    <header class="head">
      <h1 class="title">Unknown Signals</h1>
      <p class="eyebrow">four studies in probability</p>
      <nav class="acts" aria-label="acts">
        <button type="button" data-act="0">i. silence</button>
        <button type="button" data-act="1">ii. noise</button>
        <button type="button" data-act="2">iii. this computer</button>
        <button type="button" data-act="3">iv. the limit</button>
      </nav>
      <p class="caption" id="caption"></p>
    </header>
    <div class="controls">
      <button type="button" id="hear" class="for-noise" aria-pressed="false">hear it</button>
      <button type="button" id="listen" class="needs-capture">listen to this computer</button>
      <button type="button" id="monitor" class="needs-capture" hidden>listen to this computer</button>
      <button type="button" id="print" title="save this frame as a png (p)">print</button>
      <p class="note" id="note"></p>
    </div>
    <div class="stage" id="stage"></div>
    <footer class="readout" aria-live="off">
      <div id="ro-law"></div>
      <div id="ro-blend"></div>
      <div id="ro-live"></div>
    </footer>
  `;
  document.body.appendChild(shell);

  const $ = <T extends HTMLElement>(sel: string) => shell.querySelector<T>(sel)!;
  const refs = {
    acts: [...shell.querySelectorAll<HTMLButtonElement>('.acts button')],
    hear: $<HTMLButtonElement>('#hear'),
    print: $<HTMLButtonElement>('#print'),
    caption: $('#caption'),
    law: $('#ro-law'),
    blend: $('#ro-blend'),
    live: $('#ro-live'),
    note: $('#note'),
  };

  refs.acts.forEach((b, i) => b.addEventListener('click', () => chooseAct(i as Act)));
  refs.hear.addEventListener('click', () => void toggleHear());
  $('#listen').addEventListener('click', () => void listen(captureDisplayAudio));
  $('#monitor').addEventListener('click', () => void listen(captureMonitor));
  refs.print.addEventListener('click', () => requestPrint(sketchInstance));

  $('#listen').hidden = !canCaptureTab;
  $('#monitor').hidden = !canMonitor;
  if (canMonitor) refs.note.textContent = 'on linux this browser listens to a system monitor.';
  if (selfListen) document.body.classList.add('no-capture');

  // The layout decides where the plate goes; the canvas follows it.
  const stage = $('#stage');
  new ResizeObserver(() => {
    const r = stage.getBoundingClientRect();
    renderer.stage = { x: r.left, y: r.top, w: r.width, h: r.height };
    renderer.plate = plateGeometry(renderer.stage, drive.netAmt);
    refs.caption.textContent = caption(act);
  }).observe(stage);

  document.body.dataset.act = '0';
  refs.acts[0].setAttribute('aria-pressed', 'true');
  return refs;
}

// The friendly-error checker costs frames and misreads minified names as clashes.
p5.disableFriendlyErrors = true;
const sketchInstance = new p5(sketch);
