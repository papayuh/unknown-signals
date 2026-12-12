# Unknown Signals

![Unknown Signals: white density ridges on black, a law drifting and then its partial sums walking toward the normal curve](docs/preview.webp)

Four studies in probability, drawn as stacked white ridges on black.

Live at https://papayuh.github.io/unknown-signals/

## What you're looking at

Every line is a probability density: a real formula, evaluated live. Nine laws take turns (gaussian, uniform, poisson, exponential, beta, binomial, gamma, lognormal, pareto), and a Markov switcher glides from one to the next.

1. **Silence.** The front ridge is the current law. Each ridge behind it is the same law 1.2 s earlier, so the stack is a history of its parameters drifting. Drag across the plate (or use the arrow keys) to set the two parameters yourself: left/right is the first one, up/down the second. What you drew walks back through the stack.
2. **Noise.** Sound made only from samples of that law: Poisson-timed sine grains whose pitch and loudness are draws, over a bed of per-sample draws. It shakes the plate, and every sample lands as a tick in a rug under it. Silent until you press **hear it**.
3. **This computer.** Whatever the computer is playing goes through a tiny hand-written network (16 → 10 → 8 → 8, tanh) drawn above the plate. Its weights are samples from the current law and re-draw as the law moves; its outputs bend the ridges. On phones and browsers that can't share audio, the network listens to act II's noise instead.
4. **The limit.** The central limit theorem, computed. Ridge _n_ from the back is the exact law of X₁ + … + Xₙ, rescaled to mean 0 and sd 1. One draw at the back, up to 64 at the front, and the dashed line over the front ridge is N(0, 1). Skewed laws visibly straighten out; discrete ones start as a comb of stems and melt into a curve; pareto near α = 2 gets there last.

Left alone, the piece drifts silence → noise → limit. The corner readout shows the live law, e.g. `x ~ gamma(k=2.30, θ=0.80) → noise → ridge displacement`.

## What's hard about it

- **The math is real, and checked.** Each law has a density, a sampler and closed-form moments. `npm run check` integrates every density to 1 and compares 40,000 draws against the stated mean and sd, at several points in the drift.
- **Act IV is exact, not simulated.** The law is put on a lattice (its integers, or 80 bins reaching 7 sd past the mean) and convolved with itself up to 64 times. That's a few million multiply-adds, so the stack is rebuilt 8 convolutions per frame instead of all at once, which keeps a phone at frame rate. The check confirms every partial sum keeps mass 1 with mean nμ and sd √n·σ, that 12 exponentials match their closed form gamma(12, 1/λ), that sums of real draws have the spread the convolution predicts, and that every law ends closer to N(0, 1) than it started.
- **Time is a dimension.** Ridges look back in engine time, not frames, so the drag is recorded against that clock in a ring buffer: your hand shows up in the ridge in front first, then in each one behind it.
- **Sound from draws.** Act II renders its audio sample by sample from the distributions and analyses its own output (levels plus a 16-band filterbank) to drive the plate, whether or not you're listening.
- **Hidden lines.** Each ridge is filled black, then inked, back to front, so nearer ridges hide farther ones. That's the whole look: no colour, no gradients, no glow.

## Run it

```sh
npm install
npm run dev     # http://localhost:5173/unknown-signals/
npm run build   # typecheck + production build into dist/
npm run check   # densities integrate to 1, samplers match moments, partial sums behave
```

Pushing to `main` deploys to GitHub Pages via `.github/workflows/deploy.yml`.

## Controls

- `1` `2` `3` `4` switch acts. Drag the plate or use the arrow keys to set the law's parameters.
- **print** (or `p`) saves the current frame as a 3x PNG.
- **listen to this computer** (act III):
  - Desktop Chrome / Edge: opens the share picker. Pick a tab and keep "share tab audio" ticked (on Windows and ChromeOS you can share the entire screen with system audio).
  - Firefox on Linux: opens every PipeWire / PulseAudio "Monitor of …" input, which is true system audio. Chrome filters those devices out, so it uses tab sharing instead.
  - Safari, other Firefox, phones: no capture, so act III listens to act II's noise.
- Respects `prefers-reduced-motion`: no automatic act changes, slower drift, gentler noise.

## Code

- `src/engine/distributions.ts`: densities, samplers, moments, parameter knobs and drift
- `src/engine/limit.ts`: lattice laws, convolution, the partial-sum stack for act IV
- `src/engine/hand.ts`: dragging the parameters, remembered against engine time
- `src/engine/markov.ts`: regime switching and blending
- `src/engine/network.ts`: the tiny net
- `src/audio/synth.ts`: act II noise and its filterbank; `src/audio/analyzer.ts`, `src/audio/capture.ts`: act III input
- `src/visual/`: the ridges, the rug of samples, the network diagram
