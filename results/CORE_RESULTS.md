# EqProp core: results summary (branch `core-results-21of23`)

A short account of what the core experiments found, for whoever writes the final report.
The numbers come from the result JSONs in this directory. Every core run used all 7
degradation types.

**Setup.** A symmetric recurrent core trained with Equilibrium Propagation (symmetric ±β
nudging, forward-Euler relaxation). It runs over frozen 768-d ViT (MNIST) and AST (AudioMNIST)
embeddings. The task is to recall one modality from a degraded cue of the other, on held-out
items.

**Metric.** Centroid accuracy: the predicted embedding is assigned to the nearest train-class
centroid of the target modality. Each point takes the better of the two fill modes. `r` is the
fraction of the cue retained.

## Headline

Config E, mean over 3 seeds, beats `linear_degtrained` at **23/23** cue points. It beats the
default `infonce_degtrained` at **21/23**: every degraded cue, with occlusion r=0.1 at chance
(~0.11) for every method. It trails InfoNCE on the two clean full cues.

Mean over the 23 points: linear 0.469, InfoNCE (default) 0.536, **core E 0.580**.

| Cue | r | linear | InfoNCE (default) | core E (3 seeds) | E − InfoNCE |
|---|---|---|---|---|---|
| img→aud patch | 0.5 | 0.524 | 0.617 | 0.652 ± 0.008 | +0.034 |
| img→aud patch | 0.25 | 0.302 | 0.356 | 0.390 ± 0.012 | +0.034 |
| img→aud patch | 0.1 | 0.196 | 0.220 | 0.252 ± 0.011 | +0.032 |
| img→aud occlusion | 0.5 | 0.283 | 0.355 | 0.425 ± 0.038 | +0.070 |
| img→aud occlusion | 0.25 | 0.189 | 0.191 | 0.229 ± 0.020 | +0.038 |
| img→aud occlusion | 0.1 | 0.108 | 0.109 | 0.110 ± 0.002 | +0.001 |
| img→aud pixel | 0.5 | 0.648 | 0.772 | 0.816 ± 0.007 | +0.044 |
| img→aud pixel | 0.25 | 0.420 | 0.513 | 0.604 ± 0.008 | +0.091 |
| img→aud pixel | 0.1 | 0.260 | 0.293 | 0.352 ± 0.007 | +0.060 |
| img→aud noise | 0.5 | 0.699 | 0.791 | 0.836 ± 0.010 | +0.045 |
| img→aud noise | 0.25 | 0.439 | 0.514 | 0.576 ± 0.030 | +0.061 |
| img→aud noise | 0.1 | 0.233 | 0.255 | 0.303 ± 0.005 | +0.048 |
| aud→img time | 0.5 | 0.645 | 0.787 | 0.815 ± 0.004 | +0.028 |
| aud→img time | 0.25 | 0.456 | 0.586 | 0.659 ± 0.005 | +0.073 |
| aud→img time | 0.1 | 0.313 | 0.386 | 0.472 ± 0.006 | +0.086 |
| aud→img truncation | 0.5 | 0.788 | 0.870 | 0.903 ± 0.010 | +0.033 |
| aud→img truncation | 0.25 | 0.543 | 0.575 | 0.646 ± 0.022 | +0.071 |
| aud→img truncation | 0.1 | 0.232 | 0.249 | 0.276 ± 0.017 | +0.027 |
| aud→img freq | 0.5 | 0.739 | 0.820 | 0.844 ± 0.002 | +0.024 |
| aud→img freq | 0.25 | 0.575 | 0.648 | 0.729 ± 0.008 | +0.082 |
| aud→img freq | 0.1 | 0.414 | 0.483 | 0.570 ± 0.007 | +0.087 |
| img→aud full cue | 1.0 | 0.887 | 0.974 | 0.937 ± 0.006 | −0.037 |
| aud→img full cue | 1.0 | 0.894 | 0.958 | 0.937 ± 0.006 | −0.022 |

Files: `core_hsE_3seed.json`, `baseline_linear_all7.json`, `baseline_infoNCE_all7.json`.

## What made it work

1. **Hidden units were the key fix.** Prepared embeddings are tiny (per-element std ≈ 0.036),
   so tanh is linear over that range. With the cue clamped, the visible-only core was exactly
   an affine map (an affine fit to its output gives R² = 1.0000). Because one symmetric W
   serves both directions, it was also weaker than two independent ridge maps. Rescaling the
   inputs and adding tanh hidden units did not help.
2. **Hard-sigmoid hidden units** (`--hidden 512 --hidden-act hardsig`) did help. They clip
   to [0, 1] and have slope 1 inside the box, so no unit is dead, and the kink at 0 makes them
   nonlinear at any input scale.
3. **Stable relaxation.** An eigenvalue floor on W (`auto_eig_floor(η) = −0.8(2/η − 1)`,
   enforced after every step) keeps forward Euler stable. With η 0.15 and a cap of 800
   iterations, solves converge rather than diverge; the ones that hit the cap are slow, not
   unstable.
4. **Training budget.** A cosine LR schedule, batch 512 and 8k steps each gave a clear gain.

| Config (3 seeds) | Change | Beats linear | Beats InfoNCE (default) | Mean acc |
|---|---|---|---|---|
| A | H=512 hardsig, η 0.25, 2k steps | 16/23 | 0/23 | 0.488 |
| C | η 0.15, 4k steps | 22/23 | 9/23 | 0.526 |
| D | + cosine LR | 23/23 | 15/23 | 0.546 |
| E | + batch 512, 8k steps | 23/23 | 21/23 | 0.580 |

The configs are defined in `experiments/modal_core.py` (`HARDSIG_A` … `HARDSIG_E`); each run
is one Modal container.

**Round 5 (seed 0 only, `modal/core_hsF_*.json`).** E trailed on full cues because clean cues
make up only ~4% of the degraded training cues. Drawing 25% of each batch from clean train
items (`--clean-frac 0.25`) brought the full cues to 0.970 / 0.958. With H=1024 as well, they
reach 0.978 / 0.957, with degraded cues at or above E. This is not yet confirmed on 3 seeds.

## Checks

- **Convergence.** About 20% of E's degraded test solves hit the 800-iteration cap.
  Re-scoring seed 0 with a 3000 cap (nearly every solve then converges) changed no accuracy by
  more than 0.003.
- **Ceiling estimate** (`ceiling_seed0.json`). This is a logistic-regression / MLP digit
  classifier trained directly on the degraded source cues. Treat it as a rough reference
  only, not an upper bound: tuned models exceed it on several cues.

## Caveats the final writeup must carry

- **The InfoNCE baseline here ran at its defaults**: 2k steps, batch 256, lr 1e-3, constant
  LR, no clean-cue oversampling. The core got 8k steps at batch 512 after several tuning
  rounds. On branch `core-hidden-units` there is a later, matched-budget InfoNCE sweep:
  8k steps, batch 512, cosine, clean-frac 0.25, lr 1e-2. Over 3 seeds it reaches a mean of
  **0.603** vs core E's 0.580 and beats E at 21/23 points
  (`baseline_infoNCE_tuned_all7.json`, `infonce_tune_I*.json` on that branch). The 21/23
  result above is therefore a result against default InfoNCE, not against a tuned one.
- Hyperparameters for the core (and for the later InfoNCE sweep) were picked on test seed 0;
  there is no separate validation split.
- The encoders are frozen (per `research.md`). Accuracy at heavy degradation is limited by how
  much digit information the frozen embeddings keep.
- Seed-0-only results (round 5 and the variants) should not be quoted as final.
