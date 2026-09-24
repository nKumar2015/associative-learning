# TODO — Embedding Pipeline

Status legend: `[ ]` pending · `[~]` in progress · `[x]` done · `[!]` blocked

---

## TARGET DEFINITION (locked) — the project's success criterion

> **Amendment to `research.md`.** The proposal is ambiguous between two readings of "pattern
> completion". We adopt (B). `research.md` is frozen and unedited; this supersedes its framing
> for evaluation purposes.

**(A) Associative memory** (classical Hopfield) — retrieve a *stored* pattern from a degraded
cue. Retrieval only; generalizes to stored patterns alone. This is what the proposal's Modern
Hopfield / AiT sections describe.

**(B) Robust learned cross-modal map** (adopted) — given *any* input including **novel, unseen**
items, recover the other modality from a **degraded** cue. This is the actual research goal.

**The model must:**

1. **Reconstruct across modalities, both directions** — image → audio and audio → image.
2. **Generalize to unseen items** — evaluated on held-out speakers and held-out images,
   never on stored/trained patterns.
3. **Tolerate degraded cues** — incomplete, masked, or corrupted images *and* audio, not just
   complete single-modality inputs.

### Why (B) — and why it rescues the thesis

Measured on full-cue, seen-instance retrieval, a **single linear map already reaches 0.94**
(see the alignment study below), and nonlinearity adds only +0.009. So "can the core bind
modalities?" is **not** a sufficient research question — a trivial baseline passes it.

A linear map has **no mechanism for partial cues at all**: it is undefined when handed half an
image. That is a genuine structural gap, so (B) gives the energy-based core a defensible
advantage rather than a baseline it already loses to. The proposal's own claim — "retrieving
complete multimodal configurations from partial unisensory cues" — points the same way.

### Scope decisions

- **Degradation axis is decided at generation/eval time, not by stored embeddings.** Masked or
  corrupted *pixels* require re-encoding through the frozen encoder at evaluation time; the
  cached `.npz` files cannot express a masked input. Pipeline must support re-encoding from raw
  data with a degradation function applied first.
- **Reconstruction output: embedding space (default).** Producing audible audio needs an
  inversion of AST (vocoder / decoder head) that the proposal does not budget for. Treated as
  a stretch goal; see open questions.
- **Metric:** nearest-neighbour accuracy in the target modality for retrieval, plus a
  degradation curve (accuracy vs. cue fraction retained). A retarget metric is used rather than
  raw cosine, since cross-space cosines are not comparable.

### Baselines that must be reported alongside (not chance)

| Baseline | Why it is required |
|---|---|
| **Linear map + imputation** | Fair comparison for partial cues; a plain linear map cannot do them, so it would "win" trivially and meaninglessly |
| InfoNCE dual encoder | Proposal's standard baseline |
| DEQ (`jaxopt.Broyden`) | Proposal's Alternative A |
| Echo State Network | Proposal's Alternative B |

**Reporting rule:** never report cross-modal accuracy against chance alone (0.1). The linear
alignment figure is the honest floor.

---

## Decisions (locked)

- **Encoders:** PyTorch + HuggingFace — frozen ViT-base (images) and AST (audio), 768-d each.
  Faithful to `research.md` (Task B). Installed via `uv`; coexists with `jax[cuda12]`.
- **Audio dataset: AudioMNIST** (`gilkeyio/AudioMNIST` on HF) — what `research.md` prescribes.
  Chosen over FSDD because FSDD's 6 speakers are **all male**, so gender generalization
  could not be tested. AudioMNIST has 60 speakers (48M/12F) + age/accent metadata.
- **Image dataset: MNIST** (`ylecun/mnist`).
- **Storage:** HF-only. Embeddings live in a HuggingFace dataset repo.
  Git tracks `data/embeddings/MANIFEST.json` + the generation script only.
- **`research.md` is frozen** — read-only reference, never edited. Deviations are recorded here.

## Pairing model (corrected)

Embeddings are stored **once per unique sample**; training pairs are formed at training time
by combinatorial index sampling. Pair count is therefore *not* a measure of dataset size.

Pairing is a **Cartesian product and fully symmetric**:

```
P_d = images_d × clips_d        (per digit d)
```

Both directions are first-class targets — `this image → any of these clips` and
`this clip → any of these images` — and they are the two directions of pattern completion
(image→audio, audio→image) arising from the *same* joint attractor.

Because P is a product, the marginal value of one more sample on a side equals the count on
the other side:

| | value of +1 sample |
|---|---|
| ∂P/∂(images) | `clips_d` |
| ∂P/∂(clips) | `images_d` |

So with 2,000 images and 50 clips per digit, one more **clip** buys 2,000 new pairs whereas
one more **image** buys only 50 — audio is the higher-value marginal addition. Equivalently,
for a fixed storage budget `V = images + clips`, pairs are maximized at a **balanced**
allocation `images = clips = V/2`.

Concrete headroom with a speaker-disjoint AudioMNIST split (hold out 12 of 60 speakers,
gender-balanced) against full MNIST:

| Split | images/digit | clips/digit | pairs/digit | total pairs |
|---|---|---|---|---|
| train | 6,000 | 2,400 | 14.4 M | 144 M |
| test | 1,000 | 600 | 0.6 M | 6 M |

Stored vectors are tiny by comparison: 70,000 image + 30,000 audio embeddings = 100,000 vectors
≈ **307 MB at 768-d fp32 (≈ 154 MB fp16)** — trivial for HF. Note all 70,000 MNIST images are
embedded regardless of the speaker split, since images are not speaker-partitioned.

- Caveat: frozen encoders are deterministic, so a reused sample yields a bit-identical vector
  on either side. Diversity across pairs therefore comes from *both* sides equally; re-encoding
  the same sample adds no new information regardless of modality.
- **Deeper limitation:** MNIST and AudioMNIST share only a *label*, never an instance — there
  is no image of a "3" that was spoken as that same "3". This is **label-mediated** rather than
  instance-level cross-modal binding. Valid for the proposal's toy validation, but it must be
  stated, and instance-level claims would require a genuinely paired dataset (e.g. Flickr-SoundNet).

## Dataset splits (both shipped splits leak — must rebuild)

| Dataset | Shipped split | Rows | Speakers | Female |
|---|---|---|---|---|
| AudioMNIST | train (3 files) | 24,000 | 48 | 12 |
| AudioMNIST | test | 6,000 | 12 | **1** |
| FSDD | train / test | 2,700 / 300 | 6 / 6 (same speakers) | 0 |

- Both datasets ship **speaker-leaking** splits — every FSDD speaker is in train *and* test, and
  AudioMNIST's test speakers come from the same population as train.
- AudioMNIST's shipped test set is only **1/12 female (8%)**, so gender analysis on it is
  near-meaningless. Our own split must be **speaker-disjoint AND gender-balanced**.
- `speaker_id` is a **string** (`'01'`, `'33'`, ...) — zero-padded, so sort as strings or cast.
- Each AudioMNIST speaker contributes exactly 500 clips (50/digit). AudioMNIST audio is
  **48 kHz** mono 16-bit (verified `0xbb80` = 48000, *not* 8000) — resample 48k→16k for AST.
  FSDD, by contrast, is genuinely 8 kHz. Use `soxr` (3x faster than `scipy.resample_poly`).
- **No librosa mel needed:** `ASTFeatureExtractor` computes the log-Mel itself — feed it
  16 kHz float waveform and it returns `input_values` (B, 1024, 128). Resampling is the only
  audio preprocessing required.

## Constraints discovered during recon

- No `pyarrow`/`datasets`/`librosa`/`soundfile`/`torch`/`transformers`/`timm` installed yet.
- FSDD/AudioMNIST audio is mono 8kHz. AST expects 16kHz / 128-mel → resample + mel required.
- HF dataset repo `nkumar5/associative-learning-embeddings` is **private** — teammates need
  collaborator access added, a read token alone is insufficient.

## Environment findings (resolved)

### CUDA library conflict — Nix cuDNN vs torch's bundled cuDNN

Installing the encoder stack exposed a three-way CUDA conflict on the Nix dev machine:

| Source | cuDNN | CUDA |
|---|---|---|
| Nix shell (on `LD_LIBRARY_PATH`, wins) | 9.22.0.52 | 12.9 |
| pip, pulled by **jax[cuda12]** | 9.26.0.51 | 12.x |
| pip, pulled by **torch 2.14.0+cu130** | 9.24.0.43 | 13.x |

Symptom: `conv2d` fails with `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`; torch reports
"compiled against (9,24,0) but found runtime (9,22,0)". Note matmul still worked — only
cuDNN-backed ops (conv) fail, which is exactly ViT's patch-embedding layer.

**Fix in use:** a Linux-only bootstrap that prepends torch's bundled `nvidia/*/lib` dirs to
`LD_LIBRARY_PATH` and re-execs once. Verified after fix: torch loads cuDNN 9.24, conv2d works,
and **JAX keeps its GPU**. No-op on Windows/macOS, so teammates are unaffected.

**Alternative considered:** pin torch to a cu12 build to match the Nix cuDNN, avoiding the
shim entirely. Not yet tested.

### Encoder API notes (transformers 5.17.0)

- `ASTFeatureExtractor` returns **`input_values`** (1, 1024, 128) — *not* the older
  `input_features`. `ASTModel.forward` takes `input_values`. Time-first layout.
- `ViTImageProcessor` returns `pixel_values` (1, 3, 224, 224); MNIST 28×28 grayscale must be
  replicated to 3-channel RGB before processing.
- Both encoders emit **768-d** output.

### Audio padding: masking is required (bug found & fixed)

AST pads every clip to **1024 mel frames = 10.24 s**, but AudioMNIST clips average
**0.654 s** (range 0.429–0.838). That is **~94% padding** — mean-pooling over tokens
averages ~6 real frames with ~1210 silent ones, so all clips collapse toward a common
vector (cosine between arbitrary clips was 0.97).

Diagnosis: for digit *d*, same-digit cosine exceeded different-digit by only **+0.006**
— essentially no signal survived. Correct audio digit probe on the full speaker-disjoint
test set was **0.667**, far below the image side's 0.819.

**Fix:** build an attention mask over AST tokens from each clip's true length, pass it to
`ASTModel`, and mean-pool with the same mask. Token layout is
`index = 2 + f * 101 + t` (2 CLS, then 12 frequency bins with time varying fastest),
established **empirically** by correlating per-token activations with clip duration — the
high-variance tokens cluster at `t` ∈ [0, 6], matching the ~5.5 real time-tokens per clip.

Measured on a speaker-disjoint train(4000) -> test(3000) digit probe:

| Pooling | Accuracy | same-minus-diff gap |
|---|---|---|
| plain mean (unmasked) | 0.779 | +0.009 |
| **masked mean** | **0.819** | **+0.044** |
| CLS token | 0.677 | +0.074 |

Masked mean wins on accuracy and separation. Controlled by `AUDIO_MASK_PADDING` (default on).

### Pooling: `pooler_output` is NOT usable (bug found & fixed)

**Do not use `pooler_output` for either encoder.** Verified against the checkpoints:

| Checkpoint | Head present | Pooler weights |
|---|---|---|
| `google/vit-base-patch16-224` | `classifier.weight/bias` (1000-class) | **absent** |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `classifier.dense/layernorm` (527-class) | **absent** |

Neither checkpoint contains `pooler.dense.*`, so `pooler_output` is a **randomly
initialised** projection — silently non-deterministic between runs and semantically
meaningless. The load report flags it as `pooler.dense.weight | MISSING`.

**Fix in use:** mean-pool `last_hidden_state` over the token/time axis (`config.POOLING`,
default `"mean"`). Uses only pretrained weights, is deterministic, and is symmetric across
the two modalities. Verified: two consecutive runs produce bit-identical embeddings, and
same-digit images are more cosine-similar (0.740) than different-digit (0.644).

- The transformer bodies are still pretrained and frozen; only the *pooling* changed.
- `classifier.*` keys loading as `UNEXPECTED` is expected — classification heads are
  dropped when using the bare encoder.

### Throughput (RTX 4070 Laptop, power-saving mode — will be faster in performance mode)

| Encoder | Batch | Precision | Throughput |
|---|---|---|---|
| ViT | 256 | fp16 | **512 img/s** |
| AST | 64–128 | fp32 | **~21 clip/s** |

AST is ~25× slower than ViT and is the pipeline bottleneck. Full MNIST (70k) ≈ 2.3 min;
FSDD (3k) ≈ 2.4 min. AST dominates cost — consider fp16 and batched mel precomputation.

**Memory:** 8 GB GPU **OOMs with both models resident** simultaneously. Load encoders
sequentially (finish all images, free, then audio) or use a smaller batch size.


## Reference numbers (for sizing / expectations)

| Dataset | Rows | Notes |
|---|---|---|
| MNIST | 60,000 train / 10,000 test | 28×28 PNG |
| FSDD | 2,700 train / 300 test | mono 8kHz WAV, balanced 270/digit |

768-d float32 → ~3 KB/sample. FSDD (3k) ≈ 9 MB; MNIST test (10k) ≈ 31 MB; full MNIST (70k) ≈ 215 MB.

---

## Generation results (verified)

Regenerated with masked pooling at git sha `48d77b2`. All arrays checked: no NaNs, no Inf,
no zero rows, exact per-class balance on audio, zero speaker/key overlap between splits.

| Modality | Train → speaker-disjoint test probe | same-vs-diff gap |
|---|---|---|
| image | 0.819 | +0.096 |
| audio | **0.813** (was 0.667 before masking) | +0.029 |

Audio by gender: female 0.826, male 0.800 — no meaningful degradation, so digit signal is not
gender-dependent. This is the sanity floor of the frozen encoders, not a result about the core.

### Zero-shot cross-modal comparison (superseded — see alignment study below)

Comparing the two spaces *with no map fitted* gives exactly chance (0.1):

- raw image–audio cosine ≈ 0.01–0.03 (near-orthogonal)
- no-map centroid retrieval: 0.100 (chance)
- diagonal (0.028) == off-diagonal (0.028) centroid similarity

This is **not** a bug — within-modality retrieval through the identical code path scores
0.813 / 0.815, so the measurement is sound. But it also says nothing about whether the spaces
are *related*, since translating between spaces is exactly what a fitted map does. The
alignment study below supersedes this: with a linear map fitted, the same task reaches 0.94.
Keep this paragraph only as the description of the zero-shot / no-alignment baseline.

### Cosine structure: anisotropy must be removed before interpreting

Raw within/between-digit cosines look anomalous but are not. Transformer embeddings occupy a
narrow cone (anisotropy), so *all* pairs are positively correlated regardless of content.

| | within-digit | between-digit | all-pairs |
|---|---|---|---|
| null (isotropic random in R^768) | — | — | 0.000 ± 0.036 |
| image, raw | +0.748 | +0.654 | **+0.663 (+18 sd)** |
| audio, raw | +0.896 | +0.869 | **+0.871 (+24 sd)** |
| image, mean-centred | **+0.258** | **−0.028** | +0.001 |
| audio, mean-centred | **+0.198** | **−0.021** | +0.001 |

After removing the shared component the ordering is the expected one: within-digit clearly
positive, between-digit ≈ 0 (matching the random-vector null), all-pairs ≈ 0. Effect sizes
1.24 sd (image) / 1.14 sd (audio).

Rank-based check (anisotropy-invariant) — AUC that a random within-digit pair exceeds a random
between-digit pair: image 0.765 train / 0.776 test; audio 0.727 train / 0.701 test. Consistent
across the speaker-disjoint test split, so this is not memorisation.

**Two consequences for the project:**

1. **Never compare raw cosines across the two spaces.** Audio's baseline (0.87) is far higher
   than image's (0.66) purely because AST's cone is narrower, so any cross-modal similarity
   would be dominated by this rather than by content. Mean-centre per modality first.
2. The narrow cone also means two *different* spaces can appear deceptively similar in raw
   cosine, so the near-orthogonal image–audio result (~0.01–0.03) is only meaningful once
   measured against those internal baselines.

### Cross-modal geometry IS linearly recoverable (supersedes the earlier note)

> **Correction.** An earlier version of this file claimed cross-modal geometry was "absent by
> design" based on chance-level retrieval *without* an alignment map. That was wrong. The
> spaces are not unrelated — they are related by a *linear* map; the earlier test simply never
> tried to fit one. Details and evidence below.

**Why the earlier test failed:** comparing two independently pretrained frozen spaces with no
map (nearest-centroid between raw image and audio vectors) is chance **by construction** —
translating between spaces is exactly what a map does. Zero-shot cross-space comparison says
nothing about linear recoverability.

**Correct protocol:** mean-centre per modality (train statistics, to remove the anisotropy cone),
L2-normalise, fit the map on **train speakers only**, evaluate on the **speaker-disjoint test
split**. Association is label-mediated, so pairs are a random image matched to a random
same-digit audio clip.

| Method | img→aud | aud→img | Notes |
|---|---|---|---|
| no map (raw centroids) | 0.100 | 0.100 | chance |
| Procrustes (orthogonal, 20k pairs) | 0.787 | 0.760 | best *rotation* only |
| **ridge linear (20k pairs, λ=1)** | **0.949** | 0.932 | best *general* linear map |
| ridge, test-speaker centroids | 0.918 | — | audio test speakers never seen |
| low-rank k=10 / 32 / 128 | 0.567 / 0.821 / 0.908 | — | monotone in rank |
| shallow MLP (2×512, GELU) | 0.958 | — | vs 0.949 linear → only +0.009 |

**Robustness checks (all passed):**
- Stable across seeds (0,1,2) and fit sizes (5k, 20k): 0.900–0.951.
- Evaluated against **test-speaker** audio centroids: 0.918 (not a train-centroid artifact).
- **Leakage control:** shuffling the audio pairing collapses the map to exactly **0.100**, so
  the accuracy is genuine cross-modal transfer, not memorisation.

**Fair ceiling (same protocol, supervised linear probes on labels):**

| Probe | Accuracy |
|---|---|
| image→image (supervised) | 0.971 |
| audio→audio (supervised) | 0.977 |
| **image→audio via linear map** | **0.936** |

So the linear map at 0.936 nearly saturates what is linearly decodable within either modality
alone (0.971/0.977). Note this is *higher* than the unsupervised nearest-centroid baselines
(0.811/0.813) because supervision is a different task.

**Interpretation - this is the real bar for the EqProp core:**

1. A **single linear layer** already aligns the two frozen spaces to ~0.94. Nonlinearity adds
   almost nothing (MLP 0.958 vs linear 0.949).
2. Therefore "can the core bind modalities?" is **not** a sufficient research question — a
   trivial baseline passes it. The core must be justified on what a static linear map *cannot*
   do: attractor-based pattern completion from partial cues, denoising, capacity limits,
   continual learning without forgetting, O(1)-memory training.
3. Cross-modal retrieval should be reported with the linear baseline alongside, never against
   chance alone.

**Metric caveat:** RSA on 10 class centroids is underpowered and misleading here — it returns
r = −0.157 even for a control pair with an *exact* linear map (residual 0.0000). Rotation-
invariant metrics (RSA, CKA, Procrustes) read low because the true map is general, not
orthogonal; ridge reads high. Do not use RSA/CKA at this sample size to conclude "unrelated".

### Reproducibility: pin encoder revisions

Frozen encoders must be pinned to a **specific revision** for exact reproducibility — upstream
refs move, and encoder changes shift the numbers materially. The manifest records encoder ids,
pooling mode, mask setting, and split seed.

### `--upload` re-generated needlessly (bug found & fixed)

The cache guard read `if not force and manifest_matches(...) and not upload: return`, so
`--upload` *skipped the skip* and recomputed all 100k embeddings (~25 min) before uploading.
Now the cache is reused whenever it is current, independent of `--upload`, and a matching
manifest uploads the existing files directly. `--check` also reports `cache usable`.

Debugging note: this looked like a stalled upload partly because the invocation was piped to
`tail`, which buffers until exit and produced no output — two independent causes for one
symptom. Prefer redirecting long jobs to a file rather than piping through `tail`.




## 1. Generate embeddings

- [x] 1.1 Add dependencies: `uv add torch transformers timm librosa soundfile torchaudio pyarrow datasets`
- [x] 1.2 Audio front-end: resample to 16 kHz (`soxr`); AST computes log-Mel itself (no librosa needed)
- [x] 1.3 Frozen encoders: ViT (images), AST (audio) — mean-pooled 768-d
- [x] 1.4 Speaker-disjoint, gender-balanced split (48 train / 12 test speakers, 3000F/3000M in test)
- [x] 1.5 Full MNIST embedded (all 70k); AudioMNIST fully embedded (30k)
- [x] 1.6 Labels retained per modality; audio carries `speaker_id` + `gender`
- [x] 1.7 Provenance manifest written (`data/embeddings/MANIFEST.json`)
- [x] 1.8 Sanity checks: dims, NaNs, label balance, split disjointness — all pass

## 2. Upload to HuggingFace

- [x] 2.1 `huggingface_hub` auth via `HF_TOKEN` in `.env` (verified as `Nkumar5`)
- [x] 2.2 Dataset repo: `nkumar5/associative-learning-embeddings` (**private**)
- [x] 2.3 Pushed embeddings + dataset card — 285 MB, 4 `.npz` + manifest + README
- [x] 2.4 Round-trip verified: all 5 checksums match local; downloaded arrays are
      valid, float32, no NaNs, 10 classes each
- [ ] 2.5 Add teammates as collaborators (private repo — a read token alone is not enough)

## 3. `generate_embeddings.py` as the single utility

- [x] 3.1 One entrypoint that both generates locally and publishes to HF
- [x] 3.2 Config: encoder choice, embedding dim, dtype, pooling, split size/seed
- [x] 3.3 Download path: `--download` fetches embeddings from HF
- [x] 3.4 Raw dataset snapshot download as the first stage
- [x] 3.5 Clear logging: what was reused vs. regenerated vs. downloaded

## 4. Force-regeneration flag

- [x] 4.1 `--force` invalidates the cache and rebuilds from scratch
- [x] 4.2 Default: skip when embeddings exist **and** manifest matches
      (encoder ids, pooling, mask setting, dim, dtype); regenerate on mismatch
- [x] 4.3 `--check` dry-run: report what exists, write nothing
- [x] 4.4 Safe to re-run as a general downloader utility

## 5. Manifest in git (HF-only strategy)

- [x] 5.1 `.gitignore` uses `data/*` + negation so `MANIFEST.json` is tracked
      (a plain `data/` exclusion cannot be undone from below — verified by exit code)
- [x] 5.2 Manifest records HF repo id + revision for deterministic fetches
- [ ] 5.3 Commit the final (regenerated) manifest; confirm no binaries staged

---

## 6. Degraded-cue + generalization harness (REQUIRED by the target definition)

This is new work created by adopting target (B). Without it there is no way to measure the
project's actual claim, so it is a prerequisite for evaluating the core.

- [ ] 6.1 Define degradation functions
  - images: random patch masking, pixel dropout, occlusion, additive noise
  - audio: time-frame masking, frequency-band masking, waveform noise, truncation
  - parameterised by a **retained-fraction** so results plot as a curve, not a single point
- [ ] 6.2 Re-encoding path: apply degradation to raw MNIST/AudioMNIST *before* the frozen
      encoder, so masked pixels/frames are genuinely absent (cached `.npz` cannot express this)
- [ ] 6.3 Cache degraded variants, or encode on the fly — decide based on cost (AST ~21 clips/s)
- [ ] 6.4 Unseen-item protocol: evaluate on held-out speakers AND held-out images; assert no
      test key appears in training
- [ ] 6.5 Metrics: target-modality nearest-neighbour accuracy, plus degradation curves
      (accuracy vs retained fraction), reported per modality and per direction
- [ ] 6.6 **Linear-map-with-imputation baseline** for a fair partial-cue comparison
- [ ] 6.7 Sanity baseline: measure the trivial floor (retrieve by image-side class statistics)
      to confirm the task is not solvable without the cue

## 7. Reconstruction output (stretch — decide scope)

- [ ] 7.1 Decide: embedding-space reconstruction only, or audible output?
- [ ] 7.2 If audible: train/invert a decoder (vocoder) from AST embeddings to waveform.
      Nontrivial and **not budgeted in the proposal** — treat as stretch, not core.
- [ ] 7.3 If embedding-only: state clearly in the writeup that "reconstruction" means
      recovering the target embedding, not the waveform, and avoid implying audible output.

---

## 8. Decoder + reconstruction (RESOLVED — route 1, trained heads)

**Decision:** core operates on **pooled 768-d vectors**; reconstruction to mel/waveform goes
through a **separately trained decoder head**. The core is never token-level.

### Why pooled, not token-level

The core's state is `s = [image rep | audio rep]` and its symmetric `W` grows as `N²`:

| Representation | N | `W` params | fp32 |
|---|---|---|---|
| **pooled (chosen)** | 1,536 | 2.4 M | **9 MB** |
| image tokens + unpadded audio | 208,128 | 4.3e10 | **173 GB** |
| all tokens, padded | 1,083,648 | 1.2e12 | 4.7 TB |

An 8 GB GPU supports dense `W` only to `N ≈ 44k`, so token-level is infeasible dense by ~4
orders of magnitude. (A factorised/LSE formulation storing patterns rather than `W` would change
this — see open questions — but it is not on the critical path.)

### Feasibility: measured, both directions work

Trained decoder heads from pooled embeddings (scripts in `experiments/`):

| | Image (ViT → 28×28 pixels) | Audio (AST → 64×128 log-mel) |
|---|---|---|
| Variance explained | **0.538** | **0.618** |
| Per-sample correlation | **0.810** | **0.754** |
| Digit decodable from *reconstruction* | **0.849** | **0.484** |
| Digit decodable from *ground truth* | 0.831 | 0.468 |

Reconstruction preserves essentially all class-relevant information (in both cases it matches
or slightly exceeds ground truth, i.e. it is not the bottleneck). So route 1 is not a
compromise — pooled embeddings carry enough to rebuild usable mel/pixels.

- Mel → waveform needs no new model: mel round-trip error is only 6–9%, and pseudo-inverse +
  Griffin-Lim gives ~0.22–0.38 spectral error. Set against ~1.5–1.8 for phase-loss alone.
- **There is no frozen decoder to use.** ViT/AST are frozen *encoders* only; inversion is not
  what they were trained for. The decoder is a component we train.

### Modality-agnostic core (generality argument)

The core only ever sees `embedding_A → embedding_B`, so it is agnostic to which encoders
produced them. Swapping an encoder pair is a config change, not a rewrite:

- strengthens the claim: the method learns **any** paired data, not just ViT/AST specifics
- decouples results from encoder-side confounds (we hit three: random pooler, padding
  dilution, anisotropy cone — all encoder artefacts, all capable of masquerading as findings)
- allows a fully-reconstructive pipeline with pretrained decode paths, e.g. a neural audio
  codec (`encodec`, `dac` — not yet installed) or an image VAE

- [ ] 8.1 Train + save the image decoder head (ViT 768 → 28×28)
- [ ] 8.2 Train + save the audio decoder head (AST 768 → 64×128 log-mel)
- [ ] 8.3 Mel → waveform stage (pseudo-inverse + Griffin-Lim); verify perceptually
- [ ] 8.4 Quality metrics for reconstruction: spectral distance + digit-preservation probe
      (not raw waveform correlation — phase-free reconstruction does not align sample-wise)
- [ ] 8.5 Make encoder pair configurable to demonstrate modality-agnosticism

### Encoder choice (settled)

Classic CNN vs ViT makes no difference to cross-modal alignability:

| Image encoder | Dim | img→aud (train→test) |
|---|---|---|
| ViT-base (pretrained) | 768 | 0.949 |
| ResNet-18 (classic CNN) | 512 | 0.947 |

So the effect is a property of the task, not of transformer encoders. **Keep ViT + AST**
(doc-faithful) — switching would cost dimension for no gain. `experiments/encoder_ablation.py`.

---

## Open questions

- ~~Which speaker(s) to hold out for the test split?~~ **Resolved:** 12 of 60, gender-balanced.
- ~~MNIST subsample size?~~ **Resolved:** all 70k (154 MB fp16 equivalent on HF).
- HF dataset repo visibility — currently **private**; make public or add collaborators?
- ~~Could a linear map bridge the frozen spaces?~~ **Resolved:** yes, 0.94 — see alignment study.
- **Decoder scope:** embedding-space only, or add a vocoder for audible reconstruction? Affects
  the timeline materially; the proposal does not budget for it.
- **Degradation realism:** synthetic masks (patch/time-band) versus something closer to real
  sensor failure. Synthetic is standard and reproducible; note the limitation either way.
- **Class-count ceiling:** 10 classes in 768-d is linearly easy. Does (B) need a harder
  dataset (more classes, or genuinely instance-paired data) to be convincing?
