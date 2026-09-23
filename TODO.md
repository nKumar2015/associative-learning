# TODO — Embedding Pipeline

Status legend: `[ ]` pending · `[~]` in progress · `[x]` done · `[!]` blocked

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

## 1. Generate embeddings

- [ ] 1.1 Add dependencies: `uv add torch transformers timm librosa soundfile torchaudio pyarrow datasets`
- [ ] 1.2 Audio front-end: WAV → resample to 16kHz → log-Mel (128 mel, AST-compatible hop/window)
- [ ] 1.3 Frozen encoders: ViT for images → 768-d; AST for log-Mels → 768-d (both `eval()` + `no_grad`)
- [ ] 1.4 Build **speaker-disjoint** FSDD split (hold out ≥1 speaker entirely from train)
- [ ] 1.5 Digit-balanced MNIST subsample so image/audio class counts are comparable
- [ ] 1.6 Pair image↔audio embeddings by digit label; keep labels for both modalities
- [ ] 1.7 Persist under `data/embeddings/` with a provenance manifest (encoder ids + revision,
      embedding dim, dtype, git sha, dataset revision, row counts)
- [ ] 1.8 Sanity checks: dims, no NaNs, label balance, split disjointness assertion

## 2. Upload to HuggingFace  `[!] blocked on HF token`

- [ ] 2.1 `huggingface_hub` login (`HF_TOKEN` env or cached token)
- [ ] 2.2 Create dataset repo under user namespace
- [ ] 2.3 Push embeddings + dataset card (provenance, split description, intended use)
- [ ] 2.4 Round-trip verification: re-download and assert checksums match local

## 3. Rewrite `generate_embeddings.py` as the single utility

- [ ] 3.1 One entrypoint that both generates locally and publishes to HF
- [ ] 3.2 Config: encoder choice, embedding dim, dtype, subsample size, split seed
- [ ] 3.3 Download path: fetch from HF when embeddings absent locally
- [ ] 3.4 Keep dataset snapshot download for raw MNIST/FSDD as the first stage
- [ ] 3.5 Clear logging: what was reused vs. regenerated vs. downloaded

## 4. Force-regeneration flag

- [ ] 4.1 `--force` / `--regen` to invalidate cache and rebuild from scratch
- [ ] 4.2 Default: skip when embeddings exist **and** manifest matches
      (encoder id, dim, dtype, dataset revision); regenerate on mismatch
- [ ] 4.3 `--check` dry-run: report what exists / what would be built, write nothing
- [ ] 4.4 Make it usable as a general downloader utility (safe to re-run any time)

## 5. Manifest in git (HF-only strategy)

- [ ] 5.1 Add `.gitignore` negation so `data/embeddings/MANIFEST.json` is tracked
      while the rest of `data/` stays ignored
- [ ] 5.2 Manifest records the HF repo id + revision so a clone can fetch deterministically
- [ ] 5.3 Confirm `git status` shows the manifest and nothing binary

---

## Open questions

- Which speaker(s) to hold out for the FSDD test split? (6 available; hold out 1 = ~17% test)
- MNIST subsample size — pair 1:1 with FSDD per digit (~270/digit), or larger for encoder variance?
- HF dataset repo name / visibility (public vs. private)?
