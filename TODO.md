# TODO — Embedding Pipeline

Status legend: `[ ]` pending · `[~]` in progress · `[x]` done · `[!]` blocked

## Decisions (locked)

- **Encoders:** PyTorch + HuggingFace — frozen ViT-base (images) and AST (audio), 768-d each.
  Faithful to `research.md` (Task B). Installed via `uv`; coexists with `jax[cuda12]`.
- **Storage:** HF-only. Embeddings live in a HuggingFace dataset repo.
  Git tracks `data/embeddings/MANIFEST.json` + the generation script only.
- **`research.md` is frozen** — read-only reference, never edited. Deviations are recorded here.

## Constraints discovered during recon

- FSDD shipped split is **NOT speaker-disjoint** — all 6 speakers appear in train *and* test.
  Must build our own split or cross-modal eval is contaminated by voice identity.
- No `pyarrow`/`datasets`/`librosa`/`soundfile`/`torch`/`transformers`/`timm` installed yet.
- No HF token in env or cache — item 2 is blocked until a token is provided.
- FSDD audio is mono 8kHz, ~0.74s. AST expects 16kHz / 128-mel → requires resampling + mel.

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
