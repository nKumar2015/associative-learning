# Associative Learning

Cross-modal (image ↔ audio) associative memory via symmetric recurrent networks
trained with Equilibrium Propagation. See `research.md` for the full proposal
and `TODO.md` for current work.

## Documents

| File | Purpose |
|---|---|
| `TASKS.md` | **Start here** — task breakdown for the team |
| `research.md` | Original proposal (frozen, read-only) |
| `TODO.md` | Detailed working log: decisions, findings, debugging history |

## Setup

Requires **Python 3.12+** and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repo-url>
cd associative-learning
uv sync
```

### Configure credentials

Copy the template and fill in your HuggingFace token:

```powershell
# Windows (PowerShell)
Copy-Item .env.example .env
```

```bash
# macOS / Linux
cp .env.example .env
```

Then edit `.env`:

- `HF_TOKEN` — create one at <https://huggingface.co/settings/tokens>.
  A **Read** token is enough to download the shared embeddings dataset.
  A **Write** token is only needed to regenerate/upload embeddings.
- `HF_DATASET_REPO` — already set to the team's dataset repo; leave as-is.

`.env` is gitignored. **Never commit it.** `.env.example` is the committed
template — if you add a new setting, add it there too so teammates stay in sync.

## Datasets and embeddings

Raw MNIST and AudioMNIST snapshots download into `data/` on first run.

Generated embeddings are **not stored in git**. They live in a HuggingFace
dataset repo (`HF_DATASET_REPO`) and are fetched on demand:

```bash
# Download embeddings (uses the shared HF dataset repo)
uv run generate_embeddings.py --download

# Force a full regeneration from raw data (maintainer only)
uv run generate_embeddings.py --force

# Report what exists without writing anything
uv run generate_embeddings.py --check
```

A clone with a Read token needs no regeneration — the shared embeddings are
pulled automatically.

## The core (Equilibrium Propagation)

The critical-path model (`TASKS.md` §A) lives in
`src/associative_learning/eqprop.py`: a symmetric recurrent core over the joint
1536-d `[image | audio]` state, trained with EqProp — free phase forward, then
**symmetric ±β nudging** in the backward pass (via `jax.custom_vjp`, so no
trajectory is stored). Truncated-BPTT is available as a fallback. Inputs are
mean-centred and L2-normalised per modality (`prep.py`), which removes the
anisotropy cone the two frozen spaces otherwise sit in.

```bash
# Smoke-check the wiring in seconds (no results file)
uv run python -m associative_learning.train_core --smoke --group smoke --tag <you>

# A real run (logs to wandb if configured, writes results/core_eqprop.json)
uv run python -m associative_learning.train_core \
    --group core-dev --tag <you> --tag core --steps 2000
```

Per-experiment values are passed at launch, not edited into `.env`:

| Flag | Default | Meaning |
|---|---|---|
| `--algo` | `eqprop` | `eqprop` (custom VJP) or `bptt` (unrolled fallback) |
| `--beta` | `0.1` | nudging factor (symmetric ±β) |
| `--eta` | `0.5` | Forward-Euler step; stability needs `eta * ||W|| < 2` |
| `--lr` / `--weight-decay` | `3e-4` / `1e-4` | AdamW on `(W, b)` |
| `--no-symmetric` | off | plain one-sided nudging (ablation) |
| `--energy` | `tanh` | `tanh` or `quadratic` activation (ablation) |

Diagnostics go to wandb every `--diag-every` steps using the canonical
`METRIC_*` names (`iters_free`, `diverged_frac`, `energy_*`, `grad_signal`,
`beta`, …), plus `spectral_radius`; final retrieval accuracies are written to
`results/*.json` so a number survives without a dashboard.

```bash
uv run pytest        # fast, no GPU, no network
uv run ruff check .  # lint
```

> **Note on results.** Full-cue retrieval is a *sanity check, not the thesis* —
> a single linear map already reaches ~0.94 (`TODO.md`). The core's real claim
> is completion from **degraded** cues, which needs the harness in `TASKS.md` §B.

