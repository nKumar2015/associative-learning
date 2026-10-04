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

Raw MNIST and FSDD snapshots download into `data/` on first run.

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
