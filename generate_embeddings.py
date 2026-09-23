#!/usr/bin/env python3
"""Cross-modal embedding utility: generate, cache, and publish embeddings.

Usage
-----
    uv run generate_embeddings.py              # generate (or reuse if cached)
    uv run generate_embeddings.py --force      # regenerate from scratch
    uv run generate_embeddings.py --check      # report state, write nothing
    uv run generate_embeddings.py --upload     # generate then push to HF
    uv run generate_embeddings.py --download   # fetch embeddings from HF only

Teammates normally need only `--download` (or the default, which will fetch
from HF when nothing is cached locally).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from associative_learning import config, pipeline  # noqa: E402


def main() -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--force", action="store_true",
                   help="regenerate embeddings from scratch, ignoring the cache")
    p.add_argument("--upload", action="store_true",
                   help="push generated embeddings to the HF dataset repo")
    p.add_argument("--download", action="store_true",
                   help="fetch embeddings from HF without generating")
    p.add_argument("--check", action="store_true",
                   help="report state without writing anything")
    args = p.parse_args()

    if args.download:
        from associative_learning import hf
        try:
            hf.download()
        except Exception as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        return 0

    return pipeline.main(
        [a for a in (["--force"] if args.force else [])
         + (["--upload"] if args.upload else [])
         + (["--check"] if args.check else [])]
    )


if __name__ == "__main__":
    raise SystemExit(main())
