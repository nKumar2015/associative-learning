"""Pytest bootstrap.

`config.py` re-execs once on Linux (to put torch's bundled cuDNN ahead of Nix's
older copy — see TODO.md). That re-exec replaces the process *after* pytest has
started capturing stdout, so pytest's own output is discarded and the run looks
like it passed silently.

Importing config here, before collection, means the re-exec happens while pytest
is still starting up and its output is preserved.
"""

from associative_learning import config  # noqa: F401  (triggers the libfix)
