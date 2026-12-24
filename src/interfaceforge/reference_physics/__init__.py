"""Opt-in reference-physics validation: model fidelity versus reference sensitivity.

See ``docs/reference-physics.md``. Entry point:
``iface validate reference-physics CONFIG --out RESULTS``.
"""

from .core import (
    CHECK_REFERENCE,
    COLLECT_EVIDENCE,
    IMPROVE_MLIP,
    NO_ACTION,
    Decision,
    Row,
    decide,
)
from .fixtures import write_fixtures
from .run import dry_run, load_config, run_reference_physics

__all__ = [
    "CHECK_REFERENCE",
    "COLLECT_EVIDENCE",
    "IMPROVE_MLIP",
    "NO_ACTION",
    "Decision",
    "Row",
    "decide",
    "dry_run",
    "load_config",
    "run_reference_physics",
    "write_fixtures",
]
