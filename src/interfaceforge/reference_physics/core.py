"""Shared records, statuses, tolerances and units for reference-physics validation.

Every number this stage reports is one :class:`Row`. A row belongs to exactly
one *comparison*:

``model_fidelity``
    the model against the DFT level it was trained on;
``reference_sensitivity``
    that DFT level against a second functional, volume protocol or numerical
    protocol on like geometries;
``independent_evidence``
    a reference against a measurement that does not share its approximations;
``consistency_control`` / ``reference_geometry``
    controls and descriptive statistics that carry no verdict on the model.

Statuses are kept separate per comparison. A missing tolerance yields
``measured`` (a number, no verdict); a missing comparator yields ``untested``.
Neither can ever be a pass.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ConfigurationError

EVIDENCE_CLASSES = ("synthetic", "campaign")

FIDELITY = "model_fidelity"
SENSITIVITY = "reference_sensitivity"
INDEPENDENT = "independent_evidence"
CONTROL = "consistency_control"
GEOMETRY = "reference_geometry"

PASS, FAIL, MEASURED, UNTESTED = "pass", "fail", "measured", "untested"
PARTIAL = "partial"
INSENSITIVE, SENSITIVE = "insensitive", "sensitive"
CONSISTENT, INCONSISTENT = "consistent", "inconsistent"

# (within tolerance, outside tolerance) per comparison.
_VERDICTS = {
    FIDELITY: (PASS, FAIL),
    SENSITIVITY: (INSENSITIVE, SENSITIVE),
    INDEPENDENT: (CONSISTENT, INCONSISTENT),
    CONTROL: (PASS, FAIL),
    GEOMETRY: (MEASURED, MEASURED),
}

IMPROVE_MLIP = "improve_mlip"
CHECK_REFERENCE = "check_dft_reference"
COLLECT_EVIDENCE = "collect_missing_evidence"
NO_ACTION = "no_action"

_FORCE_TO_EV_ANG = {
    "eV/Ang": 1.0,
    "eV/A": 1.0,
    "eV/Å": 1.0,
    "meV/Ang": 1e-3,
    "meV/A": 1e-3,
    "meV/Å": 1e-3,
    "Ha/Bohr": 51.42206747632595,
    "Ry/Bohr": 25.711033738162975,
}
_LENGTH_TO_ANG = {"Ang": 1.0, "A": 1.0, "Å": 1.0, "Bohr": 0.529177210903, "nm": 10.0}
_ENERGY_TO_EV = {"eV": 1.0, "meV": 1e-3, "Ha": 27.211386245988, "Ry": 13.605693122994}


def unit_factor(kind: str, unit: Any, where: str) -> float:
    """Factor to eV/Å, Å or eV. An absent or unknown unit is a configuration error."""
    table = {"force": _FORCE_TO_EV_ANG, "length": _LENGTH_TO_ANG, "energy": _ENERGY_TO_EV}[kind]
    if unit not in table:
        raise ConfigurationError(
            f"{where}: {kind} unit {unit!r} is not declared or not recognized; "
            f"use one of {sorted(table)}"
        )
    return table[unit]


@dataclass(frozen=True)
class Tolerance:
    key: str
    value: float
    unit: str
    rationale: str


def load_tolerances(raw: Any, where: str) -> dict[str, Tolerance]:
    """Tolerances need a value, a unit and a recorded rationale; nothing is defaulted."""
    out: dict[str, Tolerance] = {}
    if raw is None:
        return out
    if not isinstance(raw, Mapping):
        raise ConfigurationError(f"{where}: tolerances must be a mapping")
    for key, item in raw.items():
        if not isinstance(item, Mapping):
            raise ConfigurationError(f"{where}: tolerance {key!r} must be a mapping")
        missing = [name for name in ("value", "unit", "rationale") if not item.get(name)
                   and item.get(name) != 0]
        if missing:
            raise ConfigurationError(
                f"{where}: tolerance {key!r} lacks {', '.join(missing)}; a tolerance without "
                "a unit and a recorded rationale is not applied. Remove it to report the "
                "measurement without a verdict."
            )
        value = float(item["value"])
        if not math.isfinite(value) or value < 0:
            raise ConfigurationError(f"{where}: tolerance {key!r} must be finite and >= 0")
        out[str(key)] = Tolerance(str(key), value, str(item["unit"]), str(item["rationale"]))
    return out


@dataclass
class Row:
    system: str
    check: str
    comparison: str
    observable: str
    metric: str
    value: float | None
    unit: str
    status: str = MEASURED
    group: str = "all"
    subset: str = "all_atoms"
    comparator: str = ""
    tolerance: float | None = None
    tolerance_rationale: str = ""
    n_trajectories: int | None = None
    n_frames: int | None = None
    n_atoms: int | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    uncertainty: str = ""
    flags: list[str] = field(default_factory=list)
    detail: str = ""

    def as_dict(self, evidence: str) -> dict[str, Any]:
        def number(value: Any) -> Any:
            if value is None:
                return ""
            if isinstance(value, float):
                return float(f"{value:.6g}")
            return value

        return {
            "evidence": evidence,
            "system": self.system,
            "check": self.check,
            "comparison": self.comparison,
            "comparator": self.comparator,
            "observable": self.observable,
            "subset": self.subset,
            "group": self.group,
            "metric": self.metric,
            "value": number(self.value),
            "unit": self.unit,
            "tolerance": number(self.tolerance),
            "tolerance_rationale": self.tolerance_rationale,
            "status": self.status,
            "n_trajectories": number(self.n_trajectories),
            "n_frames": number(self.n_frames),
            "n_atoms": number(self.n_atoms),
            "ci_low": number(self.ci_low),
            "ci_high": number(self.ci_high),
            "uncertainty": self.uncertainty,
            "flags": ";".join(self.flags),
            "detail": self.detail,
        }


METRIC_COLUMNS = list(
    Row("", "", "", "", "", None, "").as_dict("synthetic")
)
EXCLUSION_COLUMNS = [
    "evidence", "system", "check", "role", "campaign", "trajectory", "source_frame",
    "reason", "detail",
]
WORST_COLUMNS = [
    "evidence", "system", "check", "comparison", "subset", "group", "rank", "campaign",
    "trajectory", "source_frame", "atom_index", "species", "error_meV_per_Ang",
    "reference_force_meV_per_Ang", "context",
]


def judge(
    row: Row,
    tolerances: Mapping[str, Tolerance],
    key: str,
    *,
    absolute: bool = True,
    blocked: str | None = None,
) -> Row:
    """Set ``row.status`` from the configured tolerance ``key``.

    ``blocked`` (a reason) forces ``untested`` whatever the value: used when a
    comparator is missing or the two sides are not on like conditions.
    """
    within, outside = _VERDICTS[row.comparison]
    if blocked:
        row.status = UNTESTED
        row.detail = f"{blocked}; {row.detail}" if row.detail else blocked
        return row
    if row.value is None or not math.isfinite(row.value):
        row.status = UNTESTED
        row.value = None
        return row
    tolerance = tolerances.get(key)
    if tolerance is None:
        row.status = MEASURED
        row.flags.append(f"no_tolerance:{key}")
        return row
    if tolerance.unit != row.unit:
        raise ConfigurationError(
            f"tolerance {key!r} is in {tolerance.unit!r} but the metric is in {row.unit!r}"
        )
    row.tolerance = tolerance.value
    row.tolerance_rationale = tolerance.rationale
    measured = abs(row.value) if absolute else row.value
    row.status = within if measured <= tolerance.value else outside
    return row


def untested(
    system: str, check: str, comparison: str, observable: str, reason: str, **extra: Any
) -> Row:
    """A row for a comparison that could not be made. Never a pass."""
    return Row(
        system, check, comparison, observable, extra.pop("metric", "not_computed"), None,
        extra.pop("unit", ""), status=UNTESTED, detail=reason, **extra,
    )


@dataclass
class Decision:
    system: str
    observable: str
    fidelity: str
    sensitivity: str
    decision: str
    reason: str
    missing: list[str] = field(default_factory=list)


def decide(system: str, observable: str, rows: Sequence[Row]) -> Decision:
    """Improve the MLIP, check the DFT reference, or collect missing evidence.

    A sensitive reference is a reason to *check* it. It is never reported as
    wrong here: that needs an ``independent_evidence`` comparison.
    """
    def roll(comparison: str, bad: str, good: str) -> tuple[str, list[str]]:
        mine = [r for r in rows if r.comparison == comparison]
        gaps = [r.detail or "no comparator" for r in mine if r.status == UNTESTED]
        gaps += [f"{r.metric}: no tolerance configured, measurement only" for r in mine
                 if r.status == MEASURED]
        statuses = {r.status for r in mine}
        if not mine:
            return UNTESTED, ["no comparison configured"]
        if bad in statuses:
            return bad, gaps
        if UNTESTED in statuses:
            # A verdict on part of an observable is not a verdict on the observable.
            return (UNTESTED if statuses <= {UNTESTED, MEASURED} else PARTIAL), gaps
        if good in statuses:
            return good, gaps
        return MEASURED, gaps

    fidelity, fidelity_gaps = roll(FIDELITY, FAIL, PASS)
    sensitivity, sensitivity_gaps = roll(SENSITIVITY, SENSITIVE, INSENSITIVE)
    independent = [r for r in rows if r.comparison == INDEPENDENT and r.status != UNTESTED]
    caveats = sorted({flag.split(":")[0] for r in rows if r.comparison == FIDELITY
                      for flag in r.flags
                      if flag.split(":")[0] in {"sparse", "split_unknown",
                                                "trajectory_shared_with_training",
                                                "conditions_unknown", "unresolved_near_tie"}})
    missing = sorted({f"fidelity: {g}" for g in fidelity_gaps}
                     | {f"sensitivity: {g}" for g in sensitivity_gaps})

    if fidelity == FAIL:
        decision = IMPROVE_MLIP
        reason = "the model misses its own DFT level beyond tolerance"
        if sensitivity == SENSITIVE:
            reason += ("; the reference is also protocol-sensitive here, so check it before "
                       "training harder on it")
        elif sensitivity != INSENSITIVE:
            reason += "; reference sensitivity is not established for this observable"
    elif fidelity == PASS and sensitivity == SENSITIVE:
        decision = CHECK_REFERENCE
        reason = ("the model reproduces its DFT level, and that level disagrees with the second "
                  "protocol. This establishes sensitivity, not which reference is right")
        if not independent:
            reason += "; no independent evidence is configured to decide between them"
            missing.append("independent evidence to discriminate between the two references")
    elif fidelity == PASS and sensitivity == INSENSITIVE:
        decision = NO_ACTION
        reason = "model fidelity and reference sensitivity are both within tolerance"
    else:
        decision = COLLECT_EVIDENCE
        reason = "no verdict is supported: " + (
            "model fidelity is not established" if fidelity != PASS
            else "reference sensitivity is not established"
        )
    if caveats:
        reason += f" (caveats: {', '.join(caveats)})"
    return Decision(system, observable, fidelity, sensitivity, decision, reason, missing)


@dataclass
class CheckResult:
    system: str
    check: str
    rows: list[Row] = field(default_factory=list)
    exclusions: list[dict[str, Any]] = field(default_factory=list)
    worst: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[Decision] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    inputs: list[Path] = field(default_factory=list)
    counts: dict[str, Any] = field(default_factory=dict)
    plot: dict[str, Any] = field(default_factory=dict)
    weakest: dict[str, Any] | None = None

    def exclude(self, role: str, key: Sequence[Any], reason: str, detail: str = "") -> None:
        campaign, trajectory, frame = (list(key) + ["", "", ""])[:3]
        self.exclusions.append({
            "system": self.system, "check": self.check, "role": role, "campaign": campaign,
            "trajectory": trajectory, "source_frame": frame, "reason": reason, "detail": detail,
        })

    def decide_all(self) -> None:
        observables: dict[str, list[Row]] = {}
        for row in self.rows:
            observables.setdefault(row.observable, []).append(row)
        for observable, rows in observables.items():
            if any(r.comparison in (FIDELITY, SENSITIVITY) for r in rows):
                self.decisions.append(decide(self.system, observable, rows))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bootstrap_rmse_ci(
    sum_sq: np.ndarray, count: np.ndarray, *, samples: int, seed: int
) -> tuple[float, float] | None:
    """95 % interval of a pooled RMSE from resampling whole trajectories.

    ``sum_sq`` and ``count`` hold one entry per independent trajectory. Atoms
    and frames of one trajectory are correlated, so they are never resampled
    individually.
    """
    keep = count > 0
    sum_sq, count = sum_sq[keep], count[keep]
    if len(count) < 2:
        return None
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(count), size=(samples, len(count)))
    values = np.sqrt(sum_sq[picks].sum(axis=1) / count[picks].sum(axis=1))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def sparse_flags(n_trajectories: int, n_atoms: int, limits: Mapping[str, Any]) -> list[str]:
    flags = []
    if n_trajectories < int(limits.get("min_trajectories", 3)):
        flags.append(f"sparse:trajectories={n_trajectories}")
    if n_atoms < int(limits.get("min_atoms", 30)):
        flags.append(f"sparse:atoms={n_atoms}")
    return flags


def require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if not isinstance(mapping, Mapping) or mapping.get(key) in (None, ""):
        raise ConfigurationError(f"{where}: missing required key {key!r}")
    return mapping[key]


def compare_conditions(
    left: Mapping[str, Any] | None,
    right: Mapping[str, Any] | None,
    required: Iterable[str],
) -> tuple[list[str], list[str]]:
    """Return (mismatched, unknown) condition keys between two sides of a comparison."""
    left, right = dict(left or {}), dict(right or {})
    mismatched, unknown = [], []
    for key in required:
        if left.get(key) is None or right.get(key) is None:
            unknown.append(key)
        elif left[key] != right[key]:
            mismatched.append(f"{key}: {left[key]!r} vs {right[key]!r}")
    return mismatched, unknown
