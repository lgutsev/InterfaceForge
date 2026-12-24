"""Static polymorph energy ordering per protocol (HfO2 and similar).

Energies are differences to one common reference phase *within* each protocol
and geometry class, in meV/atom. Common-volume and individually relaxed
results are never mixed, and nothing here speaks about finite-temperature
phase selection.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping
from itertools import combinations
from pathlib import Path
from typing import Any

from ..errors import ConfigurationError
from .core import (
    FIDELITY,
    GEOMETRY,
    MEASURED,
    SENSITIVITY,
    UNTESTED,
    CheckResult,
    Row,
    judge,
    load_tolerances,
    require,
    unit_factor,
    untested,
)
from .frames import resolve_path

UNIT = "meV/atom"
GEOMETRIES = ("common_volume", "relaxed")
Table = dict[tuple[str, str, str], dict[float | None, dict[str, float]]]
VOLUMES: dict[int, dict[tuple[str, str, str], float]] = {}


def _read(path: Path, spec: Mapping[str, Any], result: CheckResult, where: str) -> Table:
    """(source, protocol, geometry) -> volume (None when relaxed) -> phase -> eV/atom."""
    factor = unit_factor("energy", spec.get("energy_unit"), where)
    unit_factor("length", spec.get("length_unit"), where)
    step = float(spec.get("volume_match_tolerance", 0.01))
    seen: dict[tuple[Any, ...], int] = {}
    rows = []
    with open(path, encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["source"], row["protocol"], row["geometry"], row["phase"])
            if row["geometry"] not in GEOMETRIES:
                raise ConfigurationError(
                    f"{where}: geometry {row['geometry']!r} must be one of {GEOMETRIES}")
            volume = round(float(row["volume_A3_per_fu"]) / step) * step
            ident = (*key, volume if row["geometry"] == "common_volume" else None)
            seen[ident] = seen.get(ident, 0) + 1
            rows.append((ident, row, volume))
    table: Table = {}
    relaxed_volumes: dict[tuple[str, str, str], float] = {}
    for ident, row, volume in rows:
        tag = ("phase_table", f"{ident[0]}/{ident[1]}/{ident[2]}/{ident[3]}", f"{volume:.3f}")
        if seen[ident] > 1:
            result.exclude("entry", tag, "duplicate_entry",
                           f"{seen[ident]} entries share this identity; none is used")
            continue
        if str(row.get("converged", "")).strip().lower() in {"0", "false", "no"}:
            result.exclude("entry", tag, "not_converged", "entry marked unconverged")
            continue
        try:
            energy = float(row["energy"]) * factor / int(row["n_atoms"])
        except (KeyError, ValueError) as exc:
            result.exclude("entry", tag, "unreadable_entry", str(exc))
            continue
        table.setdefault(ident[:3], {}).setdefault(ident[4], {})[ident[3]] = energy
        if ident[4] is None:
            relaxed_volumes[(ident[0], ident[1], ident[3])] = volume
    VOLUMES[id(table)] = relaxed_volumes
    return table


def _relative(entry: Mapping[str, float], reference: str) -> dict[str, float] | None:
    if reference not in entry:
        return None
    return {phase: (energy - entry[reference]) * 1000.0 for phase, energy in entry.items()}


def _ordering(
    a: Mapping[str, float], b: Mapping[str, float], near_tie: float | None
) -> tuple[int, int, list[str]]:
    """(discordant pairs, unresolved pairs, description) over phases present in both."""
    discordant, unresolved, notes = 0, 0, []
    for p, q in combinations(sorted(set(a) & set(b)), 2):
        da, db = a[p] - a[q], b[p] - b[q]
        if near_tie is not None and (abs(da) < near_tie or abs(db) < near_tie):
            unresolved += 1
            notes.append(f"{p}~{q} near-tie ({da:+.2f} / {db:+.2f})")
        elif (da > 0) != (db > 0):
            discordant += 1
            notes.append(f"{p}/{q} reversed ({da:+.2f} vs {db:+.2f})")
    return discordant, unresolved, notes


def _compare(
    result: CheckResult, table: Table, left: tuple[str, str], right: tuple[str, str], *,
    comparison: str, comparator: str, tolerance_key: str, spec: Mapping[str, Any],
    tolerances: Mapping[str, Any], phases: list[str], reference: str,
) -> None:
    """Rows for ``right - left`` relative energies and ordering, per geometry class."""
    near = tolerances.get("near_tie")
    for geometry in GEOMETRIES:
        a_all = table.get((*left, geometry), {})
        b_all = table.get((*right, geometry), {})
        volumes = sorted(set(a_all) & set(b_all), key=lambda v: -1.0 if v is None else v)
        if not volumes:
            side = "common volumes" if a_all and b_all else "entries"
            for phase in (p for p in phases if p != reference):
                result.rows.append(untested(
                    result.system, result.check, comparison, f"phase_energy:{phase}",
                    f"no {side} for {left[1]} ({left[0]}) and {right[1]} ({right[0]}) on "
                    f"{geometry} geometries", group=phase, subset=geometry,
                    comparator=comparator))
            continue
        for volume in volumes:
            label = "relaxed" if volume is None else f"V={volume:.2f}A3/fu"
            a, b = _relative(a_all[volume], reference), _relative(b_all[volume], reference)
            if a is None or b is None:
                result.exclude("entry", ("phase_table", f"{left}|{right}/{geometry}", label),
                               "no_reference_phase",
                               f"reference phase {reference!r} absent at this point")
                continue
            for phase in phases:
                if phase == reference:
                    continue
                name = f"phase_energy:{phase}"
                if phase not in a or phase not in b:
                    absent = left if phase not in a else right
                    result.rows.append(untested(
                        result.system, result.check, comparison, name,
                        f"phase missing for {absent[1]} ({absent[0]}) at {label}", group=phase,
                        subset=geometry, comparator=comparator, flags=["missing_phase"]))
                    continue
                row = Row(result.system, result.check, comparison, name,
                          "relative_energy_difference", b[phase] - a[phase], UNIT, group=phase,
                          subset=geometry, comparator=comparator, n_frames=1,
                          detail=f"{label}; {left[1]} {a[phase]:+.2f}, {right[1]} "
                                 f"{b[phase]:+.2f} vs {reference}")
                result.rows.append(judge(row, tolerances, tolerance_key))
            discordant, unresolved, notes = _ordering(a, b, near.value if near else None)
            row = Row(result.system, result.check, comparison, "phase_ordering",
                      "discordant_phase_pairs", float(discordant), "count", group=label,
                      subset=geometry, comparator=comparator, n_frames=1,
                      detail="; ".join(notes) or "same ordering")
            within, outside = ("pass", "fail") if comparison == FIDELITY else (
                "insensitive", "sensitive")
            if near is None:
                # Without a resolution for a static energy difference, a reversal
                # cannot be told from a near-tie: report the count, give no verdict.
                row.status = MEASURED
                row.flags.append("no_tolerance:near_tie")
            elif discordant:
                row.status = outside
            elif unresolved:
                row.status = MEASURED
                row.flags.append(f"unresolved_near_tie:{unresolved}")
            else:
                row.status = within
            if near is not None:
                row.tolerance, row.tolerance_rationale = near.value, near.rationale
            result.rows.append(row)


def run_phase_ordering(
    spec: Mapping[str, Any], roots: Mapping[str, str], base: Path, where: str
) -> CheckResult:
    result = CheckResult(str(require(spec, "system", where)), "phase_ordering")
    tolerances = load_tolerances(spec.get("tolerances"), where)
    for key in ("phase_energy_difference", "reference_phase_energy_shift", "near_tie"):
        if key in tolerances and tolerances[key].unit != UNIT:
            raise ConfigurationError(f"{where}: tolerance {key!r} must be in {UNIT}")
    path = resolve_path(require(spec, "table", where), roots, base)
    if not path.is_file():
        raise ConfigurationError(f"{where}: phase table {path} does not exist")
    result.inputs.append(path)
    reference = str(require(spec, "reference_phase", where))
    phases = [str(p) for p in require(spec, "phases", where)]
    table = _read(path, spec, result, where)
    model = require(spec, "model", where)
    level = str(require(model, "dft_level", where))
    model_id = str(require(model, "id", where))

    for (source, protocol, geometry), volumes in sorted(table.items()):
        for volume, entry in volumes.items():
            for phase in phases:
                if phase not in entry:
                    label = "relaxed" if volume is None else f"{volume:.2f}"
                    result.exclude("entry", ("phase_table", f"{source}/{protocol}/{geometry}",
                                             label), "missing_phase", phase)
            relative = _relative(entry, reference)
            for phase, value in (relative or {}).items():
                result.rows.append(Row(
                    result.system, result.check, GEOMETRY, f"phase_energy:{phase}",
                    "relative_energy", value, UNIT, group=phase, subset=geometry,
                    comparator=f"{source}:{protocol}", n_frames=1,
                    detail="relaxed" if volume is None else f"V={volume:.2f}A3/fu"))

    common = dict(spec=spec, tolerances=tolerances, phases=phases, reference=reference)
    _compare(result, table, ("dft", level), ("model", model_id), comparison=FIDELITY,
             comparator=f"{model_id} vs {level}", tolerance_key="phase_energy_difference",
             **common)
    second = spec.get("sensitivity") or {}
    others = [str(p) for p in second.get("protocols", []) if str(p) != level]
    if not others:
        for phase in phases:
            result.rows.append(untested(
                result.system, result.check, SENSITIVITY, f"phase_energy:{phase}",
                "no second functional or volume protocol configured", group=phase))
        result.rows.append(untested(result.system, result.check, SENSITIVITY, "phase_ordering",
                                    "no second functional or volume protocol configured"))
    for other in others:
        _compare(result, table, ("dft", level), ("dft", other), comparison=SENSITIVITY,
                 comparator=f"{second.get('kind', 'xc')}: {other} vs {level}",
                 tolerance_key="reference_phase_energy_shift", **common)

    result.notes.append(
        "Static verdict only: energies at fixed or relaxed geometries. Finite-temperature "
        "phase selection (phonon, anharmonic or configurational free energy) is outside it.")
    result.plot = {"kind": "phase_ordering", "table": table, "reference": reference,
                   "phases": phases, "unit": UNIT, "volumes": VOLUMES.pop(id(table), {}),
                   "protocols": [("dft", level), ("model", model_id),
                                 *[("dft", other) for other in others]]}
    result.counts["entries"] = sum(len(e) for v in table.values() for e in v.values())
    result.decide_all()
    for decision in result.decisions:
        rows = [r for r in result.rows if r.observable == decision.observable]
        if any("missing_phase" in r.flags for r in rows) and all(
                r.status == UNTESTED for r in rows if r.comparison == FIDELITY):
            decision.missing.append("phase absent from the table")
    return result
