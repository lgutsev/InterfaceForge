"""Energy per area, traction and failure opening of a constrained normal-opening path.

For each curve ``(path_id, backend, member_id, geometry_source)``::

    g(d) = [E(d) - E(0)] / (n * A)        T(d) = dg/dd

``d`` is the imposed opening per active plane (Angstrom), ``E(0)`` is the curve's
own accepted zero-opening point, ``n`` is the number of equivalent active planes
and ``A`` is the cross section of one plane, computed from the two in-plane
lattice vectors of the zero-opening cell. Positive ``T`` resists opening.

The module reads points; it never builds structures, runs a code, or chooses a
model. Input is a JSONL file with one row per *planned* point, usually named by
a manifest that pins the points file, the code revision and the tolerances. See
``docs/normal-opening.md`` for the row and manifest fields and the conventions.

It depends only on the standard library and numpy (matplotlib for the plots), so
it can run as ``python -m interfaceforge.normal_opening`` in a backend's own
environment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .errors import DependencyError, SafetyError
from .validation import EV_A2_TO_J_M2

EV_A3_TO_GPA = 160.2176634
KBAR_TO_EV_A3 = 0.1 / EV_A3_TO_GPA

MANIFEST_SCHEMA = "interfaceforge.normal_opening.manifest/1"
RESULT_SCHEMA = "interfaceforge.normal_opening.result/1"

CONVERGENCE_STATES = ("converged", "unconverged", "failed", "missing")
GEOMETRY_SOURCES = ("own_path", "reference_geometry")

DEFAULT_TOLERANCES: dict[str, float] = {
    # |d| below this is the zero-opening reference; also used to match openings.
    "zero_opening_a": 1e-6,
    # Relative agreement of cell-derived area with reference_area_a2 and along a path.
    "area_rel": 1e-4,
    # Largest change of any cell component (Angstrom) still treated as a fixed cell.
    "cell_abs_a": 1e-6,
    # Largest force on a free atom for an own_path point labelled converged.
    "fmax_free_ev_a": 0.02,
    # grip_displacement_a against n_active_planes * opening_per_plane_a (flag only).
    "achieved_opening_a": 1e-3,
    # Work of separation: the last `plateau_points` accepted points must agree in g
    # within `plateau_energy_j_m2` and span at least `plateau_min_span_a`.
    "plateau_points": 3,
    "plateau_energy_j_m2": 0.02,
    "plateau_min_span_a": 0.5,
    # Abrupt configuration change between adjacent accepted points: g falls by more than
    # this right after an interval in which it rose.
    "abrupt_energy_drop_j_m2": 0.02,
    "local_jump_ratio": 3.0,
    "local_jump_min_a": 0.1,
    # Failure: first opening after the peak where T <= fraction * T_peak.
    "failure_traction_fraction": 0.05,
    # Grip-force / energy-slope agreement: |dT| <= max(abs, rel * |T_energy|).
    "force_slope_abs_gpa": 0.1,
    "force_slope_rel": 0.05,
    # A disagreeing interval whose energy change and force traction are both below these is
    # labelled flat_energy_small_traction instead of unexplained.
    "force_flat_energy_j_m2": 0.02,
    "force_flat_traction_gpa": 0.5,
}

CONVENTIONS: dict[str, str] = {
    "energy_density": "g = [E(d) - E(0)] / (n_active_planes * A); eV/A^2 * 16.02176634 = J/m^2",
    "traction": "T = dg/dd; eV/A^3 * 160.2176634 = GPa; positive T resists opening",
    "area": "A = |u x v| for the two in-plane lattice vectors of the zero-opening cell",
    "differentiation": (
        "Node tractions use the actual openings: second-order three-point stencils on "
        "nonuniform spacing inside a smooth segment (numpy.gradient, edge_order=2), "
        "one-sided three-point stencils at segment ends, a two-point slope for a "
        "two-point segment, none for an isolated point. No stencil crosses a gap or an "
        "abrupt configuration change. Secant tractions between adjacent accepted points "
        "are reported separately at interval midpoints."
    ),
    "grip_force_sign": (
        "grips[].force_ev_a is the raw summed force on the grip atoms as the code "
        "prints it, F = -dE/dR (eV/A). A grip pulled away from a bonded plane feels a "
        "force pointing back toward the plane."
    ),
    "virtual_work": (
        "dE = V * sum_ab(S_ab * eps_ab) - sum_g F_g . du_g + sum_ab(eps_ab * M_ab), with "
        "eps = (C^-1 dC)^T for cell rows C, S = (1/V) dE/d(eps), du_g the Cartesian "
        "displacement of grip g and M_ab = sum over grip atoms of F_a * r_b "
        "(grips[].force_moment_ev). For a fixed cell only the middle term remains. It "
        "holds when every atom outside the grips is relaxed. Each interval uses the "
        "trapezoid of its two endpoints and is compared with the secant energy slope."
    ),
    "stress": (
        "stress_kbar = [XX, YY, ZZ, XY, YZ, ZX] as on the VASP OUTCAR 'in kB' line, "
        "read as S = -stress (a positive printed value is compressive)."
    ),
    "spread_vs_reference_error": (
        "committee spread is the sample standard deviation over members of one backend; "
        "delta_vs_reference is the committee mean minus the reference backend. They are "
        "separate fields and are never combined."
    ),
}

_KEY_FIELDS = ("path_id", "backend", "member_id", "geometry_source")
_ROW_FIELDS = frozenset(
    {
        "path_id", "backend", "member_id", "geometry_source", "point_id", "reference_point_id", "start_from",
        "opening_per_plane_a", "grip_displacement_a", "measured_local_opening_a", "n_active_planes",
        "planes_equivalent", "cell_a", "area_axis", "reference_area_a2", "energy_ev", "convergence",
        "fmax_free_ev_a", "ionic_steps", "stress_kbar", "grips", "composition", "boundary_id", "settings_id",
        "configuration_tag", "failure_site", "structure_ref",
    }
)


# --------------------------------------------------------------------------- IO


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _code_revision() -> dict[str, Any]:
    """Git commit of the checkout this module runs from, if it is one."""

    here = Path(__file__).resolve().parent
    info: dict[str, Any] = {"interfaceforge_version": __version__, "git_commit": None, "git_dirty": None}
    try:
        commit = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=20, check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(here), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=60, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return info
    info["git_commit"] = commit or None
    info["git_dirty"] = bool(status)
    return info


def _number(value: Any, name: str, where: str, *, required: bool = False) -> float | None:
    if value is None or value == "":
        if required:
            raise SafetyError(f"{where}: '{name}' is required")
        return None
    if isinstance(value, bool):
        raise SafetyError(f"{where}: '{name}' must be a number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SafetyError(f"{where}: '{name}' must be a number, got {value!r}") from exc
    return number if math.isfinite(number) else None


def _matrix(value: Any, name: str, where: str) -> np.ndarray | None:
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise SafetyError(f"{where}: '{name}' must be a 3x3 array of numbers") from exc
    if array.shape != (3, 3) or not np.all(np.isfinite(array)):
        raise SafetyError(f"{where}: '{name}' must be a finite 3x3 array")
    return array


def _vector(value: Any, name: str, where: str, size: int = 3) -> np.ndarray | None:
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise SafetyError(f"{where}: '{name}' must be {size} numbers") from exc
    if array.shape != (size,) or not np.all(np.isfinite(array)):
        raise SafetyError(f"{where}: '{name}' must be {size} finite numbers")
    return array


def _normalize_row(raw: Mapping[str, Any], where: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise SafetyError(f"{where}: each row must be a JSON object")
    for name in ("path_id", "backend", "point_id"):
        if raw.get(name) in (None, ""):
            raise SafetyError(f"{where}: '{name}' is required")
    convergence = str(raw.get("convergence", "")).strip().lower()
    if convergence not in CONVERGENCE_STATES:
        raise SafetyError(
            f"{where}: 'convergence' must be one of {', '.join(CONVERGENCE_STATES)}; got {raw.get('convergence')!r}"
        )
    geometry_source = str(raw.get("geometry_source") or "own_path").strip().lower()
    if geometry_source not in GEOMETRY_SOURCES:
        raise SafetyError(f"{where}: 'geometry_source' must be one of {', '.join(GEOMETRY_SOURCES)}")
    n_planes = raw.get("n_active_planes")
    if isinstance(n_planes, bool) or not isinstance(n_planes, int) or n_planes < 1:
        raise SafetyError(f"{where}: 'n_active_planes' must be a positive integer")
    equivalent = raw.get("planes_equivalent")
    if equivalent is not None and not isinstance(equivalent, bool):
        raise SafetyError(f"{where}: 'planes_equivalent' must be true, false or null")
    area_axis = raw.get("area_axis")
    if area_axis is not None and area_axis not in ("a", "b", "c"):
        raise SafetyError(f"{where}: 'area_axis' must be a, b or c")
    grips_raw = raw.get("grips")
    grips: list[dict[str, Any]] | None = None
    if grips_raw is not None:
        if not isinstance(grips_raw, list) or not grips_raw:
            raise SafetyError(f"{where}: 'grips' must be a non-empty list or null")
        grips = []
        for item in grips_raw:
            if not isinstance(item, Mapping) or item.get("id") in (None, ""):
                raise SafetyError(f"{where}: every grip needs an 'id'")
            grip_where = f"{where} grip {item['id']!r}"
            displacement = _vector(item.get("displacement_a"), "displacement_a", grip_where)
            force = _vector(item.get("force_ev_a"), "force_ev_a", grip_where)
            if displacement is None or force is None:
                raise SafetyError(f"{grip_where}: 'displacement_a' and 'force_ev_a' are required")
            grips.append(
                {
                    "id": str(item["id"]),
                    "displacement_a": displacement,
                    "force_ev_a": force,
                    "force_moment_ev": _matrix(item.get("force_moment_ev"), "force_moment_ev", grip_where),
                }
            )
        if len({grip["id"] for grip in grips}) != len(grips):
            raise SafetyError(f"{where}: grip ids must be unique")
    composition = raw.get("composition")
    if composition is not None and not isinstance(composition, (Mapping, str)):
        raise SafetyError(f"{where}: 'composition' must be an object, a string or null")
    ionic_steps = raw.get("ionic_steps")
    if ionic_steps is not None and (isinstance(ionic_steps, bool) or not isinstance(ionic_steps, int)):
        raise SafetyError(f"{where}: 'ionic_steps' must be an integer or null")
    return {
        "path_id": str(raw["path_id"]),
        "backend": str(raw["backend"]),
        "member_id": str(raw.get("member_id") or "single"),
        "geometry_source": geometry_source,
        "point_id": str(raw["point_id"]),
        "reference_point_id": None if raw.get("reference_point_id") in (None, "") else str(raw["reference_point_id"]),
        "start_from": None if raw.get("start_from") in (None, "") else str(raw["start_from"]),
        "opening_per_plane_a": _number(raw.get("opening_per_plane_a"), "opening_per_plane_a", where, required=True),
        "grip_displacement_a": _number(raw.get("grip_displacement_a"), "grip_displacement_a", where),
        "measured_local_opening_a": _number(raw.get("measured_local_opening_a"), "measured_local_opening_a", where),
        "n_active_planes": n_planes,
        "planes_equivalent": equivalent,
        "cell_a": _matrix(raw.get("cell_a"), "cell_a", where),
        "area_axis": area_axis,
        "reference_area_a2": _number(raw.get("reference_area_a2"), "reference_area_a2", where),
        "energy_ev": _number(raw.get("energy_ev"), "energy_ev", where),
        "convergence": convergence,
        "fmax_free_ev_a": _number(raw.get("fmax_free_ev_a"), "fmax_free_ev_a", where),
        "ionic_steps": ionic_steps,
        "stress_kbar": _vector(raw.get("stress_kbar"), "stress_kbar", where, size=6),
        "grips": grips,
        "composition": dict(composition) if isinstance(composition, Mapping) else composition,
        "boundary_id": raw.get("boundary_id"),
        "settings_id": raw.get("settings_id"),
        "configuration_tag": raw.get("configuration_tag"),
        "failure_site": raw.get("failure_site"),
        "structure_ref": raw.get("structure_ref"),
        # Fields this tool does not know are carried to the output untouched.
        "extra": {str(key): value for key, value in raw.items() if key not in _ROW_FIELDS},
    }


def load_points(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL points file into validated rows."""

    source = Path(path)
    rows: list[dict[str, Any]] = []
    with source.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            where = f"{source.name}:{number}"
            try:
                raw = json.loads(text)
            except json.JSONDecodeError as exc:
                raise SafetyError(f"{where}: not valid JSON ({exc.msg})") from exc
            rows.append(_normalize_row(raw, where))
    if not rows:
        raise SafetyError(f"{source}: no point rows")
    return rows


def _resolve_tolerances(overrides: Mapping[str, Any] | None) -> tuple[dict[str, float], list[str]]:
    tolerances = dict(DEFAULT_TOLERANCES)
    declared: list[str] = []
    for name, value in (overrides or {}).items():
        if name not in DEFAULT_TOLERANCES:
            raise SafetyError(
                f"Unknown tolerance {name!r}; known: {', '.join(sorted(DEFAULT_TOLERANCES))}"
            )
        number = _number(value, name, "manifest tolerances", required=True)
        if number is None or number < 0:
            raise SafetyError(f"Tolerance {name!r} must be a finite non-negative number")
        tolerances[name] = number
        declared.append(name)
    if int(tolerances["plateau_points"]) < 2:
        raise SafetyError("Tolerance 'plateau_points' must be at least 2")
    if not 0 < tolerances["failure_traction_fraction"] < 1:
        raise SafetyError("Tolerance 'failure_traction_fraction' must lie strictly between 0 and 1")
    return tolerances, sorted(declared)


def load_manifest(source: str | Path) -> dict[str, Any]:
    """Load a manifest, or wrap a bare ``.jsonl`` points file in a default one."""

    path = Path(source)
    if not path.is_file():
        raise SafetyError(f"Normal-opening source not found: {path}")
    if path.suffix.lower() == ".jsonl":
        return {
            "manifest_path": None,
            "manifest_sha256": None,
            "points_path": path,
            "points_sha256_pin": None,
            "interfaceforge_revision_pin": None,
            "reference_backend": "dft",
            "area_axis": "c",
            "require_fmax": True,
            "tolerances": None,
            "description": None,
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SafetyError(f"{path}: not valid JSON ({exc.msg})") from exc
    if not isinstance(data, Mapping) or data.get("schema") != MANIFEST_SCHEMA:
        raise SafetyError(f"{path}: 'schema' must be {MANIFEST_SCHEMA!r}")
    known = {
        "schema", "description", "points", "points_sha256", "interfaceforge_revision",
        "reference_backend", "area_axis", "require_fmax", "tolerances",
    }
    unknown = sorted(set(data) - known)
    if unknown:
        raise SafetyError(f"{path}: unknown manifest keys: {', '.join(unknown)}")
    if not data.get("points"):
        raise SafetyError(f"{path}: 'points' (path of the JSONL points file) is required")
    points_path = Path(str(data["points"]))
    if not points_path.is_absolute():
        points_path = path.parent / points_path
    if not points_path.is_file():
        raise SafetyError(f"{path}: points file not found: {points_path}")
    area_axis = data.get("area_axis", "c")
    if area_axis not in ("a", "b", "c"):
        raise SafetyError(f"{path}: 'area_axis' must be a, b or c")
    require_fmax = data.get("require_fmax", True)
    if not isinstance(require_fmax, bool):
        raise SafetyError(f"{path}: 'require_fmax' must be true or false")
    return {
        "manifest_path": path,
        "manifest_sha256": _sha256(path),
        "points_path": points_path,
        "points_sha256_pin": data.get("points_sha256"),
        "interfaceforge_revision_pin": data.get("interfaceforge_revision"),
        "reference_backend": str(data.get("reference_backend", "dft")),
        "area_axis": area_axis,
        "require_fmax": require_fmax,
        "tolerances": data.get("tolerances"),
        "description": data.get("description"),
    }


# ------------------------------------------------------------------- curve math


def _plane_area(cell: np.ndarray, axis: str) -> float:
    keep = [index for index in range(3) if index != "abc".index(axis)]
    return float(np.linalg.norm(np.cross(cell[keep[0]], cell[keep[1]])))


def _same(left: Any, right: Any) -> bool:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return dict(left) == dict(right)
    return left == right


def _gap_reason(
    row: Mapping[str, Any],
    tolerances: Mapping[str, float],
    require_fmax: bool,
    reference_points: Mapping[tuple[str, str], list[dict[str, Any]]] | None,
) -> str | None:
    """Why a row cannot enter a curve, or None if it is accepted."""

    if row["convergence"] != "converged":
        return row["convergence"]
    if row["energy_ev"] is None:
        return "energy_missing"
    if row["geometry_source"] == "own_path":
        fmax = row["fmax_free_ev_a"]
        if fmax is None:
            return "fmax_not_supplied" if require_fmax else None
        if fmax > tolerances["fmax_free_ev_a"]:
            return "fmax_exceeds_tolerance"
        return None
    if row["reference_point_id"] is None:
        return "reference_point_id_missing"
    if reference_points is None:
        return None
    matches = reference_points.get((row["path_id"], row["reference_point_id"]))
    if not matches:
        return "reference_point_not_found"
    accepted = [item for item in matches if item["accepted"]]
    if not accepted:
        return "reference_point_not_accepted"
    if all(
        abs(item["opening_per_plane_a"] - row["opening_per_plane_a"]) > tolerances["zero_opening_a"]
        for item in accepted
    ):
        return "reference_point_opening_mismatch"
    return None


def _stress_matrix(stress_kbar: np.ndarray) -> np.ndarray:
    """(1/V) dE/d(eps) in eV/A^3 from the VASP 'in kB' line (XX YY ZZ XY YZ ZX)."""

    xx, yy, zz, xy, yz, zx = (-stress_kbar * KBAR_TO_EV_A3).tolist()
    return np.array([[xx, xy, zx], [xy, yy, yz], [zx, yz, zz]], dtype=float)


def _virtual_work_term(
    row: Mapping[str, Any], delta_cell: np.ndarray | None, delta_u: Mapping[str, np.ndarray]
) -> float:
    """dE (eV) for the step ``delta_cell`` / ``delta_u`` evaluated with this row's forces."""

    energy = -sum(float(np.dot(grip["force_ev_a"], delta_u[grip["id"]])) for grip in row["grips"])
    if delta_cell is None:
        return energy
    cell = row["cell_a"]
    strain = (np.linalg.inv(cell) @ delta_cell).T
    volume = abs(float(np.linalg.det(cell)))
    moment = sum(grip["force_moment_ev"] for grip in row["grips"])
    energy += volume * float(np.sum(_stress_matrix(row["stress_kbar"]) * strain))
    energy += float(np.sum(strain * moment))
    return energy


def _force_check(
    lower: Mapping[str, Any],
    upper: Mapping[str, Any],
    *,
    abrupt: bool,
    denominator: float,
    secant_ev_a3: float,
    tolerances: Mapping[str, float],
) -> dict[str, Any]:
    if lower["grips"] is None and upper["grips"] is None:
        return {"status": "no_grip_forces"}
    if lower["geometry_source"] == "reference_geometry":
        return {"status": "not_applicable_reference_geometry"}
    if lower["grips"] is None or upper["grips"] is None:
        return {"status": "grip_forces_missing_at_one_end"}
    if abrupt:
        return {"status": "not_applicable_abrupt_interval"}
    ids = [grip["id"] for grip in lower["grips"]]
    upper_by_id = {grip["id"]: grip for grip in upper["grips"]}
    if set(ids) != set(upper_by_id):
        return {"status": "grip_ids_differ"}
    if lower["cell_a"] is None or upper["cell_a"] is None:
        return {"status": "not_applicable_cell_not_supplied"}
    delta_u = {
        grip["id"]: upper_by_id[grip["id"]]["displacement_a"] - grip["displacement_a"]
        for grip in lower["grips"]
    }
    delta_cell: np.ndarray | None = upper["cell_a"] - lower["cell_a"]
    relation = "variable_cell"
    if float(np.max(np.abs(delta_cell))) <= tolerances["cell_abs_a"]:
        delta_cell, relation = None, "fixed_cell"
    elif any(
        row["stress_kbar"] is None or any(grip["force_moment_ev"] is None for grip in row["grips"])
        for row in (lower, upper)
    ):
        return {"status": "not_applicable_variable_cell_needs_stress_and_force_moments"}
    work = 0.5 * (
        _virtual_work_term(lower, delta_cell, delta_u) + _virtual_work_term(upper, delta_cell, delta_u)
    )
    step = upper["opening_per_plane_a"] - lower["opening_per_plane_a"]
    force_ev_a3 = work / (denominator * step)
    difference = (force_ev_a3 - secant_ev_a3) * EV_A3_TO_GPA
    allowed = max(
        tolerances["force_slope_abs_gpa"],
        tolerances["force_slope_rel"] * abs(secant_ev_a3) * EV_A3_TO_GPA,
    )
    return {
        "status": "agree" if abs(difference) <= allowed else "disagree",
        "relation": relation,
        "force_traction_ev_a3": force_ev_a3,
        "force_traction_gpa": force_ev_a3 * EV_A3_TO_GPA,
        "difference_gpa": difference,
        "allowed_gpa": allowed,
    }


def _node_force_tractions(
    rows: Sequence[Mapping[str, Any]],
    segment: Sequence[int],
    denominator: float,
    tolerances: Mapping[str, float],
) -> list[float | None]:
    """Force-derived traction dE/dd / (n A) at each point of one smooth segment.

    The rates of the cell and of the grip displacements with opening are finite differences of
    the supplied kinematics over the segment, so they are exact for a path that is linear in d.
    """

    none: list[float | None] = [None] * len(segment)
    members = [rows[index] for index in segment]
    if len(members) < 2 or any(
        row["grips"] is None or row["cell_a"] is None or row["geometry_source"] != "own_path" for row in members
    ):
        return none
    ids = [grip["id"] for grip in members[0]["grips"]]
    if any({grip["id"] for grip in row["grips"]} != set(ids) for row in members):
        return none
    order = 2 if len(members) >= 3 else 1
    openings = np.array([row["opening_per_plane_a"] for row in members])
    cell_rate = np.gradient(np.array([row["cell_a"] for row in members]), openings, axis=0, edge_order=order)
    grip_rate = {
        name: np.gradient(
            np.array([next(g for g in row["grips"] if g["id"] == name)["displacement_a"] for row in members]),
            openings, axis=0, edge_order=order,
        )
        for name in ids
    }
    values: list[float | None] = []
    for position, row in enumerate(members):
        rate: np.ndarray | None = cell_rate[position]
        if float(np.max(np.abs(rate))) <= tolerances["cell_abs_a"]:
            rate = None
        elif row["stress_kbar"] is None or any(grip["force_moment_ev"] is None for grip in row["grips"]):
            values.append(None)
            continue
        slope = _virtual_work_term(row, rate, {name: grip_rate[name][position] for name in ids})
        values.append(slope / denominator)
    return values


def _point_record(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path_id": row["path_id"],
        "backend": row["backend"],
        "member_id": row["member_id"],
        "geometry_source": row["geometry_source"],
        "point_id": row["point_id"],
        "reference_point_id": row["reference_point_id"],
        "start_from": row["start_from"],
        "opening_per_plane_a": row["opening_per_plane_a"],
        "grip_displacement_a": row["grip_displacement_a"],
        "measured_local_opening_a": row["measured_local_opening_a"],
        "n_active_planes": row["n_active_planes"],
        "area_a2": None,
        "energy_ev": row["energy_ev"],
        "convergence": row["convergence"],
        "fmax_free_ev_a": row["fmax_free_ev_a"],
        "ionic_steps": row["ionic_steps"],
        "accepted": False,
        "gap_reason": None,
        "segment": None,
        "delta_energy_ev": None,
        "energy_ev_a2": None,
        "energy_j_m2": None,
        "traction_ev_a3": None,
        "traction_gpa": None,
        "traction_stencil": "none",
        "force_traction_ev_a3": None,
        "force_traction_gpa": None,
        "flags": [],
        "failure_site": row["failure_site"],
        "structure_ref": row["structure_ref"],
        "extra": dict(row.get("extra") or {}),
    }


def _curve_shell(rows: Sequence[Mapping[str, Any]], status: str, flags: list[str]) -> dict[str, Any]:
    first = rows[0]
    return {
        **{name: first[name] for name in _KEY_FIELDS},
        "status": status,
        "flags": flags,
        "n_active_planes": first["n_active_planes"],
        "area_a2": None,
        "area_source": None,
        "area_axis": None,
        "zero_point_id": None,
        "zero_energy_ev": None,
        "reference_checks": {},
        "points": [_point_record(row) for row in rows],
        "intervals": [],
        "abrupt_changes": [],
        "peak": None,
        "zero_traction": None,
        "failure": None,
        "work_of_separation": None,
        "force_check": None,
    }


def analyze_curve(
    rows: Sequence[Mapping[str, Any]],
    *,
    tolerances: Mapping[str, float] | None = None,
    default_area_axis: str = "c",
    require_fmax: bool = True,
    fraction_source: str = "default",
    reference_points: Mapping[tuple[str, str], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Analyze the rows of one curve (same path, backend, member and geometry source)."""

    tol = dict(DEFAULT_TOLERANCES if tolerances is None else tolerances)
    rows = sorted(rows, key=lambda row: row["opening_per_plane_a"])
    label = "/".join(str(rows[0][name]) for name in _KEY_FIELDS)
    for left, right in zip(rows, rows[1:], strict=False):
        if right["opening_per_plane_a"] - left["opening_per_plane_a"] <= tol["zero_opening_a"]:
            raise SafetyError(
                f"{label}: points {left['point_id']!r} and {right['point_id']!r} have the same opening"
            )
    if len({row["point_id"] for row in rows}) != len(rows):
        raise SafetyError(f"{label}: duplicate point_id")

    flags: list[str] = []
    gap_reasons = [_gap_reason(row, tol, require_fmax, reference_points) for row in rows]

    def shell(status: str) -> dict[str, Any]:
        curve = _curve_shell(rows, status, flags)
        for point, reason in zip(curve["points"], gap_reasons, strict=True):
            point["gap_reason"] = reason
        return curve

    if len({row["n_active_planes"] for row in rows}) != 1:
        return shell("n_active_planes_varies")
    n_planes = rows[0]["n_active_planes"]
    if n_planes > 1:
        declared = {row["planes_equivalent"] for row in rows}
        if False in declared:
            flags.append("inequivalent_planes_need_separate_treatment")
            return shell("inequivalent_planes")
        if None in declared:
            flags.append("plane_equivalence_not_declared")
            return shell("plane_equivalence_not_declared")

    zero_index = next(
        (index for index, row in enumerate(rows) if abs(row["opening_per_plane_a"]) <= tol["zero_opening_a"]),
        None,
    )
    if zero_index is None:
        return shell("no_zero_reference")
    zero = rows[zero_index]
    if gap_reasons[zero_index] is not None:
        flags.append(f"zero_reference_{gap_reasons[zero_index]}")
        return shell("zero_reference_not_accepted")

    axis = zero["area_axis"] or default_area_axis
    area: float | None = None
    area_source: str | None = None
    if zero["cell_a"] is not None:
        area, area_source = _plane_area(zero["cell_a"], axis), "cell_a"
        declared_area = zero["reference_area_a2"]
        if declared_area is not None and abs(declared_area - area) > tol["area_rel"] * area:
            flags.append("reference_area_disagrees_with_cell")
            return shell("area_inconsistent")
    elif zero["reference_area_a2"] is not None:
        area, area_source = zero["reference_area_a2"], "reference_area_a2"
    if area is None or area <= 0:
        return shell("no_area")

    reference_checks: dict[str, str] = {}
    for name in ("composition", "boundary_id", "settings_id"):
        if zero[name] is None:
            reference_checks[name] = "not_declared"
            continue
        reference_checks[name] = "ok"
        for index, row in enumerate(rows):
            if gap_reasons[index] is None and not _same(row[name], zero[name]):
                gap_reasons[index] = f"{name}_differs_from_zero_reference"
                reference_checks[name] = "mismatch"
    for name, state in reference_checks.items():
        if state != "ok":
            flags.append(f"{name}_{state}")

    curve = shell("ok")
    curve.update(
        area_a2=area,
        area_source=area_source,
        area_axis=axis if area_source == "cell_a" else None,
        zero_point_id=zero["point_id"],
        zero_energy_ev=zero["energy_ev"],
        reference_checks=reference_checks,
    )
    points = curve["points"]
    denominator = n_planes * area
    accepted = [reason is None for reason in gap_reasons]
    for index, (row, point) in enumerate(zip(rows, points, strict=True)):
        if row["cell_a"] is not None:
            point["area_a2"] = _plane_area(row["cell_a"], axis)
            if abs(point["area_a2"] - area) > tol["area_rel"] * area:
                point["flags"].append("in_plane_area_differs_from_zero_reference")
        if row["convergence"] == "converged" and gap_reasons[index] in (
            "fmax_not_supplied", "fmax_exceeds_tolerance",
        ):
            point["flags"].append("convergence_label_overridden")
        if (
            row["grip_displacement_a"] is not None
            and abs(row["grip_displacement_a"] - n_planes * row["opening_per_plane_a"]) > tol["achieved_opening_a"]
        ):
            point["flags"].append("grip_displacement_differs_from_imposed_opening")
        if not accepted[index]:
            continue
        point["accepted"] = True
        point["delta_energy_ev"] = row["energy_ev"] - zero["energy_ev"]
        point["energy_ev_a2"] = point["delta_energy_ev"] / denominator
        point["energy_j_m2"] = point["energy_ev_a2"] * EV_A2_TO_J_M2
    for name in sorted({flag for point in points for flag in point["flags"]}):
        flags.append(name)
    if not all(accepted):
        flags.append("gaps_present")

    # Adjacent accepted points: secant slope and abrupt-change tests.
    intervals: list[dict[str, Any]] = []
    abrupt_after: set[int] = set()
    for index in range(len(rows) - 1):
        if not (accepted[index] and accepted[index + 1]):
            continue
        lower, upper = rows[index], rows[index + 1]
        step = upper["opening_per_plane_a"] - lower["opening_per_plane_a"]
        rise = points[index + 1]["energy_ev_a2"] - points[index]["energy_ev_a2"]
        reasons: list[str] = []
        # A falling g is ordinary on the compressive side of a pre-loaded path. It marks an
        # abrupt change only when the path was still being loaded in tension just before.
        loaded_before = (
            index > 0
            and accepted[index - 1]
            and points[index]["energy_ev_a2"] > points[index - 1]["energy_ev_a2"]
        )
        if loaded_before and rise * EV_A2_TO_J_M2 < -tol["abrupt_energy_drop_j_m2"]:
            reasons.append("energy_drop")
        tags = (lower["configuration_tag"], upper["configuration_tag"])
        if None not in tags and tags[0] != tags[1]:
            reasons.append("configuration_tag_change")
        local = (lower["measured_local_opening_a"], upper["measured_local_opening_a"])
        if None not in local:
            jump = local[1] - local[0]
            if jump > tol["local_jump_min_a"] and jump > tol["local_jump_ratio"] * step:
                reasons.append("local_opening_jump")
        if reasons:
            abrupt_after.add(index)
        secant = rise / step
        intervals.append(
            {
                "from_point_id": lower["point_id"],
                "to_point_id": upper["point_id"],
                "opening_a": [lower["opening_per_plane_a"], upper["opening_per_plane_a"]],
                "measured_local_opening_a": list(local),
                "mid_opening_a": 0.5 * (lower["opening_per_plane_a"] + upper["opening_per_plane_a"]),
                "secant_traction_ev_a3": secant,
                "secant_traction_gpa": secant * EV_A3_TO_GPA,
                "kind": "abrupt" if reasons else "smooth",
                "abrupt_reasons": reasons,
                "force_check": _force_check(
                    lower, upper, abrupt=bool(reasons), denominator=denominator,
                    secant_ev_a3=secant, tolerances=tol,
                ),
            }
        )
    curve["intervals"] = intervals
    curve["abrupt_changes"] = [
        {
            "opening_a": item["opening_a"],
            "point_ids": [item["from_point_id"], item["to_point_id"]],
            "measured_local_opening_a": item["measured_local_opening_a"],
            "reasons": item["abrupt_reasons"],
        }
        for item in intervals
        if item["kind"] == "abrupt"
    ]
    if curve["abrupt_changes"]:
        flags.append("abrupt_configuration_change")

    # Smooth segments: runs of accepted points with no gap and no abrupt change between.
    segments: list[list[int]] = []
    for index in range(len(rows)):
        if not accepted[index]:
            continue
        joined = (
            segments
            and segments[-1][-1] == index - 1
            and (index - 1) not in abrupt_after
        )
        if joined:
            segments[-1].append(index)
        else:
            segments.append([index])
    for number, segment in enumerate(segments):
        openings = np.array([rows[index]["opening_per_plane_a"] for index in segment])
        energies = np.array([points[index]["energy_ev_a2"] for index in segment])
        if len(segment) >= 3:
            slopes = np.gradient(energies, openings, edge_order=2)
            stencils = ["forward3", *["central3"] * (len(segment) - 2), "backward3"]
        elif len(segment) == 2:
            slopes = np.gradient(energies, openings, edge_order=1)
            stencils = ["forward2", "backward2"]
        else:
            slopes, stencils = np.array([np.nan]), ["none"]
        for index, slope, stencil in zip(segment, slopes, stencils, strict=True):
            points[index]["segment"] = number
            points[index]["traction_stencil"] = stencil
            if math.isfinite(float(slope)):
                points[index]["traction_ev_a3"] = float(slope)
                points[index]["traction_gpa"] = float(slope) * EV_A3_TO_GPA
        for index, value in zip(segment, _node_force_tractions(rows, segment, denominator, tol), strict=True):
            if value is not None:
                points[index]["force_traction_ev_a3"] = value
                points[index]["force_traction_gpa"] = value * EV_A3_TO_GPA

    curve["peak"] = _peak(rows, points, accepted, segments, abrupt_after, intervals)
    curve["zero_traction"] = _zero_traction(rows, points, segments, curve["peak"], zero_index, intervals)
    curve["failure"] = _failure(rows, points, accepted, curve, tol, fraction_source)
    curve["work_of_separation"] = _work_of_separation(rows, points, accepted, tol, curve["zero_traction"])
    _label_force_disagreements(rows, points, intervals, curve["failure"], curve["peak"], tol)
    curve["force_check"] = _force_summary(intervals)
    if curve["force_check"]["disagree_unexplained"]:
        flags.append("grip_force_disagrees_with_energy_slope")
    if curve["force_check"]["disagree_spans_failure_or_curvature"]:
        flags.append("grip_force_disagreement_spans_failure_or_curvature")
    if curve["force_check"]["disagree_flat_energy_small_traction"]:
        flags.append("grip_force_small_on_flat_energy")
    if not curve["peak"]["resolved"]:
        flags.append("peak_unresolved")
    if not curve["work_of_separation"]["reported"]:
        flags.append("work_of_separation_not_converged")
    return curve


def _peak(
    rows: Sequence[Mapping[str, Any]],
    points: Sequence[dict[str, Any]],
    accepted: Sequence[bool],
    segments: Sequence[list[int]],
    abrupt_after: set[int],
    intervals: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "resolved": False,
        "reason": None,
        "peak_traction_ev_a3": None,
        "peak_traction_gpa": None,
        "peak_opening_a": None,
        "peak_point_id": None,
        "bracket_opening_a": None,
        "bracket_point_ids": None,
        "largest_sampled_traction_ev_a3": None,
        "largest_sampled_traction_gpa": None,
        "largest_sampled_opening_a": None,
        "largest_sampled_point_id": None,
        "largest_secant_traction_gpa": None,
        "largest_secant_interval_a": None,
        # Largest force-derived node traction and the accepted openings on either side of it.
        "largest_force_traction_gpa": None,
        "largest_force_traction_opening_a": None,
        "largest_force_traction_point_id": None,
        "largest_force_traction_neighbours_a": None,
        "gaps_present": not all(accepted),
    }
    if intervals:
        steepest = max(intervals, key=lambda item: item["secant_traction_ev_a3"])
        result["largest_secant_traction_gpa"] = steepest["secant_traction_gpa"]
        result["largest_secant_interval_a"] = steepest["opening_a"]
    forced = [index for index, point in enumerate(points) if point["force_traction_gpa"] is not None]
    if forced:
        best = max(forced, key=lambda index: points[index]["force_traction_gpa"])
        before = [index for index in range(best) if accepted[index]]
        after = [index for index in range(best + 1, len(rows)) if accepted[index]]
        result.update(
            largest_force_traction_gpa=points[best]["force_traction_gpa"],
            largest_force_traction_opening_a=rows[best]["opening_per_plane_a"],
            largest_force_traction_point_id=rows[best]["point_id"],
            largest_force_traction_neighbours_a=[
                rows[before[-1]]["opening_per_plane_a"] if before else None,
                rows[after[0]]["opening_per_plane_a"] if after else None,
            ],
        )
    candidates = [index for index, point in enumerate(points) if point["traction_ev_a3"] is not None]
    if not candidates:
        result["reason"] = "no_traction"
        return result
    top = max(candidates, key=lambda index: points[index]["traction_ev_a3"])
    value = points[top]["traction_ev_a3"]
    result.update(
        largest_sampled_traction_ev_a3=value,
        largest_sampled_traction_gpa=value * EV_A3_TO_GPA,
        largest_sampled_opening_a=rows[top]["opening_per_plane_a"],
        largest_sampled_point_id=rows[top]["point_id"],
    )
    if value <= 0:
        result["reason"] = "no_tensile_traction"
        return result
    segment = next(item for item in segments if top in item)
    position = segment.index(top)
    if 0 < position < len(segment) - 1:
        before, after = segment[position - 1], segment[position + 1]
        result.update(
            resolved=True,
            peak_traction_ev_a3=value,
            peak_traction_gpa=value * EV_A3_TO_GPA,
            peak_opening_a=rows[top]["opening_per_plane_a"],
            peak_point_id=rows[top]["point_id"],
            bracket_opening_a=[rows[before]["opening_per_plane_a"], rows[after]["opening_per_plane_a"]],
            bracket_point_ids=[rows[before]["point_id"], rows[after]["point_id"]],
        )
        return result
    # The maximum sits at an end of its smooth segment: say what lies beyond that end.
    at_upper_end = position == len(segment) - 1
    neighbour = top + 1 if at_upper_end else top - 1
    if neighbour < 0:
        result["reason"] = "maximum_at_path_start"
    elif neighbour >= len(rows):
        result["reason"] = "maximum_at_path_end"
    elif not accepted[neighbour]:
        result["reason"] = "maximum_adjacent_to_gap"
    elif (top if at_upper_end else neighbour) in abrupt_after:
        result["reason"] = "maximum_adjacent_to_abrupt_change"
    else:  # pragma: no cover - segments end only at the three cases above
        result["reason"] = "maximum_at_segment_end"
    return result


def _zero_traction(
    rows: Sequence[Mapping[str, Any]],
    points: Sequence[dict[str, Any]],
    segments: Sequence[list[int]],
    peak: Mapping[str, Any],
    zero_index: int,
    intervals: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Zero-traction opening d_star: where the node traction rises through zero."""

    result: dict[str, Any] = {
        "resolved": False,
        "reason": None,
        "method": (
            "d_star is the zero of the linear interpolant of the node tractions between two adjacent "
            "points of one smooth segment (T <= 0 below, T > 0 above), accepted only if no point at a "
            "smaller opening has T > 0; g(d_star) is the cubic Hermite interpolant of g through those "
            "two points using their node tractions"
        ),
        "traction_at_zero_opening_gpa": points[zero_index]["traction_gpa"],
        "d_star_a": None,
        "bracket_opening_a": None,
        "bracket_point_ids": None,
        "energy_at_d_star_ev_a2": None,
        "energy_at_d_star_j_m2": None,
        # Diagnostic only: the same crossing in the force-derived traction, which exists at
        # interval midpoints. Linear interpolation between two consecutive checked intervals.
        "d_star_from_t_gen_a": None,
        "d_star_from_t_gen_bracket_a": None,
    }
    limit = peak["largest_sampled_opening_a"]
    if limit is None:
        result["reason"] = "no_traction"
        return result
    # Both estimates take the first rising crossing and require every traction below it to be
    # non-tensile. A sign change of plateau noise far beyond the loading branch is not d_star.
    for first, second in zip(intervals, intervals[1:], strict=False):
        low = first["force_check"].get("force_traction_ev_a3")
        high = second["force_check"].get("force_traction_ev_a3")
        if low is None or low > 0.0:
            break
        if high is None or first["to_point_id"] != second["from_point_id"]:
            break
        if high > 0.0:
            lower_mid, upper_mid = first["mid_opening_a"], second["mid_opening_a"]
            result["d_star_from_t_gen_a"] = lower_mid - low / (high - low) * (upper_mid - lower_mid)
            result["d_star_from_t_gen_bracket_a"] = [lower_mid, upper_mid]
            break
    crossing: tuple[int, int] | None = None
    first = segments[0] if segments else []
    for lower, upper in zip(first, first[1:], strict=False):
        low, high = points[lower]["traction_ev_a3"], points[upper]["traction_ev_a3"]
        if low is None or high is None or low > 0.0:
            break
        if high > 0.0:
            crossing = (lower, upper)
            break
    if crossing is None:
        result["reason"] = "no_accepted_point_on_both_sides_of_zero_traction"
        return result
    lower, upper = crossing
    d0, d1 = rows[lower]["opening_per_plane_a"], rows[upper]["opening_per_plane_a"]
    t0, t1 = points[lower]["traction_ev_a3"], points[upper]["traction_ev_a3"]
    g0, g1 = points[lower]["energy_ev_a2"], points[upper]["energy_ev_a2"]
    step = d1 - d0
    x = -t0 / (t1 - t0)
    energy = (
        (2 * x**3 - 3 * x**2 + 1) * g0
        + (x**3 - 2 * x**2 + x) * step * t0
        + (-2 * x**3 + 3 * x**2) * g1
        + (x**3 - x**2) * step * t1
    )
    result.update(
        resolved=True,
        d_star_a=d0 + x * step,
        bracket_opening_a=[d0, d1],
        bracket_point_ids=[rows[lower]["point_id"], rows[upper]["point_id"]],
        energy_at_d_star_ev_a2=energy,
        energy_at_d_star_j_m2=energy * EV_A2_TO_J_M2,
    )
    return result


def _failure(
    rows: Sequence[Mapping[str, Any]],
    points: Sequence[dict[str, Any]],
    accepted: Sequence[bool],
    curve: Mapping[str, Any],
    tol: Mapping[str, float],
    fraction_source: str,
) -> dict[str, Any]:
    peak = curve["peak"]
    sites = sorted({str(row["failure_site"]) for row in rows if row["failure_site"] is not None})
    result: dict[str, Any] = {
        "resolved": False,
        "reason": None,
        "criterion": None,
        "opening_a": None,
        "point_ids": None,
        "measured_local_opening_a": None,
        "traction_fraction": tol["failure_traction_fraction"],
        "traction_fraction_source": fraction_source,
        "failure_site": sites[0] if len(sites) == 1 else (sites or None),
    }
    top_opening = peak["largest_sampled_opening_a"]
    if top_opening is None or peak["reason"] == "no_tensile_traction":
        result["reason"] = "no_tensile_traction"
        return result
    openings = [row["opening_per_plane_a"] for row, ok in zip(rows, accepted, strict=True) if ok]
    if not (any(value < top_opening for value in openings) and any(value > top_opening for value in openings)):
        result["reason"] = "no_accepted_point_on_both_sides_of_peak"
        return result
    for change in curve["abrupt_changes"]:
        if change["opening_a"][0] >= top_opening - tol["zero_opening_a"]:
            result.update(
                resolved=True,
                criterion="abrupt_change",
                opening_a=change["opening_a"],
                point_ids=change["point_ids"],
                measured_local_opening_a=change["measured_local_opening_a"],
            )
            return result
    if not peak["resolved"]:
        result["reason"] = "peak_unresolved"
        return result
    threshold = tol["failure_traction_fraction"] * peak["peak_traction_ev_a3"]
    previous: int | None = None
    for index, point in enumerate(points):
        if point["traction_ev_a3"] is None:
            continue
        if rows[index]["opening_per_plane_a"] > peak["peak_opening_a"] and point["traction_ev_a3"] <= threshold:
            assert previous is not None
            result.update(
                resolved=True,
                criterion="traction_below_fraction_of_peak",
                opening_a=[rows[previous]["opening_per_plane_a"], rows[index]["opening_per_plane_a"]],
                point_ids=[rows[previous]["point_id"], rows[index]["point_id"]],
                measured_local_opening_a=[
                    rows[previous]["measured_local_opening_a"], rows[index]["measured_local_opening_a"],
                ],
            )
            return result
        previous = index
    result["reason"] = "traction_stayed_above_threshold"
    return result


def _work_of_separation(
    rows: Sequence[Mapping[str, Any]],
    points: Sequence[dict[str, Any]],
    accepted: Sequence[bool],
    tol: Mapping[str, float],
    zero_traction: Mapping[str, Any],
) -> dict[str, Any]:
    indexes = [index for index, ok in enumerate(accepted) if ok]
    star = zero_traction["energy_at_d_star_ev_a2"]
    last = indexes[-1]
    count = int(tol["plateau_points"])
    result: dict[str, Any] = {
        "reported": False,
        "reason": None,
        "relative_to": "d_star_and_d0" if star is not None else "d0_only",
        "work_of_separation_ev_a2": None,
        "work_of_separation_j_m2": None,
        "work_of_separation_from_d_star_ev_a2": None,
        "work_of_separation_from_d_star_j_m2": None,
        "energy_at_largest_gap_ev_a2": points[last]["energy_ev_a2"],
        "energy_at_largest_gap_j_m2": points[last]["energy_j_m2"],
        "energy_at_largest_gap_from_d_star_j_m2": (
            None if star is None else (points[last]["energy_ev_a2"] - star) * EV_A2_TO_J_M2
        ),
        "largest_completed_opening_a": rows[last]["opening_per_plane_a"],
        "largest_completed_point_id": rows[last]["point_id"],
        "plateau_points_used": None,
        "plateau_range_j_m2": None,
        "plateau_span_a": None,
        "tolerance_j_m2": tol["plateau_energy_j_m2"],
    }
    if len(indexes) < count:
        result["reason"] = "too_few_accepted_points"
        return result
    tail = indexes[-count:]
    if rows[tail[0]]["opening_per_plane_a"] <= tol["zero_opening_a"]:
        result["reason"] = "too_few_accepted_points"
        return result
    values = [points[index]["energy_j_m2"] for index in tail]
    spread = max(abs(value - values[-1]) for value in values)
    span = rows[tail[-1]]["opening_per_plane_a"] - rows[tail[0]]["opening_per_plane_a"]
    result.update(
        plateau_points_used=[rows[index]["point_id"] for index in tail],
        plateau_range_j_m2=spread,
        plateau_span_a=span,
    )
    if spread > tol["plateau_energy_j_m2"]:
        result["reason"] = "large_gap_energy_not_converged"
    elif span < tol["plateau_min_span_a"]:
        result["reason"] = "plateau_span_too_short"
    else:
        result.update(
            reported=True,
            work_of_separation_ev_a2=points[last]["energy_ev_a2"],
            work_of_separation_j_m2=points[last]["energy_j_m2"],
        )
        if star is not None:
            result.update(
                work_of_separation_from_d_star_ev_a2=points[last]["energy_ev_a2"] - star,
                work_of_separation_from_d_star_j_m2=(points[last]["energy_ev_a2"] - star) * EV_A2_TO_J_M2,
            )
    return result


def _label_force_disagreements(
    rows: Sequence[Mapping[str, Any]],
    points: Sequence[Mapping[str, Any]],
    intervals: Sequence[dict[str, Any]],
    failure: Mapping[str, Any],
    peak: Mapping[str, Any],
    tolerances: Mapping[str, float],
) -> None:
    """Say whether a disagreeing interval can be explained by the traction varying across it.

    The trapezoid of the two end-point forces is exact only for a traction that is linear over the
    interval. A secant that lies between the two end-point force tractions is what any monotone
    traction between them could give, so such an interval is labelled
    ``spans_failure_or_curvature``. So are the failure interval and the two intervals next to the
    largest force-derived node traction, where the traction turns over between the points. Any
    other disagreement is ``unexplained``, unless both the energy change over the interval and
    the force traction are small (``flat_energy_small_traction``): a small steady force with no
    energy slope, as residual forces on relaxed atoms would give. That label names what is
    observed, not its cause.
    """

    index_of = {row["point_id"]: index for index, row in enumerate(rows)}
    failing = failure.get("opening_a") if failure.get("resolved") else None
    slack = tolerances["force_slope_abs_gpa"]
    for item in intervals:
        check = item["force_check"]
        if check.get("status") != "disagree":
            continue
        ends = [
            points[index_of[item[key]]]["force_traction_gpa"] for key in ("from_point_id", "to_point_id")
        ]
        low, high = item["opening_a"]
        spans = failing is not None and low < failing[1] and high > failing[0]
        top = peak.get("largest_force_traction_point_id")
        spans = spans or (top is not None and top in (item["from_point_id"], item["to_point_id"]))
        if not spans and None not in ends:
            spans = min(ends) - slack <= item["secant_traction_gpa"] <= max(ends) + slack
        flat = (
            abs(item["secant_traction_ev_a3"]) * (high - low) * EV_A2_TO_J_M2 < tolerances["force_flat_energy_j_m2"]
            and abs(check["force_traction_gpa"]) < tolerances["force_flat_traction_gpa"]
        )
        check["disagreement"] = (
            "spans_failure_or_curvature" if spans else "flat_energy_small_traction" if flat else "unexplained"
        )
        check["end_point_force_tractions_gpa"] = ends


def _force_summary(intervals: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    labels: dict[str, int] = {}
    differences: list[float] = []
    for item in intervals:
        check = item["force_check"]
        counts[check["status"]] = counts.get(check["status"], 0) + 1
        if "disagreement" in check:
            labels[check["disagreement"]] = labels.get(check["disagreement"], 0) + 1
        if "difference_gpa" in check:
            differences.append(check["difference_gpa"])
    return {
        "status_counts": dict(sorted(counts.items())),
        "intervals_checked": len(differences),
        "agree": counts.get("agree", 0),
        "disagree": counts.get("disagree", 0),
        "disagree_spans_failure_or_curvature": labels.get("spans_failure_or_curvature", 0),
        "disagree_flat_energy_small_traction": labels.get("flat_energy_small_traction", 0),
        "disagree_unexplained": labels.get("unexplained", 0),
        "max_abs_difference_gpa": max((abs(value) for value in differences), default=None),
        "rms_difference_gpa": float(np.sqrt(np.mean(np.square(differences)))) if differences else None,
    }


# -------------------------------------------------------------- committee level


def _statistic(values: Mapping[str, float | None]) -> dict[str, Any]:
    present = [value for value in values.values() if value is not None]
    return {
        "members": dict(values),
        "n_members": len(values),
        "n_available": len(present),
        "mean": float(np.mean(present)) if present else None,
        "spread": float(np.std(present, ddof=1)) if len(present) > 1 else None,
    }


def _scalars(curve: Mapping[str, Any]) -> dict[str, float | None]:
    if curve["status"] != "ok":
        return dict.fromkeys(_SCALARS)
    peak, failure, work = curve["peak"], curve["failure"], curve["work_of_separation"]
    interval = failure["opening_a"] or [None, None]
    return {
        "peak_traction_gpa": peak["peak_traction_gpa"],
        "peak_opening_a": peak["peak_opening_a"],
        "d_star_a": curve["zero_traction"]["d_star_a"],
        "failure_opening_lower_a": interval[0],
        "failure_opening_upper_a": interval[1],
        "work_of_separation_j_m2": work["work_of_separation_j_m2"],
        "work_of_separation_from_d_star_j_m2": work["work_of_separation_from_d_star_j_m2"],
        "energy_at_largest_gap_j_m2": work["energy_at_largest_gap_j_m2"],
        "largest_completed_opening_a": work["largest_completed_opening_a"],
    }


_SCALARS = (
    "peak_traction_gpa",
    "peak_opening_a",
    "d_star_a",
    "failure_opening_lower_a",
    "failure_opening_upper_a",
    "work_of_separation_j_m2",
    "work_of_separation_from_d_star_j_m2",
    "energy_at_largest_gap_j_m2",
    "largest_completed_opening_a",
)


def _pointwise(curves: Sequence[Mapping[str, Any]], tol: Mapping[str, float]) -> list[dict[str, Any]]:
    """Committee mean and spread at each opening sampled by the group's members."""

    openings: list[float] = []
    for curve in curves:
        for point in curve["points"]:
            value = point["opening_per_plane_a"]
            if not any(abs(value - known) <= tol["zero_opening_a"] for known in openings):
                openings.append(value)
    table: list[dict[str, Any]] = []
    for opening in sorted(openings):
        energy: dict[str, float | None] = {}
        traction: dict[str, float | None] = {}
        for curve in curves:
            match = next(
                (
                    point for point in curve["points"]
                    if abs(point["opening_per_plane_a"] - opening) <= tol["zero_opening_a"]
                ),
                None,
            )
            energy[curve["member_id"]] = match["energy_j_m2"] if match else None
            traction[curve["member_id"]] = match["traction_gpa"] if match else None
        energy_stat, traction_stat = _statistic(energy), _statistic(traction)
        table.append(
            {
                "opening_per_plane_a": opening,
                "n_members": len(curves),
                "energy_n_available": energy_stat["n_available"],
                "energy_mean_j_m2": energy_stat["mean"],
                "energy_spread_j_m2": energy_stat["spread"],
                "traction_n_available": traction_stat["n_available"],
                "traction_mean_gpa": traction_stat["mean"],
                "traction_spread_gpa": traction_stat["spread"],
            }
        )
    return table


def _delta_vs_reference(
    group: Mapping[str, Any], reference: Mapping[str, Any], tol: Mapping[str, float]
) -> dict[str, Any]:
    scalars: dict[str, Any] = {}
    for name in _SCALARS:
        ours, theirs = group["scalars"][name], reference["scalars"][name]
        if ours["mean"] is None or theirs["mean"] is None:
            scalars[name] = None
            continue
        scalars[name] = {
            "committee_mean_minus_reference": ours["mean"] - theirs["mean"],
            "members_minus_reference": {
                member: (None if value is None else value - theirs["mean"])
                for member, value in ours["members"].items()
            },
        }
    rows: list[dict[str, Any]] = []
    for ours in group["pointwise"]:
        theirs = next(
            (
                item for item in reference["pointwise"]
                if abs(item["opening_per_plane_a"] - ours["opening_per_plane_a"]) <= tol["zero_opening_a"]
            ),
            None,
        )
        if theirs is None:
            continue

        def difference(name: str, ours: Mapping[str, Any] = ours, theirs: Mapping[str, Any] = theirs) -> float | None:
            if ours[name] is None or theirs[name] is None:
                return None
            return ours[name] - theirs[name]

        rows.append(
            {
                "opening_per_plane_a": ours["opening_per_plane_a"],
                "delta_energy_j_m2": difference("energy_mean_j_m2"),
                "delta_traction_gpa": difference("traction_mean_gpa"),
            }
        )

    def summary(name: str) -> dict[str, Any]:
        values = [row[name] for row in rows if row[name] is not None]
        return {
            "n_points": len(values),
            "rmse": float(np.sqrt(np.mean(np.square(values)))) if values else None,
            "max_abs": max((abs(value) for value in values), default=None),
        }

    return {
        "reference_backend": reference["backend"],
        "reference_members": reference["members"],
        "comparison": (
            "identical_geometry" if group["geometry_source"] == "reference_geometry" else "own_relaxed_path"
        ),
        "scalars": scalars,
        "pointwise": rows,
        "energy_j_m2": summary("delta_energy_j_m2"),
        "traction_gpa": summary("delta_traction_gpa"),
    }


def _backend_groups(
    curves: Sequence[Mapping[str, Any]], reference_backend: str, tol: Mapping[str, float]
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for curve in curves:
        grouped.setdefault((curve["path_id"], curve["backend"], curve["geometry_source"]), []).append(curve)
    groups: list[dict[str, Any]] = []
    for (path_id, backend, geometry_source), members in sorted(grouped.items()):
        usable = [curve for curve in members if curve["status"] == "ok"]
        per_member = {curve["member_id"]: _scalars(curve) for curve in members}
        groups.append(
            {
                "path_id": path_id,
                "backend": backend,
                "geometry_source": geometry_source,
                "members": [curve["member_id"] for curve in members],
                "members_not_ok": {
                    curve["member_id"]: curve["status"] for curve in members if curve["status"] != "ok"
                },
                "scalars": {
                    name: _statistic({member: values[name] for member, values in per_member.items()})
                    for name in _SCALARS
                },
                "pointwise": _pointwise(usable, tol),
                "delta_vs_reference": None,
            }
        )
    by_key = {(group["path_id"], group["backend"], group["geometry_source"]): group for group in groups}
    for group in groups:
        if group["backend"] == reference_backend:
            continue
        reference = by_key.get((group["path_id"], reference_backend, "own_path"))
        if reference is not None:
            group["delta_vs_reference"] = _delta_vs_reference(group, reference, tol)
    return groups


# ------------------------------------------------------------------ entry point


def analyze_points(
    rows: Sequence[Mapping[str, Any]],
    *,
    reference_backend: str = "dft",
    area_axis: str = "c",
    require_fmax: bool = True,
    tolerances: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze validated rows (see :func:`load_points`) into curves and backend groups."""

    tol, declared = _resolve_tolerances(tolerances)
    fraction_source = "manifest" if "failure_traction_fraction" in declared else "default"
    grouped: dict[tuple[str, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(tuple(row[name] for name in _KEY_FIELDS), []).append(row)

    def run(key: tuple[str, ...], reference_points: Any) -> dict[str, Any]:
        return analyze_curve(
            grouped[key], tolerances=tol, default_area_axis=area_axis, require_fmax=require_fmax,
            fraction_source=fraction_source, reference_points=reference_points,
        )

    # Reference own-path curves first: reference_geometry rows are checked against them.
    is_reference = [key for key in sorted(grouped) if key[1] == reference_backend and key[3] == "own_path"]
    curves: dict[tuple[str, ...], dict[str, Any]] = {key: run(key, None) for key in is_reference}
    reference_points: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for key in is_reference:
        for point in curves[key]["points"]:
            reference_points.setdefault((key[0], point["point_id"]), []).append(point)
    reference_paths = {key[0] for key in is_reference}
    for key in sorted(grouped):
        if key in curves:
            continue
        has_reference = key[0] in reference_paths
        curves[key] = run(key, reference_points if has_reference else None)
        if key[3] == "reference_geometry" and not has_reference:
            curves[key]["flags"].append("reference_backend_absent_for_path")

    ordered = [curves[key] for key in sorted(curves)]
    return {
        "schema": RESULT_SCHEMA,
        "reference_backend": reference_backend,
        "tolerances": tol,
        "tolerances_declared": declared,
        "conventions": CONVENTIONS,
        "units": {
            "opening": "A", "energy": "eV", "area": "A^2",
            "ev_a2_to_j_m2": EV_A2_TO_J_M2, "ev_a3_to_gpa": EV_A3_TO_GPA,
        },
        "curves": ordered,
        "backends": _backend_groups(ordered, reference_backend, tol),
    }


def analyze_normal_opening(source: str | Path, *, strict_revision: bool = False) -> dict[str, Any]:
    """Analyze a manifest (or a bare ``.jsonl`` points file) and return the result payload."""

    manifest = load_manifest(source)
    points_path: Path = manifest["points_path"]
    points_sha256 = _sha256(points_path)
    pin = manifest["points_sha256_pin"]
    if pin and str(pin).lower() != points_sha256:
        raise SafetyError(
            f"{points_path.name}: sha256 {points_sha256} does not match the manifest pin {pin}"
        )
    revision = _code_revision()
    revision_pin = manifest["interfaceforge_revision_pin"]
    revision_matches: bool | None = None
    if revision_pin and revision["git_commit"]:
        revision_matches = str(revision["git_commit"]).startswith(str(revision_pin)) and not revision["git_dirty"]
    if strict_revision and revision_matches is not True:
        raise SafetyError(
            f"Running revision {revision['git_commit']} (dirty={revision['git_dirty']}) "
            f"does not match the manifest pin {revision_pin!r}"
        )
    payload = analyze_points(
        load_points(points_path),
        reference_backend=manifest["reference_backend"],
        area_axis=manifest["area_axis"],
        require_fmax=manifest["require_fmax"],
        tolerances=manifest["tolerances"],
    )
    flags: list[str] = []
    if manifest["manifest_path"] is None:
        flags.append("no_manifest_defaults_used")
    if not pin:
        flags.append("points_sha256_not_pinned")
    if not revision_pin:
        flags.append("code_revision_not_pinned")
    elif revision_matches is not True:
        flags.append("code_revision_differs_from_pin")
    provenance = {
        "source": str(source),
        "manifest": None if manifest["manifest_path"] is None else Path(manifest["manifest_path"]).name,
        "manifest_sha256": manifest["manifest_sha256"],
        "description": manifest["description"],
        "points": points_path.name,
        "points_sha256": points_sha256,
        "points_sha256_pin": pin,
        "interfaceforge_revision_pin": revision_pin,
        "revision_matches_pin": revision_matches,
        "require_fmax": manifest["require_fmax"],
        **revision,
    }
    return {**payload, "flags": flags, "provenance": provenance}


# ---------------------------------------------------------------------- reports


_POINT_FIELDS = (
    "path_id", "backend", "member_id", "geometry_source", "point_id", "reference_point_id",
    "start_from", "opening_per_plane_a", "grip_displacement_a", "measured_local_opening_a",
    "n_active_planes", "area_a2", "energy_ev", "convergence", "fmax_free_ev_a", "ionic_steps",
    "accepted", "gap_reason", "segment", "delta_energy_ev", "energy_ev_a2", "energy_j_m2",
    "traction_ev_a3", "traction_gpa", "traction_stencil", "force_traction_ev_a3", "force_traction_gpa",
    "flags", "failure_site", "structure_ref",
)

_CURVE_FIELDS = (
    "path_id", "backend", "member_id", "geometry_source", "status", "n_active_planes", "area_a2",
    "zero_point_id", "points", "accepted_points", "peak_resolved", "peak_reason", "peak_traction_gpa",
    "peak_opening_a", "peak_bracket_lower_a", "peak_bracket_upper_a", "largest_sampled_traction_gpa",
    "largest_sampled_opening_a", "largest_secant_traction_gpa", "largest_force_traction_gpa",
    "largest_force_traction_opening_a", "failure_resolved", "failure_criterion",
    "failure_reason",
    "failure_opening_lower_a", "failure_opening_upper_a", "failure_local_opening_lower_a",
    "failure_local_opening_upper_a", "failure_site", "traction_at_zero_opening_gpa", "d_star_a", "d_star_from_t_gen_a",
    "work_relative_to", "work_of_separation_j_m2", "work_of_separation_from_d_star_j_m2",
    "energy_at_largest_gap_j_m2", "energy_at_largest_gap_from_d_star_j_m2",
    "largest_completed_opening_a", "work_of_separation_reason",
    "abrupt_changes", "force_intervals_checked", "force_intervals_disagree",
    "force_intervals_disagree_unexplained",
    "force_max_abs_difference_gpa", "flags",
)


def _clean(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        return _clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


def curve_summary_row(curve: Mapping[str, Any]) -> dict[str, Any]:
    """One flat row of headline numbers for a curve."""

    row: dict[str, Any] = {name: curve[name] for name in _KEY_FIELDS}
    row.update(
        status=curve["status"],
        n_active_planes=curve["n_active_planes"],
        area_a2=curve["area_a2"],
        zero_point_id=curve["zero_point_id"],
        points=len(curve["points"]),
        accepted_points=sum(point["accepted"] for point in curve["points"]),
        flags=";".join(curve["flags"]),
        abrupt_changes=";".join(
            f"{item['opening_a'][0]:g}-{item['opening_a'][1]:g}" for item in curve["abrupt_changes"]
        ),
    )
    if curve["status"] != "ok":
        return row
    peak, failure, work, force = (
        curve["peak"], curve["failure"], curve["work_of_separation"], curve["force_check"],
    )
    bracket = peak["bracket_opening_a"] or [None, None]
    interval = failure["opening_a"] or [None, None]
    local = failure["measured_local_opening_a"] or [None, None]
    site = failure["failure_site"]
    row.update(
        peak_resolved=peak["resolved"],
        peak_reason=peak["reason"],
        peak_traction_gpa=peak["peak_traction_gpa"],
        peak_opening_a=peak["peak_opening_a"],
        peak_bracket_lower_a=bracket[0],
        peak_bracket_upper_a=bracket[1],
        largest_sampled_traction_gpa=peak["largest_sampled_traction_gpa"],
        largest_sampled_opening_a=peak["largest_sampled_opening_a"],
        largest_secant_traction_gpa=peak["largest_secant_traction_gpa"],
        largest_force_traction_gpa=peak["largest_force_traction_gpa"],
        largest_force_traction_opening_a=peak["largest_force_traction_opening_a"],
        failure_resolved=failure["resolved"],
        failure_criterion=failure["criterion"],
        failure_reason=failure["reason"],
        failure_opening_lower_a=interval[0],
        failure_opening_upper_a=interval[1],
        failure_local_opening_lower_a=local[0],
        failure_local_opening_upper_a=local[1],
        failure_site=";".join(site) if isinstance(site, list) else site,
        traction_at_zero_opening_gpa=curve["zero_traction"]["traction_at_zero_opening_gpa"],
        d_star_a=curve["zero_traction"]["d_star_a"],
        d_star_from_t_gen_a=curve["zero_traction"]["d_star_from_t_gen_a"],
        work_relative_to=work["relative_to"],
        work_of_separation_j_m2=work["work_of_separation_j_m2"],
        work_of_separation_from_d_star_j_m2=work["work_of_separation_from_d_star_j_m2"],
        energy_at_largest_gap_j_m2=work["energy_at_largest_gap_j_m2"],
        energy_at_largest_gap_from_d_star_j_m2=work["energy_at_largest_gap_from_d_star_j_m2"],
        largest_completed_opening_a=work["largest_completed_opening_a"],
        work_of_separation_reason=work["reason"],
        force_intervals_checked=force["intervals_checked"],
        force_intervals_disagree=force["disagree"],
        force_intervals_disagree_unexplained=force["disagree_unexplained"],
        force_max_abs_difference_gpa=force["max_abs_difference_gpa"],
    )
    return row


def _cell(value: Any, digits: int = 4) -> str:
    if value is None or value == "":
        return "–"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _markdown(payload: Mapping[str, Any], command: str) -> str:
    provenance = payload.get("provenance", {})
    lines = [
        "# Normal-opening analysis",
        "",
        f"Regenerate with `{command}`.",
        "",
        f"- Points: `{provenance.get('points')}` sha256 `{provenance.get('points_sha256')}`",
        f"- Manifest: `{provenance.get('manifest')}` sha256 `{provenance.get('manifest_sha256')}`",
        f"- Code: interfaceforge {provenance.get('interfaceforge_version')} commit "
        f"`{provenance.get('git_commit')}` (dirty: {provenance.get('git_dirty')}); "
        f"pin `{provenance.get('interfaceforge_revision_pin')}`, matches: {provenance.get('revision_matches_pin')}",
        f"- Reference backend: `{payload['reference_backend']}`",
        f"- Run flags: {', '.join(payload.get('flags', [])) or 'none'}",
        "",
        "## Curves",
        "",
        "g in J/m², T in GPa, openings in Å. An unresolved peak has no peak value; the largest sampled "
        "traction is then only the largest value seen. W_sep is given only when the large-gap energy "
        "met the plateau tolerance; g(largest gap) is always given. d* is the zero-traction opening; "
        "without an accepted point on each side of it, W_sep is relative to d = 0 only.",
        "",
        "| path | backend | member | geometry | status | peak T | at d | bracket | largest sampled T | "
        "failure d | criterion | T(0) | d* | W_sep from d=0 | W_sep from d* | g(largest gap) | at d | flags |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for curve in payload["curves"]:
        row = curve_summary_row(curve)
        bracket = (
            f"{_cell(row.get('peak_bracket_lower_a'), 3)}–{_cell(row.get('peak_bracket_upper_a'), 3)}"
            if row.get("peak_resolved") else "–"
        )
        failure = (
            f"{_cell(row.get('failure_opening_lower_a'), 3)}–{_cell(row.get('failure_opening_upper_a'), 3)}"
            if row.get("failure_resolved") else f"unresolved ({row.get('failure_reason') or '–'})"
        )
        lines.append(
            "| " + " | ".join(
                [
                    row["path_id"], row["backend"], row["member_id"], row["geometry_source"], row["status"],
                    _cell(row.get("peak_traction_gpa"), 3) if row.get("peak_resolved")
                    else f"unresolved ({row.get('peak_reason') or '–'})",
                    _cell(row.get("peak_opening_a"), 3), bracket,
                    _cell(row.get("largest_sampled_traction_gpa"), 3), failure,
                    _cell(row.get("failure_criterion")), _cell(row.get("traction_at_zero_opening_gpa"), 3),
                    _cell(row.get("d_star_a"), 3), _cell(row.get("work_of_separation_j_m2")),
                    _cell(row.get("work_of_separation_from_d_star_j_m2")),
                    _cell(row.get("energy_at_largest_gap_j_m2")),
                    _cell(row.get("largest_completed_opening_a"), 3),
                    row["flags"].replace(";", ", ") or "–",
                ]
            ) + " |"
        )
    lines += ["", "## Gaps and abrupt changes", ""]
    noted = False
    for curve in payload["curves"]:
        name = "/".join(str(curve[key]) for key in _KEY_FIELDS)
        for point in curve["points"]:
            if point["gap_reason"]:
                noted = True
                lines.append(
                    f"- `{name}` point `{point['point_id']}` at d = {point['opening_per_plane_a']:g} Å: "
                    f"gap ({point['gap_reason']})"
                )
        for change in curve["abrupt_changes"]:
            noted = True
            lines.append(
                f"- `{name}` abrupt change between d = {change['opening_a'][0]:g} and "
                f"{change['opening_a'][1]:g} Å ({', '.join(change['reasons'])})"
            )
    if not noted:
        lines.append("None.")
    lines += [
        "",
        "## Committee spread and difference from the reference backend",
        "",
        "Spread is the sample standard deviation over the members of one backend. Δ is the committee "
        "mean minus the reference backend. They are separate quantities.",
        "",
        "| path | backend | geometry | members | quantity | mean | spread | Δ vs reference |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for group in payload["backends"]:
        delta = group["delta_vs_reference"]
        for name in (
            "peak_traction_gpa", "peak_opening_a", "d_star_a", "work_of_separation_j_m2",
            "work_of_separation_from_d_star_j_m2", "energy_at_largest_gap_j_m2",
        ):
            stat = group["scalars"][name]
            shift = None
            if delta and delta["scalars"].get(name):
                shift = delta["scalars"][name]["committee_mean_minus_reference"]
            lines.append(
                f"| {group['path_id']} | {group['backend']} | {group['geometry_source']} | "
                f"{stat['n_available']}/{stat['n_members']} | {name} | {_cell(stat['mean'])} | "
                f"{_cell(stat['spread'])} | {_cell(shift)} |"
            )
    lines += ["", "## Conventions", ""]
    lines += [f"- **{name}**: {text}" for name, text in payload["conventions"].items()]
    lines += ["", "## Tolerances", ""]
    declared = set(payload["tolerances_declared"])
    lines += [
        f"- `{name}` = {value:g} ({'manifest' if name in declared else 'default'})"
        for name, value in payload["tolerances"].items()
    ]
    return "\n".join(lines) + "\n"


_BACKEND_COLORS = ("#111111", "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
_MARKERS = ("o", "s", "^", "D", "v", "P", "X")


def _write_figures(payload: Mapping[str, Any], out: Path) -> dict[str, str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise DependencyError(
            "The normal-opening plots require matplotlib; install interfaceforge[report] or pass --no-plots"
        ) from exc

    curves = [curve for curve in payload["curves"] if curve["status"] == "ok"]
    if not curves:
        return {}
    paths = sorted({curve["path_id"] for curve in curves})
    backends = sorted({curve["backend"] for curve in curves})
    backends.sort(key=lambda name: name != payload["reference_backend"])
    color = {name: _BACKEND_COLORS[index % len(_BACKEND_COLORS)] for index, name in enumerate(backends)}
    outputs: dict[str, str] = {}
    for quantity, ylabel in (("energy_j_m2", "g (J/m²)"), ("traction_gpa", "T (GPa)")):
        figure, axes = plt.subplots(
            len(paths), 1, figsize=(6.4, 3.6 * len(paths)), squeeze=False, constrained_layout=True
        )
        for axis, path_id in zip(axes[:, 0], paths, strict=True):
            members: dict[str, int] = {}
            for curve in (item for item in curves if item["path_id"] == path_id):
                marker = _MARKERS[members.setdefault(curve["backend"], 0) % len(_MARKERS)]
                members[curve["backend"]] += 1
                style = {
                    "color": color[curve["backend"]],
                    "marker": marker,
                    "markersize": 4.5,
                    "linewidth": 1.0,
                    "linestyle": "-" if curve["geometry_source"] == "own_path" else "--",
                    "markerfacecolor": color[curve["backend"]] if curve["geometry_source"] == "own_path" else "white",
                }
                label = f"{curve['backend']} {curve['member_id']}"
                if curve["geometry_source"] == "reference_geometry":
                    label += " (reference geometry)"
                segments: dict[int, list[Mapping[str, Any]]] = {}
                for point in curve["points"]:
                    if point["accepted"] and point[quantity] is not None:
                        segments.setdefault(point["segment"], []).append(point)
                for number, segment in sorted(segments.items()):
                    axis.plot(
                        [point["opening_per_plane_a"] for point in segment],
                        [point[quantity] for point in segment],
                        label=label if number == min(segments) else None,
                        **style,
                    )
                gaps = [point["opening_per_plane_a"] for point in curve["points"] if not point["accepted"]]
                if gaps:
                    axis.plot(
                        gaps, [0.0] * len(gaps), linestyle="none", marker="x", markersize=6,
                        color=color[curve["backend"]], clip_on=False,
                    )
                for change in curve["abrupt_changes"]:
                    axis.axvspan(*change["opening_a"], color=color[curve["backend"]], alpha=0.12, linewidth=0)
            axis.axhline(0.0, color="0.6", linewidth=0.6)
            axis.set_title(path_id, fontsize=10)
            axis.set_xlabel("imposed opening per active plane d (Å)")
            axis.set_ylabel(ylabel)
            axis.legend(fontsize=7, frameon=False)
        figure.suptitle(
            "Raw points; lines join points of one smooth segment. × on the zero line: gap. Shaded: abrupt change.",
            fontsize=7,
        )
        stem = "normal_opening_energy" if quantity == "energy_j_m2" else "normal_opening_traction"
        for suffix in ("png", "svg"):
            target = out / f"{stem}.{suffix}"
            figure.savefig(target, dpi=200)
            outputs[f"{stem}_{suffix}"] = str(target)
        plt.close(figure)
    return outputs


def write_reports(
    payload: dict[str, Any],
    output_dir: str | Path,
    *,
    plots: bool = True,
    command: str | None = None,
) -> dict[str, str]:
    """Write ``normal_opening.{json,md}``, the point and curve tables and the plots."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    source = payload.get("provenance", {}).get("source", "MANIFEST.json")
    command = command or f"iface validate normal-opening {source} {Path(output_dir).as_posix()}"
    payload["regenerate_command"] = command
    outputs = {
        "json": str(out / "normal_opening.json"),
        "points_csv": str(out / "normal_opening_points.csv"),
        "curves_csv": str(out / "normal_opening_curves.csv"),
        "markdown": str(out / "normal_opening.md"),
    }
    extra_names = sorted({name for curve in payload["curves"] for point in curve["points"] for name in point["extra"]})
    with Path(outputs["points_csv"]).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=[*_POINT_FIELDS, *(f"extra.{name}" for name in extra_names)], extrasaction="ignore"
        )
        writer.writeheader()
        for curve in payload["curves"]:
            for point in curve["points"]:
                extras = {
                    f"extra.{name}": value if isinstance(value, (str, int, float)) or value is None
                    else json.dumps(_clean(value))
                    for name, value in point["extra"].items()
                }
                writer.writerow({**point, "flags": ";".join(point["flags"]), **extras})
    with Path(outputs["curves_csv"]).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CURVE_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for curve in payload["curves"]:
            writer.writerow(curve_summary_row(curve))
    Path(outputs["markdown"]).write_text(_markdown(payload, command), encoding="utf-8")
    if plots:
        outputs.update(_write_figures(payload, out))
    payload["outputs"] = {name: Path(path).name for name, path in outputs.items()}
    Path(outputs["json"]).write_text(
        json.dumps(_clean(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return outputs


def run_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Compact stdout summary: run flags, outputs and one line per curve."""

    return _clean(
        {
            "schema": payload["schema"],
            "flags": payload.get("flags", []),
            "regenerate_command": payload.get("regenerate_command"),
            "outputs": payload.get("outputs"),
            "curves": [
                {key: value for key, value in curve_summary_row(curve).items() if value not in (None, "")}
                for curve in payload["curves"]
            ],
        }
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", help="Manifest JSON, or a bare .jsonl points file (defaults, flagged)")
    parser.add_argument("output", help="Directory for normal_opening.{json,md}, the CSV tables and the plots")
    parser.add_argument("--no-plots", action="store_true", help="Skip the matplotlib figures")
    parser.add_argument(
        "--strict-revision", action="store_true",
        help="Fail unless the running checkout is clean and matches the manifest's interfaceforge_revision",
    )
    args = parser.parse_args(argv)
    payload = analyze_normal_opening(args.source, strict_revision=args.strict_revision)
    write_reports(payload, args.output, plots=not args.no_plots)
    print(json.dumps(run_summary(payload), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
