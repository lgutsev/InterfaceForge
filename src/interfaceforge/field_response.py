"""Finite-field response conventions, frame records and comparison metrics.

This module is deliberately NumPy/PyYAML-only so that preparation, comparison
and reporting work without torch, MACE-Field, LAMMPS or ASE.  Backend
adapters live in :mod:`interfaceforge.mace_field` and are imported lazily.

Conventions (all quantities are per periodic cell unless stated otherwise)
--------------------------------------------------------------------------
* field vector ``E``: Cartesian, V/Å.  0.001 V/Å = 0.1 MV/cm.
* electric enthalpy ``G(R, E)``: eV/cell, the quantity whose derivatives give
  ``-dG/dE = dipole`` (e·Å, i.e. Ω·P) and ``-dG/dR = F`` (eV/Å).
* forces: eV/Å.
* stress: eV/Å³, ASE sign (tensile positive), Voigt order xx, yy, zz, yz, xz, xy.
* dipole: e·Å per cell.  polarization: e/Å² (= dipole / Ω) and C/m².
"""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .errors import SafetyError

E_PER_A2_TO_C_PER_M2 = 16.02176634
"""1 e/Å² in C/m² (exact with the 2019 SI elementary charge)."""

V_PER_A_TO_MV_PER_CM = 100.0
"""1 V/Å = 1e10 V/m = 100 MV/cm."""

VOIGT_ORDER = ("xx", "yy", "zz", "yz", "xz", "xy")
VASP_STRESS_ORDER = ("xx", "yy", "zz", "xy", "yz", "zx")
KBAR_TO_EV_PER_A3 = 1.0 / 1602.1766208
GEOMETRY_DECIMALS = 8
FIELD_DECIMALS = 12

QUANTITIES = ("energy", "forces", "stress", "dipole", "polarization")


# --------------------------------------------------------------------------
# Units and sign conventions
# --------------------------------------------------------------------------

def field_v_per_a_to_mv_per_cm(value: float | np.ndarray) -> float | np.ndarray:
    return np.asarray(value, dtype=float) * V_PER_A_TO_MV_PER_CM if np.ndim(value) else float(value) * 100.0


def polarization_from_dipole(dipole_e_a: Sequence[float], volume_a3: float) -> np.ndarray:
    """Cell dipole (e·Å) → polarization (e/Å²).  Divide by the volume exactly once."""
    if not volume_a3 or volume_a3 <= 0:
        raise SafetyError(f"Polarization needs a positive cell volume, got {volume_a3!r}")
    return np.asarray(dipole_e_a, dtype=float) / float(volume_a3)


def e_per_a2_to_c_per_m2(polarization: Sequence[float] | float) -> np.ndarray:
    return np.asarray(polarization, dtype=float) * E_PER_A2_TO_C_PER_M2


def vasp_stress_to_voigt(stress_kbar_vasp: Sequence[float]) -> np.ndarray:
    """VASP ``in kB`` line (XX YY ZZ XY YZ ZX, pressure-like) → ASE Voigt eV/Å³.

    VASP prints the stress with compressive positive; ASE uses tensile
    positive.  Hence the sign flip as well as the reorder.
    """
    xx, yy, zz, xy, yz, zx = (float(v) for v in stress_kbar_vasp)
    return -np.array([xx, yy, zz, yz, zx, xy]) * KBAR_TO_EV_PER_A3


def full_to_voigt(tensor: Sequence[Sequence[float]]) -> np.ndarray:
    t = np.asarray(tensor, dtype=float)
    if t.shape != (3, 3):
        raise SafetyError(f"Stress tensor must be 3x3, got {t.shape}")
    return np.array([t[0, 0], t[1, 1], t[2, 2], t[1, 2], t[0, 2], t[0, 1]])


def normalize_stress(stress: Any) -> np.ndarray | None:
    """Accept 6-vector Voigt (ASE order) or a 3x3 tensor; return Voigt."""
    if stress is None:
        return None
    arr = np.asarray(stress, dtype=float)
    if arr.shape == (3, 3):
        return full_to_voigt(arr)
    if arr.shape == (6,):
        return arr
    raise SafetyError(f"Unsupported stress shape {arr.shape}")


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------

def cell_volume(cell: Sequence[Sequence[float]]) -> float:
    return float(abs(np.linalg.det(np.asarray(cell, dtype=float))))


def wrap_fractional(frac: np.ndarray) -> np.ndarray:
    wrapped = np.mod(frac, 1.0)
    wrapped[np.isclose(wrapped, 1.0, atol=1e-12)] = 0.0
    return wrapped


@dataclass
class Frame:
    """A fixed periodic geometry.  Positions are Cartesian Å, rows of ``cell`` are lattice vectors."""

    frame_id: str
    species: list[str]
    cell: np.ndarray
    positions: np.ndarray
    pbc: tuple[bool, bool, bool] = (True, True, True)
    parent_hash: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.cell = np.asarray(self.cell, dtype=float).reshape(3, 3)
        self.positions = np.asarray(self.positions, dtype=float).reshape(-1, 3)
        self.pbc = tuple(bool(x) for x in self.pbc)  # type: ignore[assignment]
        if len(self.species) != len(self.positions):
            raise SafetyError(f"{self.frame_id}: {len(self.species)} species for {len(self.positions)} positions")
        if cell_volume(self.cell) < 1e-6:
            raise SafetyError(f"{self.frame_id}: singular cell")

    @property
    def volume(self) -> float:
        return cell_volume(self.cell)

    @property
    def natoms(self) -> int:
        return len(self.species)

    def fractional(self) -> np.ndarray:
        return self.positions @ np.linalg.inv(self.cell)

    def structure_hash(self) -> str:
        return structure_hash(self.species, self.cell, self.positions, self.pbc)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "species": list(self.species),
            "cell": self.cell.tolist(),
            "positions": self.positions.tolist(),
            "pbc": list(self.pbc),
            "structure_hash": self.structure_hash(),
            "parent_hash": self.parent_hash,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Frame:
        frame = cls(
            frame_id=str(data["frame_id"]),
            species=[str(s) for s in data["species"]],
            cell=np.asarray(data["cell"], dtype=float),
            positions=np.asarray(data["positions"], dtype=float),
            pbc=tuple(data.get("pbc", (True, True, True))),
            parent_hash=data.get("parent_hash"),
            meta=dict(data.get("meta", {})),
        )
        recorded = data.get("structure_hash")
        if recorded and recorded != frame.structure_hash():
            raise SafetyError(f"{frame.frame_id}: structure hash does not match its coordinates")
        return frame


def structure_hash(species: Sequence[str], cell: Any, positions: Any, pbc: Sequence[bool]) -> str:
    """Hash of ordered species, cell, Cartesian positions and PBC (rounded to 1e-8 Å)."""
    payload = {
        "species": list(species),
        "cell": np.round(np.asarray(cell, dtype=float), GEOMETRY_DECIMALS).tolist(),
        "positions": np.round(np.asarray(positions, dtype=float), GEOMETRY_DECIMALS).tolist(),
        "pbc": [bool(x) for x in pbc],
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":")).replace("-0.0,", "0.0,")
    return hashlib.sha256(text.encode()).hexdigest()


def field_key(field_v_per_a: Sequence[float]) -> tuple[float, float, float]:
    vec = np.round(np.asarray(field_v_per_a, dtype=float), FIELD_DECIMALS) + 0.0
    return (float(vec[0]), float(vec[1]), float(vec[2]))


def frame_from_structure_dict(frame_id: str, data: Mapping[str, Any]) -> Frame:
    """Read our simple JSON structure or a pymatgen ``Structure.as_dict()`` without pymatgen."""
    if "lattice" in data and "sites" in data:  # pymatgen dict
        cell = np.asarray(data["lattice"]["matrix"], dtype=float)
        species, frac = [], []
        for site in data["sites"]:
            occupancy = site["species"]
            if len(occupancy) != 1 or not math.isclose(float(occupancy[0].get("occu", 1.0)), 1.0):
                raise SafetyError(f"{frame_id}: partial occupancy is not supported")
            species.append(str(occupancy[0]["element"]))
            frac.append(site["abc"])
        positions = np.asarray(frac, dtype=float) @ cell
        pbc = tuple(data["lattice"].get("pbc", (True, True, True)))
    else:
        cell = np.asarray(data["cell"], dtype=float)
        species = [str(s) for s in data["species"]]
        if "fractional" in data:
            positions = np.asarray(data["fractional"], dtype=float) @ cell
        else:
            positions = np.asarray(data["positions"], dtype=float)
        pbc = tuple(data.get("pbc", (True, True, True)))
    return Frame(frame_id, species, cell, positions, pbc)


def replicate(frame: Frame, reps: Sequence[int], frame_id: str | None = None) -> tuple[Frame, np.ndarray]:
    """Supercell by integer repeats; returns the frame and the parent-atom index of each new atom.

    Atom order: all atoms of image (0,0,0), then (0,0,1), … (ASE ``repeat`` order).
    """
    reps = [int(r) for r in reps]
    if len(reps) != 3 or min(reps) < 1:
        raise SafetyError(f"Invalid repeats {reps}")
    shifts = [(i, j, k) for i in range(reps[0]) for j in range(reps[1]) for k in range(reps[2])]
    positions, species, parent = [], [], []
    for shift in shifts:
        offset = np.asarray(shift, dtype=float) @ frame.cell
        positions.append(frame.positions + offset)
        species.extend(frame.species)
        parent.extend(range(frame.natoms))
    new = Frame(
        frame_id or f"{frame.frame_id}__x{''.join(map(str, reps))}",
        species,
        frame.cell * np.asarray(reps, dtype=float)[:, None],
        np.vstack(positions),
        frame.pbc,
        parent_hash=frame.structure_hash(),
        meta={**frame.meta, "transform": f"replicate {reps}"},
    )
    return new, np.asarray(parent)


def invert_domain(frame: Frame, frame_id: str | None = None) -> Frame:
    """Opposite polar domain by inversion through the origin: r_i → −r_i (wrapped), atom i ↦ i.

    For any model that is invariant under the O(3) action on (R, E):
    G_B(E) = G_A(−E), F_B(E) = −F_A(−E), ΔP_B(E) = −ΔP_A(−E), σ_B(E) = σ_A(−E).
    """
    frac = wrap_fractional(-frame.fractional())
    return Frame(
        frame_id or f"{frame.frame_id}__inv",
        list(frame.species),
        frame.cell.copy(),
        frac @ frame.cell,
        frame.pbc,
        parent_hash=frame.structure_hash(),
        meta={**frame.meta, "transform": "inversion r->-r (atom i maps to i)", "domain": "reversed"},
    )


def displace(frame: Frame, amplitude_a: float, seed: int, frame_id: str | None = None) -> Frame:
    """Deterministic random displacement (uniform direction, fixed |u| per atom), centre-of-mass free."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=frame.positions.shape)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    u *= float(amplitude_a)
    u -= u.mean(axis=0)
    return Frame(
        frame_id or f"{frame.frame_id}__d{seed}",
        list(frame.species),
        frame.cell.copy(),
        frame.positions + u,
        frame.pbc,
        parent_hash=frame.structure_hash(),
        meta={**frame.meta, "transform": f"random displacement |u|={amplitude_a} Å seed={seed}"},
    )


def polar_axis_from_rotations(rotations: Iterable[Any], cell: Any, tol: float = 1e-6) -> np.ndarray | None:
    """Cartesian unit vector of the polar axis, or ``None`` if the point group is non-polar.

    ``rotations`` are integer matrices acting on fractional coordinates (spglib
    convention, x' = W x).  The polar subspace is the subspace left invariant by
    every operation; a unique axis exists only when that subspace is 1-D.
    """
    cell = np.asarray(cell, dtype=float)
    rots = [np.asarray(r, dtype=float) for r in rotations]
    if not rots:
        raise SafetyError("No symmetry operations supplied")
    projector = sum(rots) / len(rots)  # group average projects onto the invariant subspace
    u, s, _ = np.linalg.svd(projector)
    rank = int(np.sum(s > tol))
    if rank == 0:
        return None
    if rank > 1:
        raise SafetyError(f"Invariant subspace has dimension {rank}; polar direction is not unique")
    frac_axis = u[:, 0]
    cart = frac_axis @ cell  # fractional direction vector → Cartesian
    cart /= np.linalg.norm(cart)
    # Deterministic sign: largest Cartesian component positive.
    if cart[np.argmax(np.abs(cart))] < 0:
        cart = -cart
    return cart


# --------------------------------------------------------------------------
# Field grids
# --------------------------------------------------------------------------

def field_grid(axis: Sequence[float], magnitudes_v_per_a: Sequence[float],
               extra_directions: Mapping[str, Sequence[float]] | None = None) -> list[dict[str, Any]]:
    """Zero field plus ± each magnitude along ``axis`` (and optional labelled extra directions)."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    grid = [{"label": "E0", "direction": "none", "magnitude": 0.0, "vector": [0.0, 0.0, 0.0]}]
    directions = {"polar": axis}
    for name, vec in (extra_directions or {}).items():
        v = np.asarray(vec, dtype=float)
        directions[name] = v / np.linalg.norm(v)
    for name, unit in directions.items():
        for magnitude in magnitudes_v_per_a:
            if magnitude <= 0:
                raise SafetyError("Field magnitudes must be positive; signs are generated")
            for sign, tag in ((1.0, "p"), (-1.0, "m")):
                vec = sign * float(magnitude) * unit
                grid.append({
                    "label": f"{name}_{tag}{magnitude:g}",
                    "direction": name,
                    "magnitude": sign * float(magnitude),
                    "vector": list(field_key(vec)),
                })
    return grid


# --------------------------------------------------------------------------
# Comparison records
# --------------------------------------------------------------------------

def _array_or_none(value: Any) -> list | None:
    return None if value is None else np.asarray(value, dtype=float).tolist()


def normalize_record(frame: Frame, field_v_per_a: Sequence[float], raw: Mapping[str, Any], *,
                     backend: str, model: Mapping[str, Any] | None, precision: str, run_id: str,
                     missing: Mapping[str, str] | None = None, dipole_is_polarization: bool = False,
                     extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build the comparison-contract record from raw backend values.

    ``raw`` uses keys ``energy`` (eV/cell), ``forces`` (eV/Å), ``stress`` (ASE
    Voigt or 3x3, eV/Å³), ``dipole`` (e·Å/cell) and/or ``polarization``
    (e/Å²).  Exactly one of dipole/polarization is the primary value; the other
    is derived with the instantaneous volume, once.
    """
    missing = dict(missing or {})
    volume = frame.volume
    energy = raw.get("energy")
    forces = raw.get("forces")
    stress = normalize_stress(raw.get("stress"))
    dipole = raw.get("dipole")
    polarization = raw.get("polarization")
    if dipole_is_polarization and dipole is not None:
        polarization, dipole = dipole, None
    if dipole is not None and polarization is not None:
        derived = polarization_from_dipole(dipole, volume)
        if not np.allclose(derived, polarization, rtol=1e-6, atol=1e-10):
            missing.setdefault("note", "backend dipole/volume differs from backend polarization; "
                                       "dipole kept as primary")
        polarization = derived
    elif dipole is not None:
        polarization = polarization_from_dipole(dipole, volume)
    elif polarization is not None:
        dipole = np.asarray(polarization, dtype=float) * volume
    for name, value in (("energy", energy), ("forces", forces), ("stress", stress),
                        ("dipole", dipole), ("polarization", polarization)):
        if value is None:
            missing.setdefault(name, "not returned by backend")
    if forces is not None and np.asarray(forces).shape != frame.positions.shape:
        raise SafetyError(f"{frame.frame_id}: force array shape {np.asarray(forces).shape} != {frame.positions.shape}")
    record = {
        "schema": "interfaceforge.field_record.v1",
        "run_id": run_id,
        "frame_id": frame.frame_id,
        "structure_hash": frame.structure_hash(),
        "parent_hash": frame.parent_hash,
        "species": list(frame.species),
        "cell": frame.cell.tolist(),
        "pbc": list(frame.pbc),
        "positions": frame.positions.tolist(),
        "volume_A3": volume,
        "field_V_per_A": list(field_key(field_v_per_a)),
        "model": dict(model) if model else None,
        "backend": backend,
        "precision": precision,
        "energy_eV": None if energy is None else float(energy),
        "energy_definition": "electric enthalpy G(R,E) per cell as returned by backend",
        "forces_eV_per_A": _array_or_none(forces),
        "stress_eV_per_A3_voigt": _array_or_none(stress),
        "stress_convention": "ASE: tensile positive; order " + ",".join(VOIGT_ORDER),
        "dipole_eA": _array_or_none(dipole),
        "polarization_e_per_A2": _array_or_none(polarization),
        "polarization_C_per_m2": None if polarization is None else e_per_a2_to_c_per_m2(polarization).tolist(),
        "missing": missing,
        "raw": {k: _jsonable(v) for k, v in raw.items()},
    }
    if extra:
        record["extra"] = {k: _jsonable(v) for k, v in extra.items()}
    return record


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def record_key(record: Mapping[str, Any]) -> tuple[str, str, tuple[float, float, float]]:
    return (record["frame_id"], record["structure_hash"], field_key(record["field_V_per_A"]))


def match_records(reference: Iterable[Mapping[str, Any]], candidate: Iterable[Mapping[str, Any]], *,
                  require_same_model: bool = False) -> tuple[list[tuple[dict, dict]], list[dict]]:
    """Pair records by (frame_id, structure hash, field); refuse identity drift.

    Returns matched pairs and a list of unmatched reference keys with reasons.
    With ``require_same_model`` (engine parity), a model hash or head mismatch
    raises: two different models are never an engine test.
    """
    cand: dict[tuple, dict] = {}
    for rec in candidate:
        key = record_key(rec)
        if key in cand:
            raise SafetyError(f"Duplicate candidate record for {key}")
        cand[key] = dict(rec)
    pairs, unmatched = [], []
    seen: set[tuple] = set()
    for ref in reference:
        key = record_key(ref)
        if key in seen:
            raise SafetyError(f"Duplicate reference record for {key}")
        seen.add(key)
        other = cand.get(key)
        if other is None:
            same_frame = [k for k in cand if k[0] == key[0]]
            reason = "no candidate at this field" if same_frame else "frame absent from candidate"
            if any(k[0] == key[0] and k[1] != key[1] for k in cand):
                raise SafetyError(f"{key[0]}: same frame id with a different geometry hash")
            unmatched.append({"frame_id": key[0], "field_V_per_A": list(key[2]), "reason": reason})
            continue
        if list(ref["species"]) != list(other["species"]):
            raise SafetyError(f"{key[0]}: species order differs between records")
        if require_same_model:
            a, b = ref.get("model") or {}, other.get("model") or {}
            if a.get("sha256") != b.get("sha256") or a.get("head") != b.get("head"):
                raise SafetyError(
                    f"{key[0]}: engine comparison requires the same checkpoint and head "
                    f"({a.get('sha256')}/{a.get('head')} vs {b.get('sha256')}/{b.get('head')})")
        pairs.append((dict(ref), other))
    return pairs, unmatched


# --------------------------------------------------------------------------
# Polarization branches
# --------------------------------------------------------------------------

def polarization_quanta(cell: Any) -> np.ndarray:
    """Polarization quantum vectors e·R_i/Ω (rows, e/Å²)."""
    cell = np.asarray(cell, dtype=float)
    return cell / cell_volume(cell)


def branch_difference(p: Sequence[float], p0: Sequence[float], cell: Any,
                      ambiguity: float = 0.25) -> tuple[np.ndarray, bool]:
    """ΔP = P − P0 on the branch nearest zero, and an ambiguity flag.

    The difference is expressed in the lattice basis of the quanta, wrapped to
    (−½, ½] quanta, and flagged ambiguous when any component exceeds
    ``ambiguity`` quanta (a small field cannot legitimately move P that far).
    """
    quanta = polarization_quanta(cell)
    delta = np.asarray(p, dtype=float) - np.asarray(p0, dtype=float)
    coeff = np.linalg.solve(quanta.T, delta)
    wrapped = coeff - np.round(coeff)
    return wrapped @ quanta, bool(np.any(np.abs(wrapped) > ambiguity))


# --------------------------------------------------------------------------
# Field-odd response and Born charges
# --------------------------------------------------------------------------

def field_odd_forces(forces_plus: Any, forces_minus: Any) -> np.ndarray:
    return 0.5 * (np.asarray(forces_plus, dtype=float) - np.asarray(forces_minus, dtype=float))


def born_projection(born: Any, field_unit: Sequence[float]) -> np.ndarray:
    """Force per unit field (e) expected from Born charges: F_iβ/|E| = Σ_α ê_α Z*_iαβ.

    ``born`` has shape (N, 3, 3) with Z*_iαβ = ∂(ΩP_α)/∂r_iβ = ∂F_iβ/∂E_α.
    """
    z = np.asarray(born, dtype=float)
    e = np.asarray(field_unit, dtype=float)
    e = e / np.linalg.norm(e)
    return np.einsum("a,iab->ib", e, z)


def acoustic_sum_rule(born: Any) -> np.ndarray:
    return np.asarray(born, dtype=float).sum(axis=0)


def response_metrics(model: Any, reference: Any, noise: float = 0.0, noise_factor: float = 3.0) -> dict[str, Any]:
    """Absolute and relative-norm errors between two response arrays.

    Relative errors are suppressed (None) when the reference signal norm is
    below ``noise_factor × noise``.
    """
    m = np.asarray(model, dtype=float).ravel()
    r = np.asarray(reference, dtype=float).ravel()
    diff = m - r
    ref_norm = float(np.linalg.norm(r))
    resolved = ref_norm > noise_factor * noise * math.sqrt(max(len(r), 1)) if noise > 0 else ref_norm > 0
    cosine = float(m @ r / (np.linalg.norm(m) * ref_norm)) if ref_norm > 0 and np.linalg.norm(m) > 0 else None
    return {
        "n": int(len(r)),
        "max_abs_error": float(np.max(np.abs(diff))) if len(diff) else None,
        "rms_error": float(np.sqrt(np.mean(diff ** 2))) if len(diff) else None,
        "reference_norm": ref_norm,
        "model_norm": float(np.linalg.norm(m)),
        "relative_norm_error": float(np.linalg.norm(diff) / ref_norm) if resolved else None,
        "cosine": cosine,
        "sign_agrees": None if cosine is None else bool(cosine > 0),
        "resolved_above_noise": bool(resolved),
        "noise_per_component": noise,
    }


# --------------------------------------------------------------------------
# Finite-difference consistency checks (model-internal)
# --------------------------------------------------------------------------

Evaluator = Callable[[np.ndarray, np.ndarray], Mapping[str, Any]]
"""``evaluate(positions_cart, field_vector) -> {"energy", "forces", "dipole", ...}``"""


def fd_dipole_check(evaluate: Evaluator, positions: Any, field0: Sequence[float],
                    steps: Sequence[float] = (1e-2, 3e-3, 1e-3, 3e-4)) -> dict[str, Any]:
    """Compare −∂G/∂E (central differences of the *same* G) with the returned dipole."""
    positions = np.asarray(positions, dtype=float)
    e0 = np.asarray(field0, dtype=float)
    analytic = np.asarray(evaluate(positions, e0)["dipole"], dtype=float)
    sweep = []
    for h in steps:
        grad = np.zeros(3)
        for a in range(3):
            de = np.zeros(3)
            de[a] = h
            gp = float(evaluate(positions, e0 + de)["energy"])
            gm = float(evaluate(positions, e0 - de)["energy"])
            grad[a] = -(gp - gm) / (2 * h)
        sweep.append({"step_V_per_A": h, "minus_dG_dE": grad.tolist(),
                      "max_abs_diff_eA": float(np.max(np.abs(grad - analytic)))})
    return {"check": "-dG/dE == dipole", "field_V_per_A": e0.tolist(), "dipole_eA": analytic.tolist(),
            "sweep": sweep, "best_max_abs_diff_eA": min(s["max_abs_diff_eA"] for s in sweep)}


def fd_force_check(evaluate: Evaluator, positions: Any, field0: Sequence[float], atoms: Sequence[int],
                   steps: Sequence[float] = (1e-2, 3e-3, 1e-3, 3e-4)) -> dict[str, Any]:
    """Compare −∂G/∂r_i (central differences at fixed field) with returned forces on selected atoms."""
    positions = np.asarray(positions, dtype=float)
    e0 = np.asarray(field0, dtype=float)
    analytic = np.asarray(evaluate(positions, e0)["forces"], dtype=float)[list(atoms)]
    sweep = []
    for h in steps:
        grad = np.zeros((len(atoms), 3))
        for n, i in enumerate(atoms):
            for b in range(3):
                dp = positions.copy()
                dm = positions.copy()
                dp[i, b] += h
                dm[i, b] -= h
                grad[n, b] = -(float(evaluate(dp, e0)["energy"]) - float(evaluate(dm, e0)["energy"])) / (2 * h)
        sweep.append({"step_A": h, "max_abs_diff_eV_per_A": float(np.max(np.abs(grad - analytic)))})
    return {"check": "-dG/dR == F", "field_V_per_A": e0.tolist(), "atoms": list(map(int, atoms)),
            "sweep": sweep, "best_max_abs_diff_eV_per_A": min(s["max_abs_diff_eV_per_A"] for s in sweep)}


def born_charges_two_ways(evaluate: Evaluator, positions: Any, atoms: Sequence[int],
                          field_step: float = 1e-3, displacement: float = 1e-3) -> dict[str, Any]:
    """Model Born charges from ∂F_iβ/∂E_α and from ∂d_α/∂r_iβ (Maxwell relation of the same G).

    A field-component permutation or sign error in an adapter breaks the
    equality; a units error shows up as an implausible magnitude.
    """
    positions = np.asarray(positions, dtype=float)
    zero = np.zeros(3)
    z_force = np.zeros((len(atoms), 3, 3))
    for a in range(3):
        de = np.zeros(3)
        de[a] = field_step
        fp = np.asarray(evaluate(positions, de)["forces"], dtype=float)
        fm = np.asarray(evaluate(positions, -de)["forces"], dtype=float)
        z_force[:, a, :] = ((fp - fm) / (2 * field_step))[list(atoms)]
    z_dipole = np.zeros((len(atoms), 3, 3))
    for n, i in enumerate(atoms):
        for b in range(3):
            dp = positions.copy()
            dm = positions.copy()
            dp[i, b] += displacement
            dm[i, b] -= displacement
            d_plus = np.asarray(evaluate(dp, zero)["dipole"], dtype=float)
            d_minus = np.asarray(evaluate(dm, zero)["dipole"], dtype=float)
            z_dipole[n, :, b] = (d_plus - d_minus) / (2 * displacement)
    return {
        "check": "dF/dE == d(dipole)/dR (Born charge, units e)",
        "atoms": list(map(int, atoms)),
        "Z_from_forces": z_force.tolist(),
        "Z_from_dipole": z_dipole.tolist(),
        "max_abs_diff_e": float(np.max(np.abs(z_force - z_dipole))),
        "field_step_V_per_A": field_step,
        "displacement_A": displacement,
    }


# --------------------------------------------------------------------------
# Gates
# --------------------------------------------------------------------------

GATE_STATES = ("pass", "fail", "inconclusive", "not_run")


def engine_parity_gate(pairs: Sequence[tuple[Mapping, Mapping]], *, force_tol: float = 1e-6,
                       energy_tol_per_atom: float = 1e-6, pol_tol_c_m2: float = 1e-6) -> dict[str, Any]:
    """GPU-vs-torch style parity on matched FP64 records of the *same* checkpoint and head."""
    if not pairs:
        return {"state": "not_run", "reason": "no matched records from a second backend"}
    worst = {"force_eV_per_A": 0.0, "energy_eV_per_atom": 0.0, "polarization_C_per_m2": 0.0}
    missing = set()
    for ref, cand in pairs:
        if ref.get("precision") != "float64" or cand.get("precision") != "float64":
            return {"state": "not_run", "reason": "parity gate is defined for FP64 on both backends"}
        n = len(ref["species"])
        if ref.get("energy_eV") is not None and cand.get("energy_eV") is not None:
            worst["energy_eV_per_atom"] = max(worst["energy_eV_per_atom"],
                                              abs(ref["energy_eV"] - cand["energy_eV"]) / n)
        else:
            missing.add("energy")
        if ref.get("forces_eV_per_A") is not None and cand.get("forces_eV_per_A") is not None:
            worst["force_eV_per_A"] = max(worst["force_eV_per_A"], float(np.max(np.abs(
                np.asarray(ref["forces_eV_per_A"]) - np.asarray(cand["forces_eV_per_A"])))))
        else:
            missing.add("forces")
        if ref.get("polarization_C_per_m2") is not None and cand.get("polarization_C_per_m2") is not None:
            dp, _ = branch_difference(ref["polarization_e_per_A2"], cand["polarization_e_per_A2"], ref["cell"])
            worst["polarization_C_per_m2"] = max(worst["polarization_C_per_m2"],
                                                 float(np.max(np.abs(e_per_a2_to_c_per_m2(dp)))))
        else:
            missing.add("polarization")
    ok = (worst["force_eV_per_A"] <= force_tol and worst["energy_eV_per_atom"] <= energy_tol_per_atom
          and worst["polarization_C_per_m2"] <= pol_tol_c_m2)
    state = "pass" if ok and not missing else ("fail" if not ok else "inconclusive")
    return {"state": state, "n_pairs": len(pairs), "worst": worst, "missing": sorted(missing),
            "tolerances": {"force_eV_per_A": force_tol, "energy_eV_per_atom": energy_tol_per_atom,
                           "polarization_C_per_m2": pol_tol_c_m2}}


def response_gate(per_phase: Mapping[str, Mapping[str, Any]], rel_tol: float = 0.20) -> dict[str, Any]:
    """HfO₂ response gate from per-phase {forces_odd, delta_p} metrics against DFT."""
    if not per_phase:
        return {"state": "not_run", "reason": "no DFT reference labels"}
    verdicts = {}
    for phase, metrics in per_phase.items():
        states = []
        for name in ("forces_odd", "delta_p"):
            m = metrics.get(name)
            if not m:
                states.append("not_run")
            elif not m["resolved_above_noise"]:
                states.append("inconclusive")
            elif not m["sign_agrees"] or (m["relative_norm_error"] or 0) > rel_tol:
                states.append("fail")
            else:
                states.append("pass")
        verdicts[phase] = ("fail" if "fail" in states else "inconclusive" if "inconclusive" in states
                           else "not_run" if "not_run" in states else "pass")
    values = set(verdicts.values())
    state = ("fail" if "fail" in values else "inconclusive" if "inconclusive" in values
             else "not_run" if values == {"not_run"} else "pass" if values == {"pass"} else "inconclusive")
    return {"state": state, "per_phase": verdicts, "relative_norm_tolerance": rel_tol}


def sha256_file(path: Any, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()
