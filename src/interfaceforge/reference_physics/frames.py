"""Offline frame loading and strict reference/prediction matching.

Frames are matched by ``(campaign, trajectory, source_frame)`` and then checked
atom by atom: species, order, positions, cell and periodicity must agree
before any force is compared. Nothing here writes to, relabels or re-splits a
source.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ConfigurationError, DependencyError
from .core import CheckResult, require, unit_factor

Key = tuple[str, str, int]


@dataclass
class Frame:
    key: Key
    symbols: np.ndarray
    positions: np.ndarray
    cell: np.ndarray
    pbc: tuple[bool, bool, bool]
    forces: np.ndarray | None = None
    error_norm: np.ndarray | None = None
    mobile: np.ndarray | None = None
    converged: bool | None = None
    info: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)

    @property
    def natoms(self) -> int:
        return len(self.symbols)


def resolve_path(template: str, roots: Mapping[str, str], base: Path) -> Path:
    """Expand ``{root}`` placeholders; relative paths are relative to the config file."""
    try:
        text = str(template).format(**roots)
    except KeyError as exc:
        raise ConfigurationError(
            f"path {template!r} uses root {exc.args[0]!r}, which is not in `roots` and was "
            "not given with --root"
        ) from exc
    path = Path(text).expanduser()
    return path if path.is_absolute() else (base / path)


def _ase_iread() -> Any:
    try:
        from ase.io import iread
    except ImportError as exc:  # pragma: no cover - exercised only without ASE
        raise DependencyError(
            "reference-physics frame loading needs ASE: pip install 'interfaceforge[vasp]'"
        ) from exc
    return iread


def _array(atoms: Any, key: str) -> np.ndarray | None:
    if key in atoms.arrays:
        return np.asarray(atoms.arrays[key], dtype=float)
    calc = getattr(atoms, "calc", None)
    if calc is not None and key in getattr(calc, "results", {}):
        return np.asarray(calc.results[key], dtype=float)
    return None


def _truth(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "t", "yes", "y"}:
        return True
    if text in {"0", "false", "f", "no", "n"}:
        return False
    return None


def load_extxyz(
    spec: Mapping[str, Any], roots: Mapping[str, str], base: Path, role: str,
    result: CheckResult, where: str,
) -> tuple[list[Frame], Path]:
    path = resolve_path(require(spec, "path", where), roots, base)
    if not path.is_file():
        raise ConfigurationError(f"{where}: {role} file {path} does not exist")
    forces_key = spec.get("forces_key")
    force_factor = unit_factor("force", spec.get("force_unit"), where) if forces_key else 1.0
    length_factor = unit_factor("length", spec.get("length_unit"), where)
    campaign_key, campaign = spec.get("campaign_key"), spec.get("campaign", "")
    trajectory_key = spec.get("trajectory_key")
    trajectory = spec.get("trajectory")
    frame_key = spec.get("frame_key")
    if trajectory_key is None and trajectory is None:
        raise ConfigurationError(f"{where}: give trajectory_key or a literal trajectory")
    if frame_key is None and not spec.get("frame_from_position"):
        raise ConfigurationError(
            f"{where}: give frame_key, or frame_from_position: true to use file order"
        )
    select = dict(spec.get("select") or {})
    mask_key, converged_key = spec.get("mobile_mask_key"), spec.get("converged_key")
    frames: list[Frame] = []
    for position, atoms in enumerate(_ase_iread()(str(path), index=":", format="extxyz")):
        info = dict(atoms.info)
        if any(str(info.get(k)) != str(v) for k, v in select.items()):
            continue
        name = str(info[trajectory_key]) if trajectory_key else str(trajectory)
        key_campaign = str(info.get(campaign_key, "")) if campaign_key else str(campaign)
        if (trajectory_key and trajectory_key not in info) or (
            frame_key and frame_key not in info
        ) or (campaign_key and campaign_key not in info):
            result.exclude(role, (key_campaign, name, position), "missing_identity",
                           f"position {position} in {path.name} lacks an identity key")
            continue
        frame_id = int(info[frame_key]) if frame_key else position
        forces = None
        if forces_key:
            forces = _array(atoms, forces_key)
            if forces is None:
                result.exclude(role, (key_campaign, name, frame_id), "missing_forces",
                               f"no {forces_key!r} array")
                continue
            forces = forces * force_factor
        mobile = None
        if mask_key:
            raw = atoms.arrays.get(mask_key)
            if raw is not None:
                raw = np.asarray(raw)
                mobile = (raw.reshape(len(atoms), -1) != 0).any(axis=1)
            elif mask_key == "move_mask":
                # ASE turns an extxyz `move_mask` column into constraints on read.
                mobile = np.ones(len(atoms), dtype=bool)
                for constraint in atoms.constraints:
                    kind = type(constraint).__name__
                    if kind == "FixAtoms":
                        mobile[constraint.index] = False
                    elif kind == "FixCartesian" and np.all(constraint.mask):
                        mobile[constraint.index] = False
        frames.append(Frame(
            key=(key_campaign, name, frame_id),
            symbols=np.asarray(atoms.get_chemical_symbols()),
            positions=np.asarray(atoms.positions, dtype=float) * length_factor,
            cell=np.asarray(atoms.cell.array, dtype=float) * length_factor,
            pbc=tuple(bool(x) for x in atoms.pbc),
            forces=forces,
            mobile=mobile,
            converged=_truth(info.get(converged_key)) if converged_key else None,
            info=info,
        ))
    return frames, path


def load_dispatch_calibration(
    spec: Mapping[str, Any], roots: Mapping[str, str], base: Path, role: str,
    result: CheckResult, where: str,
) -> tuple[list[Frame], list[Path]]:
    """Per-atom force-error norms from a dispatcher committee calibration.

    Reads ``committee_calibration.json`` (frame list), its ``atoms_<split>.npz``
    (``sigma_err_type``: committee spread, ``|<F> - F_DFT|`` and DeePMD type per
    atom, frames concatenated in list order) and the DeePMD systems the
    committee was evaluated on (``type.raw``, ``set.*/coord.npy``, ``box.npy``,
    ``frame_map.csv``). The stored product is an error *norm*; vector
    predictions were not kept, so only norm-derived metrics are available.
    """
    calibration = resolve_path(require(spec, "calibration", where), roots, base)
    atoms_path = resolve_path(require(spec, "atoms", where), roots, base)
    deepmd_root = resolve_path(require(spec, "deepmd_root", where), roots, base)
    force_factor = unit_factor("force", spec.get("force_unit"), where)
    length_factor = unit_factor("length", spec.get("length_unit"), where)
    split = str(spec.get("split", "test"))
    strip = int(spec.get("trajectory_strip_components", 3))
    separator = str(spec.get("trajectory_separator", "_"))
    payload = json.loads(calibration.read_text(encoding="utf-8"))
    listed = payload["frames"][split]
    table = np.load(atoms_path)[str(spec.get("array", "sigma_err_type"))]
    if len(table) != sum(int(item["natoms"]) for item in listed):
        raise ConfigurationError(
            f"{where}: {atoms_path.name} has {len(table)} atoms but {calibration.name} lists "
            f"{sum(int(item['natoms']) for item in listed)}"
        )
    systems: dict[str, dict[str, Any]] = {}
    inputs = [calibration, atoms_path]
    frames: list[Frame] = []
    offset = 0
    for item in listed:
        natoms = int(item["natoms"])
        block = table[offset:offset + natoms]
        offset += natoms
        system = str(item["system"])
        if system not in systems:
            root = deepmd_root / system
            type_map = (root / "type_map.raw").read_text(encoding="utf-8").split()
            types = np.loadtxt(root / "type.raw", dtype=int).reshape(-1)
            with open(root / "frame_map.csv", encoding="utf-8", newline="") as stream:
                frame_map = {int(r["local_frame"]): int(r["source_frame"])
                             for r in csv.DictReader(stream)}
            sets = sorted(root.glob("set.*"))
            coord = np.concatenate([np.load(s / "coord.npy") for s in sets])
            box = np.concatenate([np.load(s / "box.npy") for s in sets])
            systems[system] = {"types": types, "map": type_map, "frames": frame_map,
                               "coord": coord, "box": box}
            inputs += [root / "type.raw", root / "frame_map.csv"]
            inputs += [s / name for s in sets for name in ("coord.npy", "box.npy")]
        data = systems[system]
        index = int(item["index"])
        name = separator.join(system.split("/")[strip:])
        key = (str(spec.get("campaign", "")), name, data["frames"].get(index, -1))
        if index not in data["frames"] or natoms != len(data["types"]):
            result.exclude(role, key, "prediction_index_unresolved",
                           f"{system} index {index} not in frame_map.csv or atom count differs")
            continue
        if not np.array_equal(block[:, 2].astype(int), data["types"]):
            result.exclude(role, key, "prediction_species_mismatch",
                           "stored per-atom types differ from the evaluated system's type.raw")
            continue
        frames.append(Frame(
            key=key,
            symbols=np.asarray([data["map"][t] for t in data["types"]]),
            positions=data["coord"][index].reshape(-1, 3) * length_factor,
            cell=data["box"][index].reshape(3, 3) * length_factor,
            pbc=(True, True, True),
            error_norm=block[:, int(spec.get("error_column", 1))] * force_factor,
            info={"system": system, "index": index},
        ))
    return frames, inputs


def load_frames(
    spec: Mapping[str, Any], roots: Mapping[str, str], base: Path, role: str,
    result: CheckResult, where: str,
) -> list[Frame]:
    kind = spec.get("format", "extxyz")
    if kind == "extxyz":
        frames, path = load_extxyz(spec, roots, base, role, result, where)
        result.inputs.append(path)
    elif kind == "dispatch_calibration":
        frames, paths = load_dispatch_calibration(spec, roots, base, role, result, where)
        result.inputs.extend(paths)
    else:
        raise ConfigurationError(f"{where}: unknown frame format {kind!r}")
    return frames


def input_paths(spec: Mapping[str, Any], roots: Mapping[str, str], base: Path) -> list[Path]:
    """Top-level paths a frame source needs, for --dry-run."""
    keys = ("path",) if spec.get("format", "extxyz") == "extxyz" else (
        "calibration", "atoms", "deepmd_root")
    return [resolve_path(spec[k], roots, base) for k in keys if spec.get(k)]


def minimum_image(delta: np.ndarray, cell: np.ndarray, pbc: Sequence[bool]) -> np.ndarray:
    if not any(pbc) or abs(np.linalg.det(cell)) < 1e-12:
        return delta
    frac = delta @ np.linalg.inv(cell)
    for axis, periodic in enumerate(pbc):
        if periodic:
            frac[..., axis] -= np.round(frac[..., axis])
    return frac @ cell


def verify_pair(
    reference: Frame, prediction: Frame, *, position_tolerance: float, cell_tolerance: float
) -> tuple[str, str] | None:
    """Return ``(reason, detail)`` when the two frames are not the same configuration."""
    if reference.natoms != prediction.natoms:
        return "natoms_mismatch", f"{reference.natoms} vs {prediction.natoms}"
    if reference.pbc != prediction.pbc:
        return "periodicity_mismatch", f"{reference.pbc} vs {prediction.pbc}"
    cell_delta = float(np.abs(reference.cell - prediction.cell).max())
    if cell_delta > cell_tolerance:
        return "cell_mismatch", f"max |delta| {cell_delta:.3g} A"
    same_order = np.array_equal(reference.symbols, prediction.symbols)
    if not same_order:
        if Counter(reference.symbols.tolist()) == Counter(prediction.symbols.tolist()):
            return "atom_order_mismatch", "same composition, different species order"
        return "species_mismatch", "compositions differ"
    delta = minimum_image(prediction.positions - reference.positions, reference.cell,
                          reference.pbc)
    worst = float(np.linalg.norm(delta, axis=1).max()) if len(delta) else 0.0
    if worst > position_tolerance:
        # Same atoms listed in another order within a species?
        permuted = True
        for species in np.unique(reference.symbols):
            a = reference.positions[reference.symbols == species]
            b = prediction.positions[prediction.symbols == species]
            d = minimum_image(a[:, None, :] - b[None, :, :], reference.cell, reference.pbc)
            if (np.linalg.norm(d, axis=2).min(axis=1) > position_tolerance).any():
                permuted = False
                break
        if permuted:
            return "atom_order_mismatch", "positions agree only after reordering atoms"
        return "position_mismatch", f"max displacement {worst:.3g} A"
    for label, frame in (("reference", reference), ("prediction", prediction)):
        for values in (frame.forces, frame.error_norm):
            if values is not None and not np.isfinite(values).all():
                return "nonfinite_forces", label
    return None


def match_frames(
    references: Sequence[Frame], predictions: Sequence[Frame], result: CheckResult, *,
    position_tolerance: float = 1e-4, cell_tolerance: float = 1e-4,
    require_converged: bool = False, role: str = "prediction",
) -> list[tuple[Frame, Frame]]:
    """Pair frames by identity, rejecting duplicates and anything that does not verify."""
    def unique(frames: Sequence[Frame], side: str) -> dict[Key, Frame]:
        counts = Counter(frame.key for frame in frames)
        for key, count in counts.items():
            if count > 1:
                result.exclude(side, key, f"duplicate_{side}_key",
                               f"{count} frames share this identity; none is used")
        return {frame.key: frame for frame in frames if counts[frame.key] == 1}

    ref, pred = unique(references, "reference"), unique(predictions, role)
    pairs = []
    for key in sorted(ref):
        frame = ref[key]
        if key not in pred:
            result.exclude("reference", key, f"no_{role}", f"no {role} frame with this identity")
            continue
        if frame.converged is False:
            result.exclude("reference", key, "not_converged",
                           "reference marked unconverged")
            continue
        if frame.converged is None:
            if require_converged:
                result.exclude("reference", key, "convergence_unknown",
                               "require_converged is set and no convergence record exists")
                continue
            if "convergence_not_recorded" not in frame.flags:
                frame.flags.append("convergence_not_recorded")
        problem = verify_pair(frame, pred[key], position_tolerance=position_tolerance,
                              cell_tolerance=cell_tolerance)
        if problem:
            result.exclude("pair", key, *problem)
            continue
        pairs.append((frame, pred[key]))
    for key in sorted(set(pred) - set(ref)):
        result.exclude(role, key, "no_reference", "no reference frame with this identity")
    return pairs


def apply_split_history(
    pairs: list[tuple[Frame, Frame]], spec: Mapping[str, Any] | None,
    roots: Mapping[str, str], base: Path, result: CheckResult, where: str,
) -> list[tuple[Frame, Frame]]:
    """Drop frames that were trained on; flag shared trajectories and unknown history."""
    if not spec:
        for reference, _ in pairs:
            reference.flags.append("split_unknown")
        result.notes.append("No split ledger configured: every frame is flagged split_unknown.")
        return pairs
    path = resolve_path(require(spec, "path", where), roots, base)
    result.inputs.append(path)
    columns = {"trajectory": "trajectory", "frame": "source_frame", "split": "split",
               **dict(spec.get("columns") or {})}
    training = {str(s) for s in spec.get("training_splits", ["train"])}
    statuses = {str(s) for s in spec.get("training_statuses", [])}
    split_of: dict[tuple[str, int], str] = {}
    digest_of: dict[tuple[str, int], str] = {}
    trained_trajectories: set[str] = set()
    trained_digests: set[str] = set()
    with open(path, encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=str(spec.get("delimiter", ","))):
            try:
                key = (row[columns["trajectory"]], int(row[columns["frame"]]))
            except (KeyError, ValueError):
                continue  # rows without a frame identity (e.g. added sources) cannot match
            split = row[columns["split"]]
            split_of[key] = split
            digest = row.get(columns.get("geometry", ""), "")
            if digest:
                digest_of[key] = digest
            used = split in training and (
                not statuses or row.get(columns.get("status", "status"), "") in statuses)
            if used:
                trained_trajectories.add(key[0])
                if digest:
                    trained_digests.add(digest)
    kept = []
    for reference, prediction in pairs:
        key = (reference.key[1], reference.key[2])
        if key not in split_of:
            reference.flags.append("split_unknown")
        elif split_of[key] in training:
            result.exclude("reference", reference.key, "in_training_split",
                           f"ledger split {split_of[key]!r}")
            continue
        elif digest_of.get(key) in trained_digests:
            result.exclude("reference", reference.key, "geometry_in_training",
                           "geometry digest also present in a training row")
            continue
        if key[0] in trained_trajectories:
            reference.flags.append("trajectory_shared_with_training")
        kept.append((reference, prediction))
    return kept
