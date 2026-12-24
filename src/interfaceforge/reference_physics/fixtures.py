"""Deterministic synthetic fixtures, one per system.

Every file written here is generated from fixed seeds. The geometries are
schematic, the "DFT" forces are random numbers and the "model" errors are
injected by construction, so that each known failure mode has a known answer:

- SiN-TiN: a short N-N pair whose large error is hidden by the pooled RMSE; one
  prediction frame with a swapped atom order; a duplicated prediction; a frame
  the ledger assigns to training; constrained atoms that keep raw forces.
- HfO2: a model that reproduces functional A exactly while functional B
  reverses two phases; one phase missing under B.
- FAPbI3: independent large cells plus an exact 2x2x2 tiling of a small frame.
- NiO/SAM: a surface proton that crosses a periodic boundary, a phosphonate
  contact that hovers inside the hysteresis band, and a dry bottom face.

None of it is campaign evidence; the config is stamped ``evidence: synthetic``.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..errors import DependencyError, SafetyError


def _ase() -> tuple[Any, Any]:
    try:
        from ase import Atoms
        from ase.io import write
    except ImportError as exc:  # pragma: no cover
        raise DependencyError("fixtures need ASE: pip install 'interfaceforge[vasp]'") from exc
    return Atoms, write


def _frame(symbols: list[str], positions: np.ndarray, cell: Any, info: dict[str, Any],
           arrays: dict[str, np.ndarray]) -> Any:
    atoms_cls, _ = _ase()
    atoms = atoms_cls(symbols=symbols, positions=positions, cell=cell, pbc=True)
    atoms.info.update(info)
    for name, values in arrays.items():
        atoms.new_array(name, values)
    return atoms


def _sin_tin(root: Path) -> dict[str, Any]:
    rng = np.random.default_rng(20261224)
    _, write = _ase()
    symbols, base = [], []
    for layer in range(8):
        cation = "Ti" if layer < 4 else "Si"
        for ix in range(3):
            for iy in range(3):
                symbols.append(cation if (ix + iy + layer) % 2 == 0 else "N")
                base.append([2.0 * ix + 0.3, 2.0 * iy + 0.3, 2.0 * layer + 0.5])
    base_positions = np.array(base)
    nitrogens = [k for k, s in enumerate(symbols) if s == "N" and 6.0 < base[k][2] < 9.0]
    first = nitrogens[0]
    partner = min((k for k in nitrogens if k != first),
                  key=lambda k: np.linalg.norm(base_positions[k] - base_positions[first]))
    bond = base_positions[partner] - base_positions[first]
    base_positions[partner] = base_positions[first] + 1.40 * bond / np.linalg.norm(bond)
    cell = [6.0, 6.0, 16.0]
    mobile = (base_positions[:, 2] > 1.0).astype(int)
    references, predictions, ledger = [], [], []
    for t in range(4):
        name = f"synthetic_ifc_{t}"
        for step in range(6):
            frame = 10 * step
            jitter = rng.normal(0, 0.02, base_positions.shape)
            jitter[[first, partner]] = 0.0
            positions = base_positions + jitter
            dft = rng.normal(0, 0.5, positions.shape)
            error = rng.normal(0, 0.03, positions.shape)
            error[[first, partner]] = rng.normal(0, 0.25, (2, 3))
            info = {"source_run": name, "source_frame": frame, "split": "test"}
            references.append(_frame(symbols, positions, cell, info,
                                     {"REF_forces": dft, "move_mask": mobile}))
            order = np.arange(len(symbols))
            if (t, step) == (1, 2):  # same atoms, two rows swapped: must be rejected
                order[[0, 1]] = [1, 0]
            predictions.append(_frame([symbols[k] for k in order], positions[order], cell,
                                      info, {"MLIP_forces": (dft + error)[order]}))
            if (t, step) == (2, 3):  # ambiguous duplicate: neither copy may be used
                predictions.append(predictions[-1].copy())
            split = "train" if (t, step) == (3, 5) else "test"
            ledger.append({"source_run": name, "source_frame": frame, "split": split})
        ledger.append({"source_run": name, "source_frame": 5, "split": "train"} if t == 0
                      else {"source_run": name, "source_frame": 5, "split": "valid"})
    folder = root / "sin_tin"
    folder.mkdir(parents=True)
    write(str(folder / "reference.extxyz"), references, format="extxyz")
    write(str(folder / "predictions.extxyz"), predictions, format="extxyz")
    with open(folder / "split_ledger.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ["source_run", "source_frame", "split"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(ledger)
    common = {"format": "extxyz", "force_unit": "eV/Ang", "length_unit": "Ang",
              "campaign": "synthetic", "trajectory_key": "source_run",
              "frame_key": "source_frame"}
    return {
        "kind": "motif_forces", "system": "SiN-TiN (synthetic)",
        "model": {"dft_level": "synthetic functional A"},
        "reference": {**common, "path": "sin_tin/reference.extxyz", "forces_key": "REF_forces",
                      "mobile_mask_key": "move_mask"},
        "predictions": {**common, "path": "sin_tin/predictions.extxyz",
                        "forces_key": "MLIP_forces"},
        "split_history": {"path": "sin_tin/split_ledger.csv",
                          "columns": {"trajectory": "source_run", "frame": "source_frame",
                                      "split": "split"},
                          "training_splits": ["train"]},
        "motifs": {
            "region": {"cutoff": 2.5, "sides": {"TiN": ["Ti"], "SiN": ["Si"]}},
            "coordination": {"pair_cutoffs": {"N-Ti": 2.3, "N-Si": 2.3}},
            "short_contacts": {"name": "NN", "species": ["N", "N"], "cutoff": 1.70,
                               "cutoff_rationale": "1.2 x (r_cov,N + r_cov,N); fixture value",
                               "sensitivity_deltas": [-0.15, 0.15]},
        },
        "time_ordered": {"enabled": True, "min_frames": 4, "frame_interval_fs": 1.0},
        "statistics": {"min_trajectories": 3, "min_atoms": 30, "bootstrap_samples": 500,
                       "seed": 0},
        "tolerances": {"force_component_rmse": {
            "value": 75.0, "unit": "meV/Ang",
            "rationale": "fixture threshold chosen so the pooled error passes"}},
    }


def _hfo2(root: Path) -> dict[str, Any]:
    folder = root / "hfo2"
    folder.mkdir(parents=True)
    relaxed = {  # meV/atom above monoclinic, relaxed volume per f.u.
        "XC_A": {"monoclinic": (0.0, 34.6), "polar_orthorhombic": (25.0, 33.4),
                 "Pbcn": (40.0, 32.2), "tetragonal": (55.0, 32.9)},
        "XC_B": {"monoclinic": (0.0, 35.4), "polar_orthorhombic": (45.0, 34.1),
                 "Pbcn": (30.0, 33.0), "tetragonal": (56.0, 33.6)},
    }
    rows = []
    n_atoms = 12
    for protocol, phases in relaxed.items():
        for source in ("dft", "model") if protocol == "XC_A" else ("dft",):
            for phase, (offset, v0) in phases.items():
                def energy(volume: float, offset: float = offset, v0: float = v0) -> float:
                    return n_atoms * (-10.0 + offset / 1000.0 + 0.004 * (volume - v0) ** 2)
                label = "model" if source == "model" else protocol
                if not (protocol == "XC_B" and phase == "tetragonal"):
                    rows.append([source, label, "relaxed", phase, v0, energy(v0), n_atoms, 1])
                for volume in (32.0, 33.0, 34.0, 35.0, 36.0):
                    rows.append([source, label, "common_volume", phase, volume,
                                 energy(volume), n_atoms, 1])
    with open(folder / "phase_energies.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["source", "protocol", "geometry", "phase", "volume_A3_per_fu", "energy",
                         "n_atoms", "converged"])
        for row in rows:
            writer.writerow([*row[:4], f"{row[4]:.3f}", f"{row[5]:.8f}", *row[6:]])
    return {
        "kind": "phase_ordering", "system": "HfO2 (synthetic)",
        "table": "hfo2/phase_energies.csv", "energy_unit": "eV", "length_unit": "Ang",
        "reference_phase": "monoclinic",
        "phases": ["monoclinic", "polar_orthorhombic", "Pbcn", "tetragonal"],
        "model": {"id": "model", "dft_level": "XC_A"},
        "sensitivity": {"kind": "xc", "protocols": ["XC_B"]},
        "tolerances": {
            "phase_energy_difference": {"value": 3.0, "unit": "meV/atom",
                                        "rationale": "fixture threshold"},
            "reference_phase_energy_shift": {"value": 5.0, "unit": "meV/atom",
                                             "rationale": "fixture threshold"},
            "near_tie": {"value": 2.0, "unit": "meV/atom",
                         "rationale": "fixture resolution of a static energy difference"},
        },
    }


def _fapbi3(root: Path) -> dict[str, Any]:
    rng = np.random.default_rng(7)
    _, write = _ase()
    symbols = ["Pb", "I", "I", "I", "C", "N", "N", "H", "H", "H", "H", "H"]
    unit = np.array([[0, 0, 0], [3.15, 0, 0], [0, 3.15, 0], [0, 0, 3.15], [3.15, 3.15, 3.15],
                     [4.3, 3.15, 3.15], [2.0, 3.15, 3.15], [3.15, 4.2, 3.15], [5.0, 3.9, 3.15],
                     [5.0, 2.4, 3.15], [1.3, 3.9, 3.15], [1.3, 2.4, 3.15]], dtype=float)
    a = 6.3
    shifts = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)]) * a

    def labelled(positions: np.ndarray, names: list[str], cell: float, run: str, frame: int,
                 sigma: float, dft: np.ndarray | None = None,
                 error: np.ndarray | None = None) -> Any:
        dft = rng.normal(0, 0.4, positions.shape) if dft is None else dft
        error = rng.normal(0, sigma, positions.shape) if error is None else error
        return _frame(names, positions, [cell] * 3, {"source_run": run, "source_frame": frame},
                      {"REF_forces": dft, "MLIP_forces": dft + error})

    small, large = [], []
    keep = None
    for t in range(3):
        for step in range(4):
            positions = unit + rng.normal(0, 0.05, unit.shape)
            dft = rng.normal(0, 0.4, unit.shape)
            error = rng.normal(0, 0.03, unit.shape)
            small.append(labelled(positions, symbols, a, f"small_{t}", step, 0.03, dft, error))
            if keep is None:
                keep = (positions, dft, error)
    for t in range(3):
        for step in range(3):
            positions = np.concatenate([unit + s for s in shifts])
            positions = positions + rng.normal(0, 0.08, positions.shape)
            large.append(labelled(positions, symbols * 8, 2 * a, f"large_{t}", step, 0.045))
    positions, dft, error = keep  # exact tiling of the first small frame: a control only
    large.append(labelled(np.concatenate([positions + s for s in shifts]), symbols * 8, 2 * a,
                          "tiled_control", 0, 0.0, np.tile(dft, (8, 1)), np.tile(error, (8, 1))))
    folder = root / "fapbi3"
    folder.mkdir(parents=True)
    write(str(folder / "small.extxyz"), small, format="extxyz")
    write(str(folder / "large.extxyz"), large, format="extxyz")
    conditions = {"composition": "FAPbI3", "hydration": 0, "temperature_K": 300,
                  "defect_concentration": 0.0, "dft_settings": "synthetic functional A"}

    def side(name: str) -> dict[str, Any]:
        common = {"format": "extxyz", "path": f"fapbi3/{name}.extxyz", "force_unit": "eV/Ang",
                  "length_unit": "Ang", "campaign": "synthetic", "trajectory_key": "source_run",
                  "frame_key": "source_frame"}
        return {"reference": {**common, "forces_key": "REF_forces"},
                "predictions": {**common, "forces_key": "MLIP_forces"},
                "conditions": dict(conditions), "checkpoint": "synthetic-checkpoint"}

    return {
        "kind": "size_transfer", "system": "FAPbI3 (synthetic)",
        "checkpoint": {"id": "synthetic-checkpoint", "sha256": "0" * 64},
        "model": {"dft_level": "synthetic functional A"},
        "sets": {"small": side("small"), "large": side("large")},
        "statistics": {"min_trajectories": 3, "min_atoms": 10, "bootstrap_samples": 500,
                       "seed": 0},
        "tolerances": {
            "size_transfer_rmse_ratio": {"value": 1.25, "unit": "ratio",
                                         "rationale": "fixture threshold"},
            "tiling_force_consistency_max": {"value": 1.0, "unit": "meV/Ang",
                                             "rationale": "translational images must agree"},
        },
    }


def _nio(root: Path) -> dict[str, Any]:
    _, write = _ase()
    cell = [8.4, 8.4, 26.0]
    symbols: list[str] = []
    slab: list[list[float]] = []
    for layer, z in enumerate((10.0, 12.1, 14.2)):
        for ix in range(4):
            for iy in range(4):
                symbols.append("Ni" if (ix + iy + layer) % 2 == 0 else "O")
                slab.append([2.1 * ix, 2.1 * iy, z])
    top = 14.2
    surface_o = next(k for k, (s, p) in enumerate(zip(symbols, slab, strict=True))
                     if s == "O" and p[2] == top and p[1] == 0.0)
    nickel = [p for s, p in zip(symbols, slab, strict=True) if s == "Ni" and p[2] == top]
    water_site, anchor_site = np.array(nickel[1]), np.array(nickel[5])

    def trajectory(model: bool) -> list[Any]:
        frames = []
        for step in range(8):
            phase = np.sin(2 * np.pi * step / 8)
            extra_symbols = ["H"]  # proton on a surface O, crossing the y = 0 boundary
            extra = [np.array(slab[surface_o]) + [0.0, 0.25 * phase, 0.97]]
            tilt = 0.08 * phase + (0.05 if model else 0.0)
            oxygen = water_site + [0.0, 0.0, 2.2]
            extra_symbols += ["O", "H", "H"]
            extra += [oxygen, oxygen + [0.76, tilt, 0.59], oxygen + [-0.76, tilt, 0.59]]
            reach = 2.0 + (0.5 + 0.15 * phase if model else 0.05 * phase)
            if model and step == 0:
                reach = 2.05  # both sides start bound
            bound = anchor_site + [0.0, 0.0, reach]  # model: hovers inside the hysteresis band
            phosphorus = bound + [0.0, 0.0, 1.55]
            extra_symbols += ["O", "P", "O", "O", "C"]
            extra += [bound, phosphorus, phosphorus + [1.4, 0.0, 0.6],
                      phosphorus + [-1.4, 0.0, 0.6], phosphorus + [0.0, 0.0, 1.8]]
            positions = np.array(slab + [list(p) for p in extra]) % np.array(cell)
            frames.append(_frame(symbols + extra_symbols, positions, cell,
                                 {"source_frame": step}, {}))
        return frames

    folder = root / "nio"
    folder.mkdir(parents=True)
    write(str(folder / "aimd.extxyz"), trajectory(False), format="extxyz")
    write(str(folder / "model_md.extxyz"), trajectory(True), format="extxyz")
    conditions = {"coverage": "1 OH + 1 H2O + 1 phosphonate per 8 Ni", "spin": "AFM-II",
                  "U_eV": 4.6, "solvent": "explicit water, top face only"}

    def side(name: str) -> dict[str, Any]:
        return {"format": "extxyz", "path": f"nio/{name}.extxyz", "length_unit": "Ang",
                "campaign": "synthetic", "frame_key": "source_frame", "time_ordered": True,
                "frame_interval_fs": 10.0, "conditions": dict(conditions)}

    return {
        "kind": "interface_water", "system": "NiO/SAM (synthetic)",
        "model": {"dft_level": "synthetic PBE+U"},
        "trajectories": [{"id": "pair_0", "reference": side("aimd"), "model": side("model_md")}],
        "surface": {"axis": 2, "metal": "Ni", "lattice_anion": "O", "layer_tolerance": 0.6,
                    "metal_anion_cutoff": 2.5, "lattice_min_metal_neighbors": 2},
        "water": {"oh_cutoff": 1.25, "proton_sharing_margin": 0.2, "first_layer": [1.5, 3.5]},
        "hydroxyl": {"surface_band": 1.5},
        "phosphonate": {"species": "P", "p_o_cutoff": 1.90, "metal_o_on": 2.40,
                        "metal_o_off": 2.80},
        "statistics": {"min_trajectories": 3},
        "tolerances": {
            "water_orientation_cos_difference": {"value": 0.1, "unit": "cos",
                                                 "rationale": "fixture threshold"},
            "oh_occupancy_difference": {"value": 0.05, "unit": "fraction",
                                        "rationale": "fixture threshold"},
            "binding_persistence_difference": {"value": 0.1, "unit": "fraction",
                                               "rationale": "fixture threshold"},
        },
    }


def write_fixtures(root: str | Path) -> Path:
    """Write the four synthetic fixtures and their config; returns the config path."""
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise SafetyError(f"{root} is not empty; fixtures are written only to a new directory")
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "evidence": "synthetic",
        "description": "Deterministic fixtures for iface validate reference-physics. "
                       "Not campaign evidence.",
        "models": [{"id": "synthetic-checkpoint", "sha256": "0" * 64}],
        "checks": [_sin_tin(root), _hfo2(root), _fapbi3(root), _nio(root)],
    }
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False, width=100), encoding="utf-8")
    return path
