"""Solvated-surface observables on matched trajectories (NiO/SAM and similar).

For each slab face separately: first-layer water orientation against the
outward surface normal, surface OH occupancy, and phosphonate binding-state
persistence. All distances are minimum-image, so a proton that crosses a
periodic boundary keeps its bond. Bond membership uses a two-threshold
(hysteresis) rule along time-ordered frames; the raw single-threshold count is
reported beside it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .core import (
    FIDELITY,
    GEOMETRY,
    SENSITIVITY,
    CheckResult,
    Row,
    compare_conditions,
    judge,
    load_tolerances,
    require,
    sparse_flags,
    untested,
)
from .frames import Frame, load_frames, minimum_image

FACES = ("top", "bottom")


def _distances(a: np.ndarray, b: np.ndarray, frame: Frame) -> np.ndarray:
    delta = minimum_image(a[:, None, :] - b[None, :, :], frame.cell, frame.pbc)
    return np.linalg.norm(delta, axis=2)


def _runs(series: np.ndarray) -> tuple[int, float]:
    """(transitions, mean run length in frames) of a 1-D state series."""
    if len(series) == 0:
        return 0, 0.0
    changes = int((series[1:] != series[:-1]).sum())
    return changes, len(series) / (changes + 1)


class _Slab:
    def __init__(self, frame: Frame, spec: Mapping[str, Any]) -> None:
        surface = spec["surface"]
        self.axis = int(surface.get("axis", 2))
        others = [k for k in range(3) if k != self.axis]
        normal = np.cross(frame.cell[others[0]], frame.cell[others[1]])
        self.normal = normal / np.linalg.norm(normal)
        if self.normal @ frame.cell[self.axis] < 0:
            self.normal = -self.normal
        self.period = float(self.normal @ frame.cell[self.axis])
        self.metal = frame.symbols == str(surface["metal"])
        self.tolerance = float(surface.get("layer_tolerance", 0.6))
        raw = np.sort((frame.positions[self.metal] @ self.normal) % self.period)
        gaps = np.diff(np.concatenate([raw, [raw[0] + self.period]]))
        widest = int(np.argmax(gaps))
        self.origin = (raw[widest] + gaps[widest] / 2) % self.period

    def heights(self, frame: Frame) -> np.ndarray:
        return (frame.positions @ self.normal - self.origin) % self.period

    def planes(self, heights: np.ndarray) -> tuple[float, float]:
        metal = heights[self.metal]
        top = metal[metal > metal.max() - self.tolerance].mean()
        bottom = metal[metal < metal.min() + self.tolerance].mean()
        return float(top), float(bottom)


def analyze_trajectory(frames: Sequence[Frame], spec: Mapping[str, Any]) -> dict[str, Any]:
    """Per-face time series statistics for one time-ordered trajectory."""
    frames = sorted(frames, key=lambda f: f.key[2])
    first = frames[0]
    surface, water, hydroxyl = spec["surface"], spec["water"], spec.get("hydroxyl") or {}
    phosphonate = spec.get("phosphonate") or {}
    slab = _Slab(first, spec)
    symbols = first.symbols
    anion = str(surface.get("lattice_anion", "O"))
    oxygens = np.flatnonzero(symbols == anion)
    hydrogens = np.flatnonzero(symbols == "H")
    metals = np.flatnonzero(slab.metal)
    m_o = float(surface.get("metal_anion_cutoff", 2.5))
    d0 = _distances(first.positions[oxygens], first.positions[metals], first)
    lattice = (d0 < m_o).sum(axis=1) >= int(surface.get("lattice_min_metal_neighbors", 2))
    centers = np.flatnonzero(symbols == str(phosphonate.get("species", "P")))
    of_p: list[np.ndarray] = []
    in_phosphonate = np.zeros(len(oxygens), dtype=bool)
    if len(centers):
        dp = _distances(first.positions[centers], first.positions[oxygens], first)
        for row in dp:
            mine = np.flatnonzero(row < float(phosphonate.get("p_o_cutoff", 1.9)))
            of_p.append(mine)
            in_phosphonate[mine] = True
    h0 = slab.heights(first)
    top0, bottom0 = slab.planes(h0)
    sites = {"top": int((np.abs(h0[metals] - top0) < slab.tolerance).sum()),
             "bottom": int((np.abs(h0[metals] - bottom0) < slab.tolerance).sum())}

    oh_cut = float(water.get("oh_cutoff", 1.25))
    margin = float(water.get("proton_sharing_margin", 0.2))
    low, high = (float(x) for x in water["first_layer"])
    on = float(phosphonate.get("metal_o_on", 2.3))
    off = float(phosphonate.get("metal_o_off", 2.7))
    band = float(hydroxyl.get("surface_band", 1.5))

    owner = np.full(len(hydrogens), -1)
    bound = np.zeros(len(oxygens), dtype=bool)
    cos = {face: [] for face in FACES}
    water_frames = {face: 0 for face in FACES}
    occupancy = {face: [] for face in FACES}
    raw_occupancy = {face: [] for face in FACES}
    protonated, protonated_raw, denticity = [], [], []
    ambiguous = 0
    for step, frame in enumerate(frames):
        heights = slab.heights(frame)
        top, bottom = slab.planes(heights)
        o_pos = frame.positions[oxygens]
        count = np.zeros(len(oxygens), dtype=int)
        count_raw = np.zeros(len(oxygens), dtype=int)
        if len(hydrogens) and len(oxygens):
            dist = _distances(frame.positions[hydrogens], o_pos, frame)
            order = np.argsort(dist, axis=1)
            nearest = order[:, 0]
            d1 = dist[np.arange(len(hydrogens)), nearest]
            if dist.shape[1] > 1:
                d2 = dist[np.arange(len(hydrogens)), order[:, 1]]
                ambiguous += int(((d2 - d1) < margin).sum())
            raw_owner = np.where(d1 < oh_cut, nearest, -1)
            if step == 0:
                owner = raw_owner.copy()
            else:
                held = np.where(owner >= 0, dist[np.arange(len(hydrogens)), np.maximum(owner, 0)],
                                np.inf)
                switch = (raw_owner != owner) & ((held - d1 > margin) | (held > oh_cut + margin))
                owner = np.where(switch, raw_owner, owner)
            np.add.at(count, owner[owner >= 0], 1)
            np.add.at(count_raw, raw_owner[raw_owner >= 0], 1)
        d_metal = _distances(o_pos, frame.positions[metals], frame).min(axis=1) \
            if len(metals) and len(oxygens) else np.full(len(oxygens), np.inf)
        bound = np.where(d_metal < on, True, np.where(d_metal > off, False, bound))
        o_height = heights[oxygens]
        above = {"top": o_height - top, "bottom": bottom - o_height}
        free = ~lattice & ~in_phosphonate
        for face, sign in (("top", 1.0), ("bottom", -1.0)):
            closest = above[face] > above["bottom" if face == "top" else "top"]
            layer = free & (count == 2) & (above[face] >= low) & (above[face] <= high)
            for k in np.flatnonzero(layer):
                hs = hydrogens[owner == k]
                arms = minimum_image(frame.positions[hs] - o_pos[k], frame.cell, frame.pbc)
                dipole = arms.mean(axis=0)
                cos[face].append(float(sign * (dipole @ slab.normal) / np.linalg.norm(dipole)))
            water_frames[face] += int(layer.any())
            for store, counts in ((occupancy, count), (raw_occupancy, count_raw)):
                lattice_oh = lattice & (counts >= 1) & (np.abs(above[face]) < band)
                terminal = free & (counts == 1) & (d_metal < off) & closest
                store[face].append((lattice_oh.sum() + terminal.sum()) / max(sites[face], 1))
        protonated.append(count >= 1)
        protonated_raw.append(count_raw >= 1)
        denticity.append([int(bound[mine].sum()) for mine in of_p])

    protonated_arr = np.array(protonated)
    raw_arr = np.array(protonated_raw)
    site_runs = [_runs(protonated_arr[:, k]) for k in range(protonated_arr.shape[1])] \
        if protonated_arr.size else []
    ever = [k for k in range(protonated_arr.shape[1]) if protonated_arr[:, k].any()] \
        if protonated_arr.size else []
    states = np.array(denticity, dtype=int).reshape(len(frames), len(of_p))
    binding = []
    for k in range(states.shape[1]):
        changes, dwell = _runs(states[:, k])
        binding.append({"initial": int(states[0, k]),
                        "persistence": float((states[:, k] == states[0, k]).mean()),
                        "transitions": changes, "dwell_frames": dwell})
    return {
        "frames": len(frames), "sites": sites,
        "cos": {f: (float(np.mean(v)) if v else None) for f, v in cos.items()},
        "water_samples": {f: len(v) for f, v in cos.items()},
        "water_frames": water_frames,
        "occupancy": {f: float(np.mean(v)) for f, v in occupancy.items()},
        "occupancy_raw": {f: float(np.mean(v)) for f, v in raw_occupancy.items()},
        "oh_transitions": int(sum(r[0] for r in site_runs)),
        "oh_transitions_raw": int(sum(_runs(raw_arr[:, k])[0] for k in range(raw_arr.shape[1])))
        if raw_arr.size else 0,
        "oh_dwell_frames": float(np.mean([site_runs[k][1] for k in ever])) if ever else None,
        "ambiguous_protons": ambiguous, "binding": binding,
        "persistence": float(np.mean([b["persistence"] for b in binding])) if binding else None,
        "waters_total": int((~lattice & ~in_phosphonate).sum()),
    }


def _difference_rows(
    result: CheckResult, pairs: Sequence[tuple[str, dict[str, Any], dict[str, Any], str | None]],
    *, comparison: str, comparator: str, prefix: str, tolerances: Mapping[str, Any],
    limits: Mapping[str, Any], side: str,
) -> None:
    """Mean ``other - reference`` difference over matched trajectory pairs, per face."""
    specs = [
        ("water_orientation", "mean_cos_theta_difference", "cos",
         f"{prefix}water_orientation_cos_difference", lambda s, f: s["cos"][f]),
        ("oh_occupancy", "occupancy_difference", "fraction",
         f"{prefix}oh_occupancy_difference", lambda s, f: s["occupancy"][f]),
    ]
    for observable, metric, unit, key, pick in specs:
        for face in FACES:
            values, blocked, frames = [], None, 0
            for name, ref, other, block in pairs:
                a, b = pick(ref, face), pick(other, face)
                if block:
                    blocked = block
                elif a is None or b is None:
                    dry = "reference" if a is None else side
                    blocked = (f"no first-layer water on the {face} face of the {dry} "
                               f"trajectory {name}; a dry slab cannot supply a water statistic")
                else:
                    values.append(b - a)
                    frames += ref["frames"] + other["frames"]
            row = Row(result.system, result.check, comparison, f"{observable}:{face}", metric,
                      float(np.mean(values)) if values and not blocked else None, unit,
                      group=face, comparator=comparator, n_trajectories=len(values),
                      n_frames=frames, flags=sparse_flags(len(values), 10**9, limits),
                      detail=(f"per-pair range {min(values):+.3f}..{max(values):+.3f}"
                              if len(values) > 1 else ""))
            result.rows.append(judge(row, tolerances, key, blocked=blocked))
    values, blocked, frames = [], None, 0
    for name, ref, other, block in pairs:
        if block:
            blocked = block
        elif ref["persistence"] is None or other["persistence"] is None:
            blocked = f"no phosphonate group found in trajectory {name}"
        else:
            values.append(other["persistence"] - ref["persistence"])
            frames += ref["frames"] + other["frames"]
    row = Row(result.system, result.check, comparison, "phosphonate_binding",
              "initial_state_persistence_difference",
              float(np.mean(values)) if values and not blocked else None, "fraction",
              comparator=comparator, n_trajectories=len(values), n_frames=frames,
              flags=sparse_flags(len(values), 10**9, limits))
    result.rows.append(judge(row, tolerances, f"{prefix}binding_persistence_difference",
                             blocked=blocked))


def run_interface_water(
    spec: Mapping[str, Any], roots: Mapping[str, str], base: Path, where: str
) -> CheckResult:
    result = CheckResult(str(require(spec, "system", where)), "interface_water")
    tolerances = load_tolerances(spec.get("tolerances"), where)
    limits = dict(spec.get("statistics") or {})
    for key in ("surface", "water"):
        require(spec, key, where)
    require(spec["water"], "first_layer", f"{where}.water")
    required = spec.get("required_conditions", ["coverage", "spin", "U_eV", "solvent"])
    fidelity, sensitivity = [], []
    level = str((spec.get("model") or {}).get("dft_level", "its DFT level"))
    for item in require(spec, "trajectories", where):
        name = str(require(item, "id", where))
        stats: dict[str, dict[str, Any] | None] = {}
        blocks: dict[str, str | None] = {}
        for role in ("reference", "model", "sensitivity"):
            source = item.get(role)
            if not source:
                stats[role] = None
                continue
            frames = load_frames({"trajectory": name, **source}, roots, base, role, result,
                                 f"{where}.{name}.{role}")
            blocks[role] = None
            if not source.get("time_ordered"):
                blocks[role] = (f"{role} frames of {name} are not declared time-ordered MD; "
                                "occupancy, dwell and persistence need a time series")
            if not frames:
                stats[role] = None
                continue
            stats[role] = analyze_trajectory(frames, spec)
            current = stats[role]
            interval = source.get("frame_interval_fs")
            for face in FACES:
                result.rows.append(Row(
                    result.system, result.check, GEOMETRY, f"water_orientation:{face}",
                    "mean_cos_theta", current["cos"][face], "cos", group=f"{name}/{role}/{face}",
                    n_trajectories=1, n_frames=current["frames"],
                    n_atoms=current["water_samples"][face],
                    status="measured" if current["cos"][face] is not None else "untested",
                    detail=f"{current['water_samples'][face]} water-frames in the first layer; "
                           f"{current['waters_total']} non-lattice O in the cell"))
                result.rows.append(Row(
                    result.system, result.check, GEOMETRY, f"oh_occupancy:{face}",
                    "occupancy", current["occupancy"][face], "fraction",
                    group=f"{name}/{role}/{face}", n_trajectories=1, n_frames=current["frames"],
                    detail=f"per {current['sites'][face]} surface metal sites; single-threshold "
                           f"value {current['occupancy_raw'][face]:.4f}"))
            dwell = current["oh_dwell_frames"]
            result.rows.append(Row(
                result.system, result.check, GEOMETRY, "oh_occupancy:dynamics",
                "mean_dwell", dwell * interval if dwell and interval else dwell,
                "fs" if interval else "frames", group=f"{name}/{role}",
                n_trajectories=1, n_frames=current["frames"],
                status="measured" if dwell is not None else "untested",
                detail=f"O-H transitions with hysteresis {current['oh_transitions']}, "
                       f"single threshold {current['oh_transitions_raw']}; proton-frames with "
                       f"two O within the sharing margin: {current['ambiguous_protons']}"))
            for k, state in enumerate(current["binding"]):
                result.rows.append(Row(
                    result.system, result.check, GEOMETRY, "phosphonate_binding",
                    "initial_state_persistence", state["persistence"], "fraction",
                    group=f"{name}/{role}/P{k}", n_trajectories=1, n_frames=current["frames"],
                    detail=f"initial denticity {state['initial']}, {state['transitions']} "
                           f"transitions, mean dwell {state['dwell_frames']:.1f} frames"))
        reference = stats.get("reference")
        for role, bucket in (("model", fidelity), ("sensitivity", sensitivity)):
            other = stats.get(role)
            if reference is None or other is None:
                continue
            mismatched, unknown = compare_conditions(
                (item.get("reference") or {}).get("conditions"),
                (item.get(role) or {}).get("conditions"), required)
            block = blocks.get("reference") or blocks.get(role)
            if mismatched:
                block = f"{name}: not on like conditions: " + "; ".join(mismatched)
            elif unknown:
                block = f"{name}: conditions not recorded on both sides: " + ", ".join(unknown)
            bucket.append((name, reference, other, block))
    names = [f"water_orientation:{f}" for f in FACES] + [f"oh_occupancy:{f}" for f in FACES] + [
        "phosphonate_binding"]
    for bucket, comparison, comparator, prefix, side, why in (
        (fidelity, FIDELITY, level, "", "model",
         "no matched model trajectory for any reference trajectory"),
        (sensitivity, SENSITIVITY, str((spec.get("sensitivity") or {}).get("label", "second "
                                                                              "protocol")),
         "reference_", "sensitivity",
         "no trajectory under a second functional, U value or independent measurement"),
    ):
        if bucket:
            _difference_rows(result, bucket, comparison=comparison, comparator=comparator,
                             prefix=prefix, tolerances=tolerances, limits=limits, side=side)
        else:
            for observable in names:
                result.rows.append(untested(result.system, result.check, comparison, observable,
                                            why, comparator=comparator))
    water, hydroxyl = spec["water"], spec.get("hydroxyl") or {}
    result.notes.append(
        "Water assignment: each H belongs to its nearest O (minimum image) within "
        f"{water.get('oh_cutoff', 1.25)} A and changes owner only when another O is closer by "
        f"more than {water.get('proton_sharing_margin', 0.2)} A (hysteresis); a water is a "
        "non-lattice, non-phosphonate O holding exactly two H. First layer: O between "
        f"{water['first_layer'][0]} and {water['first_layer'][1]} A outside the outermost metal "
        f"plane of each face. Lattice-OH band: {hydroxyl.get('surface_band', 1.5)} A. Faces are "
        "scored separately against their own outward normal.")
    result.counts["trajectory_pairs"] = len(fidelity)
    result.decide_all()
    return result
