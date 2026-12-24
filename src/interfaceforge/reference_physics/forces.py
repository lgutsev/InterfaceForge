"""Force checks: motif-resolved held-out errors and small/large-cell transfer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import ConfigurationError, DependencyError
from .core import (
    CONTROL,
    FIDELITY,
    GEOMETRY,
    SENSITIVITY,
    CheckResult,
    Row,
    Tolerance,
    bootstrap_rmse_ci,
    compare_conditions,
    judge,
    load_tolerances,
    require,
    sparse_flags,
    untested,
)
from .frames import (
    Frame,
    apply_split_history,
    load_frames,
    match_frames,
    minimum_image,
)

MEV = 1000.0
FORCE_UNIT = "meV/Ang"


def _neighbors(frame: Frame, cutoff: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        from ase import Atoms
        from ase.neighborlist import neighbor_list
    except ImportError as exc:  # pragma: no cover
        raise DependencyError("motif analysis needs ASE: pip install 'interfaceforge[vasp]'") \
            from exc
    atoms = Atoms(symbols=list(frame.symbols), positions=frame.positions, cell=frame.cell,
                  pbc=frame.pbc)
    return neighbor_list("ijd", atoms, cutoff)


def _pair_cutoffs(raw: Mapping[str, Any] | None, where: str) -> dict[frozenset[str], float]:
    out = {}
    for name, value in (raw or {}).items():
        parts = str(name).split("-")
        if len(parts) != 2:
            raise ConfigurationError(f"{where}: pair cutoff {name!r} must look like 'N-Si'")
        out[frozenset(parts)] = float(value["cutoff"] if isinstance(value, Mapping) else value)
    return out


class Environment:
    """Periodic per-atom motif labels computed on the reference (DFT) geometry."""

    def __init__(self, spec: Mapping[str, Any] | None, where: str) -> None:
        spec = spec or {}
        self.enabled = bool(spec)
        region = spec.get("region") or {}
        self.sides = {str(k): {str(s) for s in v} for k, v in (region.get("sides") or {}).items()}
        if self.sides and len(self.sides) != 2:
            raise ConfigurationError(f"{where}: region.sides needs exactly two named sides")
        self.region_cutoff = float(region.get("cutoff", 0.0)) if self.sides else 0.0
        self.bonds = _pair_cutoffs((spec.get("coordination") or {}).get("pair_cutoffs"), where)
        short = spec.get("short_contacts") or {}
        self.short_name = str(short.get("name", "contact"))
        self.short_species = tuple(str(s) for s in short.get("species", ()))
        self.short_cutoff = float(short["cutoff"]) if short else 0.0
        self.short_deltas = [float(d) for d in short.get("sensitivity_deltas", [])]
        if short and (len(self.short_species) != 2 or not short.get("cutoff_rationale")):
            raise ConfigurationError(
                f"{where}: short_contacts needs two species, a cutoff and a cutoff_rationale"
            )
        reach = self.short_cutoff + max([abs(d) for d in self.short_deltas] + [0.0]) + 0.05
        self.radius = max([self.region_cutoff, reach if short else 0.0, *self.bonds.values(), 0.0])

    def label(self, frame: Frame) -> dict[str, Any]:
        n = frame.natoms
        symbols = frame.symbols
        region = np.full(n, "", dtype=object)
        cn = np.full(n, -1, dtype=int)
        d_short = np.full(n, np.inf)
        pairs: set[tuple[int, int]] = set()
        if not self.enabled or self.radius <= 0:
            return {"region": region, "cn": cn, "d_short": d_short, "pairs": pairs}
        i, j, d = _neighbors(frame, self.radius)
        si, sj = symbols[i], symbols[j]
        if self.sides:
            names = list(self.sides)
            near = {}
            for name in names:
                marker = np.isin(symbols, list(self.sides[name]))
                dist = np.where(marker, 0.0, np.inf)
                hit = np.isin(sj, list(self.sides[name])) & (d <= self.region_cutoff)
                np.minimum.at(dist, i[hit], d[hit])
                near[name] = dist
            present = [np.isin(symbols, list(self.sides[name])).any() for name in names]
            a, b = near[names[0]], near[names[1]]
            if not all(present):
                region[:] = "bulk"
            else:
                region[:] = "unassigned"
                region[np.isfinite(a) & ~np.isfinite(b)] = names[0]
                region[np.isfinite(b) & ~np.isfinite(a)] = names[1]
                region[np.isfinite(a) & np.isfinite(b)] = "interface"
        if self.bonds:
            cn[:] = 0
            bonded = np.zeros(len(d), dtype=bool)
            for pair, cutoff in self.bonds.items():
                kinds = sorted(pair)
                first, second = kinds[0], kinds[-1]
                same = ((si == first) & (sj == second)) | ((si == second) & (sj == first))
                bonded |= same & (d <= cutoff)
            np.add.at(cn, i[bonded], 1)
        if self.short_species:
            a, b = self.short_species
            hit = ((si == a) & (sj == b)) | ((si == b) & (sj == a))
            np.minimum.at(d_short, i[hit], d[hit])
            inside = hit & (d < self.short_cutoff) & (i < j)
            pairs = {(int(x), int(y)) for x, y in zip(i[inside], j[inside], strict=True)}
        return {"region": region, "cn": cn, "d_short": d_short, "pairs": pairs}


def build_table(
    pairs: Sequence[tuple[Frame, Frame]], environment: Environment | None = None
) -> dict[str, Any]:
    """One row per atom of every matched frame. Raw forces on constrained atoms are kept."""
    trajectories = sorted({ref.key[:2] for ref, _ in pairs})
    index = {name: k for k, name in enumerate(trajectories)}
    columns: dict[str, list[Any]] = {k: [] for k in (
        "traj", "frame", "atom", "species", "err", "ref", "mobile", "region", "cn", "d_short")}
    per_frame = []
    vectors = True
    mask_known = True
    for position, (ref, pred) in enumerate(pairs):
        n = ref.natoms
        if pred.forces is not None and ref.forces is not None:
            err = np.linalg.norm(pred.forces - ref.forces, axis=1)
        else:
            err = np.asarray(pred.error_norm, dtype=float)
            vectors = False
        labels = (environment or Environment(None, "")).label(ref)
        if ref.mobile is None:
            mask_known = False
        columns["traj"].append(np.full(n, index[ref.key[:2]]))
        columns["frame"].append(np.full(n, position))
        columns["atom"].append(np.arange(n))
        columns["species"].append(ref.symbols.astype(object))
        columns["err"].append(err)
        columns["ref"].append(np.linalg.norm(ref.forces, axis=1) if ref.forces is not None
                              else np.full(n, np.nan))
        columns["mobile"].append(ref.mobile if ref.mobile is not None else np.ones(n, bool))
        for name in ("region", "cn", "d_short"):
            columns[name].append(labels[name])
        per_frame.append({"key": ref.key, "flags": list(ref.flags), "pairs": labels["pairs"],
                          "cn": labels["cn"], "symbols": ref.symbols})
    table = {k: (np.concatenate(v) if v else np.array([])) for k, v in columns.items()}
    table.update(trajectories=trajectories, frames=per_frame, vectors=vectors,
                 mask_known=mask_known)
    return table


def group_masks(table: Mapping[str, Any], environment: Environment) -> dict[str, np.ndarray]:
    species = table["species"]
    masks = {"all": np.ones(len(species), dtype=bool)}
    for name in sorted(set(species.tolist())):
        masks[f"species={name}"] = species == name
    if environment.sides:
        for name in sorted(set(table["region"].tolist())):
            masks[f"region={name}"] = table["region"] == name
    if environment.bonds:
        for name in sorted(set(species.tolist())):
            for value in sorted(set(table["cn"][species == name].tolist())):
                masks[f"cn={name}:{value}"] = (species == name) & (table["cn"] == value)
    if environment.short_species:
        involved = np.isin(species, list(environment.short_species))
        short = table["d_short"] < environment.short_cutoff
        masks[f"short_{environment.short_name}=yes"] = involved & short
        masks[f"short_{environment.short_name}=no"] = involved & ~short
    return masks


def _counts(table: Mapping[str, Any], mask: np.ndarray) -> tuple[int, int, int]:
    return (len(np.unique(table["traj"][mask])), len(np.unique(table["frame"][mask])),
            int(mask.sum()))


def _rmse(err: np.ndarray) -> float:
    return float(np.sqrt((err ** 2).sum() / (3 * len(err))) * MEV)


def score_groups(
    result: CheckResult, table: Mapping[str, Any], masks: Mapping[str, np.ndarray], *,
    comparison: str, comparator: str, tolerances: Mapping[str, Tolerance], prefix: str,
    limits: Mapping[str, Any], observable: str = "forces", worst: int = 3,
    blocked: str | None = None, extra_flags: Sequence[str] = (),
) -> dict[str, dict[str, Any]]:
    """Component RMSE, 95th percentile and maximum vector error per group and subset."""
    summary: dict[str, dict[str, Any]] = {}
    n_frames_total = len(table["frames"])
    flag_names = sorted({f for frame in table["frames"] for f in frame["flags"]})
    frame_flags = {name: np.array([name in frame["flags"] for frame in table["frames"]])
                   for name in flag_names}
    pooled = _rmse(table["err"]) if len(table["err"]) else float("nan")
    subsets = [("all_atoms", np.ones(len(table["err"]), dtype=bool))]
    if table["mask_known"]:
        subsets.append(("mobile_only", table["mobile"].astype(bool)))
    for group, group_mask in masks.items():
        name = f"{observable}:{group}"
        for subset, subset_mask in subsets:
            mask = group_mask & subset_mask
            n_traj, n_frames, n_atoms = _counts(table, mask)
            if n_atoms == 0:
                continue
            err = table["err"][mask]
            flags = sparse_flags(n_traj, n_atoms, limits) + list(extra_flags)
            used = np.unique(table["frame"][mask]).astype(int)
            for flag, values in frame_flags.items():
                if values[used].any():
                    flags.append(f"{flag}:{int(values[used].sum())}/{len(used)}")
            if not table["vectors"]:
                flags.append("from_error_norms")
            top = int(np.argmax(err))
            where = np.flatnonzero(mask)[top]
            key = table["frames"][int(table["frame"][where])]["key"]
            sums = np.bincount(table["traj"][mask].astype(int), weights=err ** 2,
                               minlength=len(table["trajectories"]))
            count = 3 * np.bincount(table["traj"][mask].astype(int),
                                    minlength=len(table["trajectories"]))
            ci = bootstrap_rmse_ci(sums, count, samples=int(limits.get("bootstrap_samples", 2000)),
                                   seed=int(limits.get("seed", 0)))
            rmse = _rmse(err)
            common = dict(system=result.system, check=result.check, comparison=comparison,
                          observable=name, unit=FORCE_UNIT, group=group, subset=subset,
                          comparator=comparator, n_trajectories=n_traj, n_frames=n_frames,
                          n_atoms=n_atoms)
            ratio = rmse / pooled if pooled > 0 else float("nan")
            rows = [
                Row(metric="force_component_rmse", value=rmse, flags=list(flags),
                    ci_low=ci[0] * MEV if ci else None, ci_high=ci[1] * MEV if ci else None,
                    uncertainty="trajectory bootstrap 95%" if ci else "",
                    detail=f"ratio_to_pooled={ratio:.3f}", **common),
                Row(metric="force_error_p95", value=float(np.percentile(err, 95) * MEV),
                    flags=list(flags), **common),
                Row(metric="force_error_max", value=float(err[top] * MEV), flags=list(flags),
                    detail=f"trajectory={key[1]} source_frame={key[2]} "
                           f"atom={int(table['atom'][where])} "
                           f"species={table['species'][where]}", **common),
            ]
            for row in rows:
                specific = f"{prefix}{row.metric}@{group}"
                judge(row, tolerances, specific if specific in tolerances
                      else f"{prefix}{row.metric}", blocked=blocked)
                result.rows.append(row)
            if subset == "all_atoms":
                summary[group] = {"rmse": rmse, "ci": ci and (ci[0] * MEV, ci[1] * MEV),
                                  "status": rows[0].status, "n_atoms": n_atoms,
                                  "n_frames": n_frames, "n_trajectories": n_traj,
                                  "sparse": any(f.startswith("sparse") for f in flags),
                                  "ratio": ratio, "p95": rows[1].value, "max": rows[2].value}
                order = np.argsort(err)[::-1][:worst]
                for rank, pick in enumerate(order, start=1):
                    at = np.flatnonzero(mask)[pick]
                    frame_key = table["frames"][int(table["frame"][at])]["key"]
                    context = []
                    if table["region"][at]:
                        context.append(f"region={table['region'][at]}")
                    if table["cn"][at] >= 0:
                        context.append(f"cn={int(table['cn'][at])}")
                    if np.isfinite(table["d_short"][at]):
                        context.append(f"nearest_contact_A={table['d_short'][at]:.3f}")
                    context.append(f"mobile={bool(table['mobile'][at])}")
                    result.worst.append({
                        "system": result.system, "check": result.check,
                        "comparison": comparison, "subset": subset, "group": group,
                        "rank": rank, "campaign": frame_key[0], "trajectory": frame_key[1],
                        "source_frame": frame_key[2], "atom_index": int(table["atom"][at]),
                        "species": table["species"][at],
                        "error_meV_per_Ang": float(f"{table['err'][at] * MEV:.6g}"),
                        "reference_force_meV_per_Ang": (
                            float(f"{table['ref'][at] * MEV:.6g}")
                            if np.isfinite(table["ref"][at]) else ""),
                        "context": " ".join(context),
                    })
    if not table["mask_known"]:
        result.rows.append(untested(
            result.system, result.check, comparison, f"{observable}:all",
            "no mobile mask in the reference frames; mobile-only metrics not computed",
            subset="mobile_only", comparator=comparator))
    result.counts.setdefault(comparison, {"trajectories": len(table["trajectories"]),
                                         "frames": n_frames_total,
                                         "atoms": int(len(table["err"]))})
    return summary


def _cutoff_sensitivity(result: CheckResult, table: Mapping[str, Any],
                        environment: Environment) -> None:
    if not environment.short_species:
        return
    involved = np.isin(table["species"], list(environment.short_species))
    base = involved & (table["d_short"] < environment.short_cutoff)
    name = f"short_{environment.short_name}"
    for delta in [0.0, *environment.short_deltas]:
        cutoff = environment.short_cutoff + delta
        members = involved & (table["d_short"] < cutoff)
        n_traj, n_frames, n_atoms = _counts(table, members)
        result.rows.append(Row(
            result.system, result.check, GEOMETRY, f"{name}_cutoff_sensitivity",
            "force_component_rmse", _rmse(table["err"][members]) if n_atoms else None,
            FORCE_UNIT, group=f"cutoff={cutoff:.3f}A", n_trajectories=n_traj, n_frames=n_frames,
            n_atoms=n_atoms,
            detail=f"membership changes for {int((members != base).sum())} atom-frames "
                   f"relative to {environment.short_cutoff:.3f} A"))
    if environment.short_deltas:
        width = max(abs(d) for d in environment.short_deltas)
        near = involved & (np.abs(table["d_short"] - environment.short_cutoff) <= width)
        result.rows.append(Row(
            result.system, result.check, GEOMETRY, f"{name}_cutoff_sensitivity",
            "atom_frames_within_band_of_cutoff", float(near.sum()), "count",
            group=f"band=+/-{width:.3f}A", n_atoms=int(near.sum()),
            detail="contacts whose assignment depends on the cutoff; treat as ambiguous"))
    short = table["d_short"][base]
    if len(short):
        result.rows.append(Row(
            result.system, result.check, GEOMETRY, f"{name}_reference_geometry",
            "shortest_contact_in_reference_geometry", float(short.min()), "Ang",
            n_atoms=int(base.sum()),
            detail="contacts are measured on the DFT frames themselves, so they exist in the "
                   "reference trajectory and are not produced by the model"))


def _persistence(result: CheckResult, table: Mapping[str, Any], environment: Environment,
                 spec: Mapping[str, Any] | None) -> None:
    """Pair and coordination persistence along time-ordered reference MD only."""
    name = f"short_{environment.short_name}_persistence"
    spec = spec or {}
    if not (environment.short_species or environment.bonds):
        return
    if not spec.get("enabled"):
        for observable in (name, "coordination_persistence"):
            result.rows.append(untested(
                result.system, result.check, GEOMETRY, observable,
                "frames are not declared time-ordered MD; static points cannot establish "
                "stability"))
        return
    minimum = int(spec.get("min_frames", 5))
    by_traj: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for frame in table["frames"]:
        by_traj.setdefault(frame["key"][:2], []).append(frame)
    fractions, always, constant, total_atoms, used = [], 0, 0, 0, 0
    spans = []
    for frames in by_traj.values():
        frames = sorted(frames, key=lambda f: f["key"][2])
        if len(frames) < minimum or len({tuple(f["symbols"]) for f in frames}) != 1:
            continue
        used += 1
        spans.append(frames[-1]["key"][2] - frames[0]["key"][2])
        seen: dict[tuple[int, int], int] = {}
        for frame in frames:
            for pair in frame["pairs"]:
                seen[pair] = seen.get(pair, 0) + 1
        fractions += [count / len(frames) for count in seen.values()]
        always += sum(1 for count in seen.values() if count == len(frames))
        cn = np.stack([f["cn"] for f in frames])
        constant += int((cn == cn[0]).all(axis=0).sum())
        total_atoms += cn.shape[1]
    interval = spec.get("frame_interval_fs")
    window = (f"sampled window: median span {float(np.median(spans)):.0f} source frames"
              + (f" x {interval} fs" if interval else "")) if spans else "no usable trajectory"
    note = ("persistence within the sampled DFT MD window only; this is not a stability claim "
            "beyond that window. ")
    if used == 0:
        for observable in (name, "coordination_persistence"):
            result.rows.append(untested(
                result.system, result.check, GEOMETRY, observable,
                f"no trajectory has >= {minimum} time-ordered frames with constant atom order"))
        return
    if environment.short_species:
        result.rows.append(Row(
            result.system, result.check, GEOMETRY, name, "pair_present_fraction_median",
            float(np.median(fractions)) if fractions else None, "fraction",
            n_trajectories=used, n_atoms=len(fractions),
            detail=note + f"{len(fractions)} distinct pairs, {always} present in every "
                          f"sampled frame; {window}"))
    if environment.bonds:
        result.rows.append(Row(
            result.system, result.check, GEOMETRY, "coordination_persistence",
            "atoms_with_constant_coordination", constant / total_atoms, "fraction",
            n_trajectories=used, n_atoms=total_atoms, detail=note + window))
    result.rows.append(untested(
        result.system, result.check, FIDELITY, "coordination_persistence",
        "needs time-ordered model MD started from the same configurations; only reference "
        "trajectories were supplied", comparator="model MD"))


def _load_pairs(
    spec: Mapping[str, Any], roots: Mapping[str, str], base: Path, result: CheckResult,
    where: str,
) -> tuple[list[Frame], list[tuple[Frame, Frame]]]:
    references = load_frames(require(spec, "reference", where), roots, base, "reference",
                             result, f"{where}.reference")
    predictions = load_frames(require(spec, "predictions", where), roots, base, "prediction",
                              result, f"{where}.predictions")
    matching = spec.get("matching") or {}
    pairs = match_frames(
        references, predictions, result,
        position_tolerance=float(matching.get("position_tolerance", 1e-4)),
        cell_tolerance=float(matching.get("cell_tolerance", 1e-4)),
        require_converged=bool(matching.get("require_converged", False)))
    pairs = apply_split_history(pairs, spec.get("split_history"), roots, base, result,
                                f"{where}.split_history")
    return references, pairs


def _sensitivity(
    spec: Mapping[str, Any], references: Sequence[Frame], roots: Mapping[str, str], base: Path,
    result: CheckResult, where: str,
) -> tuple[list[tuple[Frame, Frame]], str] | None:
    second = spec.get("sensitivity_reference")
    if not second:
        return None
    label = f"{require(second, 'kind', where)}: {require(second, 'label', where)}"
    alternates = load_frames(second, roots, base, "sensitivity_reference", result,
                             f"{where}.sensitivity_reference")
    matching = spec.get("matching") or {}
    pairs = match_frames(
        references, alternates, result, role="sensitivity_reference",
        position_tolerance=float(matching.get("position_tolerance", 1e-4)),
        cell_tolerance=float(matching.get("cell_tolerance", 1e-4)))
    return pairs, label


def run_motif_forces(
    spec: Mapping[str, Any], roots: Mapping[str, str], base: Path, where: str
) -> CheckResult:
    result = CheckResult(str(require(spec, "system", where)), "motif_forces")
    tolerances = load_tolerances(spec.get("tolerances"), where)
    limits = dict(spec.get("statistics") or {})
    environment = Environment(spec.get("motifs"), where)
    references, pairs = _load_pairs(spec, roots, base, result, where)
    model = str((spec.get("model") or {}).get("dft_level", "its DFT level"))
    if not pairs:
        result.rows.append(untested(result.system, result.check, FIDELITY, "forces:all",
                                    "no frame survived matching", comparator=model))
        result.decide_all()
        return result
    table = build_table(pairs, environment)
    masks = group_masks(table, environment)
    summary = score_groups(result, table, masks, comparison=FIDELITY, comparator=model,
                           tolerances=tolerances, prefix="", limits=limits,
                           worst=int(spec.get("worst_per_group", 3)))
    if not table["vectors"]:
        result.notes.append(
            "Predictions are stored as per-atom error norms. Component RMSE is exact from norms "
            "(sqrt(sum |dF|^2 / 3N)); signed or per-direction errors are not available.")
    _cutoff_sensitivity(result, table, environment)
    _persistence(result, table, environment, spec.get("time_ordered"))

    second = _sensitivity(spec, references, roots, base, result, where)
    if second is None:
        for group in summary:
            result.rows.append(untested(
                result.system, result.check, SENSITIVITY, f"forces:{group}",
                "no second functional, volume protocol or independent measurement supplied "
                "for these geometries", group=group))
    else:
        alt_pairs, label = second
        if alt_pairs:
            alt_table = build_table(alt_pairs, environment)
            score_groups(result, alt_table, group_masks(alt_table, environment),
                         comparison=SENSITIVITY, comparator=label, tolerances=tolerances,
                         prefix="reference_", limits=limits, worst=0)
        missing = set(summary) - {r.group for r in result.rows if r.comparison == SENSITIVITY}
        for group in sorted(missing):
            result.rows.append(untested(
                result.system, result.check, SENSITIVITY, f"forces:{group}",
                "the second reference covers no frame of this group", group=group,
                comparator=label))

    supported = {g: s for g, s in summary.items() if g != "all" and not s["sparse"]}
    if supported:
        worst = max(supported, key=lambda g: supported[g]["rmse"])
        result.weakest = {"group": worst, **supported[worst],
                          "pooled_rmse": summary["all"]["rmse"]}
    result.plot = {"kind": "pooled_vs_motif", "groups": summary, "unit": FORCE_UNIT,
                   "tolerance": tolerances.get("force_component_rmse")}
    result.decide_all()
    return result


# ---------------------------------------------------------------- size transfer


def tiling(frame: Frame, tolerance: float = 1e-3, max_multiple: int = 6) -> tuple[int, int, int]:
    """Largest integer subdivision of each cell vector that maps the frame onto itself.

    ``(1, 1, 1)`` means no exact internal translation: the cell is not a tiled
    copy of a smaller one. Species-aware, minimum-image, O(N^2) in chunks.
    """
    counts = [int((frame.symbols == s).sum()) for s in np.unique(frame.symbols)]
    out = []
    for axis in range(3):
        best = 1
        if frame.pbc[axis]:
            for n in range(max_multiple, 1, -1):
                if any(c % n for c in counts):
                    continue
                if _maps_onto_itself(frame, frame.cell[axis] / n, tolerance) is not None:
                    best = n
                    break
        out.append(best)
    return tuple(out)  # type: ignore[return-value]


def _maps_onto_itself(frame: Frame, shift: np.ndarray, tolerance: float) -> np.ndarray | None:
    image = np.full(frame.natoms, -1, dtype=int)
    for species in np.unique(frame.symbols):
        idx = np.flatnonzero(frame.symbols == species)
        target = frame.positions[idx]
        for start in range(0, len(idx), 256):
            chunk = idx[start:start + 256]
            delta = minimum_image(
                (frame.positions[chunk] + shift)[:, None, :] - target[None, :, :],
                frame.cell, frame.pbc)
            dist = np.linalg.norm(delta, axis=2)
            nearest = dist.argmin(axis=1)
            if (dist[np.arange(len(chunk)), nearest] > tolerance).any():
                return None
            image[chunk] = idx[nearest]
    return image


def _species_rmse(table: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out = {}
    names = ["all", *sorted(set(table["species"].tolist()))] if len(table["err"]) else []
    for name in names:
        mask = np.ones(len(table["err"]), bool) if name == "all" else table["species"] == name
        ids = table["traj"][mask].astype(int)
        out[name] = {
            "rmse": _rmse(table["err"][mask]),
            "sums": np.bincount(ids, weights=table["err"][mask] ** 2,
                                minlength=len(table["trajectories"])),
            "count": 3 * np.bincount(ids, minlength=len(table["trajectories"])),
            "n": _counts(table, mask),
        }
    return out


def run_size_transfer(
    spec: Mapping[str, Any], roots: Mapping[str, str], base: Path, where: str
) -> CheckResult:
    result = CheckResult(str(require(spec, "system", where)), "size_transfer")
    tolerances = load_tolerances(spec.get("tolerances"), where)
    limits = dict(spec.get("statistics") or {})
    sets = require(spec, "sets", where)
    checkpoint = require(spec, "checkpoint", where)
    comparator = str((spec.get("model") or {}).get("dft_level", "its DFT level"))
    tables: dict[str, dict[str, Any]] = {}
    controls: list[tuple[Frame, Frame, tuple[int, int, int]]] = []
    conditions = {}
    for size in ("small", "large"):
        item = sets.get(size)
        if not item:
            tables[size] = build_table([])
            conditions[size] = {}
            result.counts[size] = {"frames": 0, "atoms_per_cell": [], "trajectories": 0}
            result.notes.append(f"No {size}-cell set configured: missing size coverage.")
            continue
        declared = item.get("checkpoint", checkpoint.get("id"))
        if declared != checkpoint.get("id"):
            raise ConfigurationError(
                f"{where}: set {size!r} was predicted with checkpoint {declared!r}, not the "
                f"fixed checkpoint {checkpoint.get('id')!r}; size transfer needs one checkpoint"
            )
        _, pairs = _load_pairs(item, roots, base, result, f"{where}.sets.{size}")
        independent = []
        for ref, pred in pairs:
            multiple = tiling(ref, float(spec.get("tiling_tolerance", 1e-3))) \
                if size == "large" else (1, 1, 1)
            if multiple != (1, 1, 1):
                controls.append((ref, pred, multiple))
                result.exclude("pair", ref.key, "tiled_supercell_control",
                               f"exact {multiple} tiling: a consistency control, not an "
                               "independently sampled large cell")
            else:
                independent.append((ref, pred))
        tables[size] = build_table(independent)
        conditions[size] = dict(item.get("conditions") or {})
        sizes = sorted({ref.natoms for ref, _ in pairs})
        result.counts[size] = {"frames": len(independent), "atoms_per_cell": sizes,
                               "trajectories": len(tables[size]["trajectories"])}
        result.rows.append(Row(
            result.system, result.check, GEOMETRY, "size_coverage", "independent_frames",
            float(len(independent)), "count", group=size, n_frames=len(independent),
            n_trajectories=len(tables[size]["trajectories"]),
            detail=f"atoms per cell: {sizes or 'none'}"))

    required = spec.get("required_conditions", [
        "composition", "hydration", "temperature_K", "defect_concentration", "dft_settings"])
    mismatched, unknown = compare_conditions(conditions["small"], conditions["large"], required)
    blocked = None
    if not len(tables["large"]["err"]):
        blocked = (f"no independently sampled large cells ({len(controls)} tiled control "
                   "frame(s) only); missing size coverage")
    elif not len(tables["small"]["err"]):
        blocked = "no small-cell frames survived matching; missing size coverage"
    elif mismatched:
        blocked = "sets are not on like conditions: " + "; ".join(mismatched)
    extra = [f"conditions_unknown:{key}" for key in unknown]

    small, large = _species_rmse(tables["small"]), _species_rmse(tables["large"])
    for species in sorted(set(small) | set(large)):
        name = f"size_transfer:{species}"
        s, big = small.get(species), large.get(species)
        for size, item in (("small", s), ("large", big)):
            if item:
                result.rows.append(Row(
                    result.system, result.check, GEOMETRY, name, f"force_component_rmse_{size}",
                    item["rmse"], FORCE_UNIT, group=species, n_trajectories=item["n"][0],
                    n_frames=item["n"][1], n_atoms=item["n"][2],
                    flags=sparse_flags(item["n"][0], item["n"][2], limits)))
        if not (s and big):
            reason = blocked or f"species {species} absent from one size class"
            for metric in ("large_minus_small", "large_over_small"):
                result.rows.append(untested(result.system, result.check, FIDELITY, name, reason,
                                            metric=metric, group=species, comparator=comparator))
            continue
        flags = sparse_flags(min(s["n"][0], big["n"][0]), min(s["n"][2], big["n"][2]), limits)
        flags += extra
        rng = np.random.default_rng(int(limits.get("seed", 0)))
        ci = None
        if (s["count"] > 0).sum() >= 2 and (big["count"] > 0).sum() >= 2:
            draws = []
            for _ in range(int(limits.get("bootstrap_samples", 2000))):
                a = rng.integers(0, len(s["count"]), len(s["count"]))
                b = rng.integers(0, len(big["count"]), len(big["count"]))
                if s["count"][a].sum() and big["count"][b].sum():
                    draws.append(
                        np.sqrt(big["sums"][b].sum() / big["count"][b].sum())
                        - np.sqrt(s["sums"][a].sum() / s["count"][a].sum()))
            ci = tuple(float(x) * MEV for x in np.percentile(draws, [2.5, 97.5]))
        common = dict(system=result.system, check=result.check, comparison=FIDELITY,
                      observable=name, group=species, comparator=comparator,
                      n_trajectories=s["n"][0] + big["n"][0], n_frames=s["n"][1] + big["n"][1],
                      n_atoms=s["n"][2] + big["n"][2])
        difference = Row(metric="large_minus_small", value=big["rmse"] - s["rmse"],
                         unit=FORCE_UNIT, flags=list(flags), ci_low=ci[0] if ci else None,
                         ci_high=ci[1] if ci else None,
                         uncertainty="trajectory bootstrap 95%" if ci else "", **common)
        judge(difference, tolerances, "size_transfer_rmse_difference", absolute=False,
              blocked=blocked)
        ratio = Row(metric="large_over_small",
                    value=big["rmse"] / s["rmse"] if s["rmse"] > 0 else None, unit="ratio",
                    flags=list(flags), **common)
        judge(ratio, tolerances, "size_transfer_rmse_ratio", absolute=False,
              blocked=blocked or (None if s["rmse"] > 0
                                  else "ratio undefined: small-cell RMSE is zero"))
        for row in (difference, ratio):
            if unknown and row.status == "pass":
                row.status = "measured"
                row.detail = "conditions not all recorded; no verdict"
            result.rows.append(row)
        result.rows.append(untested(
            result.system, result.check, SENSITIVITY, name,
            "no second DFT protocol supplied for the size classes", group=species))

    for ref, pred, multiple in controls:
        axis = int(np.argmax(multiple))
        image = _maps_onto_itself(ref, ref.cell[axis] / multiple[axis],
                                  float(spec.get("tiling_tolerance", 1e-3)))
        for label, forces in (("prediction", pred.forces), ("reference", ref.forces)):
            if forces is None or image is None:
                continue
            row = Row(result.system, result.check, CONTROL, "tiling_consistency",
                      f"{label}_max_image_force_difference",
                      float(np.linalg.norm(forces - forces[image], axis=1).max() * MEV),
                      FORCE_UNIT, group=f"{ref.key[1]}#{ref.key[2]}", n_frames=1,
                      n_atoms=ref.natoms, detail=f"exact tiling {multiple}")
            result.rows.append(judge(row, tolerances, "tiling_force_consistency_max"))
    result.notes.append(
        f"Fixed checkpoint: {checkpoint.get('id')} (sha256 {checkpoint.get('sha256', 'n/a')}).")
    if unknown:
        result.notes.append("Conditions not recorded on both sides: " + ", ".join(unknown))
    result.decide_all()
    return result
