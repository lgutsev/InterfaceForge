"""Finite-field MACE-Field single-point workflow: prepare → evaluate → compare → report.

* ``prepare`` is offline: it reads a profile and local structure files, builds
  frames (displaced, reversed-domain, replicated), the field grid, a task
  plan, a dry-run VASP reference plan, and reports missing resources.  It never
  fetches weights or launches jobs.
* ``evaluate`` runs in an isolated MACE-Field environment (the
  ``mace-field-torch`` distribution installs the ``mace`` namespace and must not
  share an environment with ``mace-torch``).  torch/ase/mace are imported lazily.
* ``compare`` and ``report`` need NumPy only (matplotlib optional for the figure).

Every evaluation resets the calculator before each field so a field-only change
cannot return a cached result (upstream ``check_state`` does not see
``calc.electric_field`` changes).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import sys
import time
import traceback
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import field_response as fr
from .errors import ConfigurationError, DependencyError, SafetyError

PROFILE_SCHEMA = "interfaceforge.mace_field_profile.v1"
PLAN_SCHEMA = "interfaceforge.mace_field_plan.v1"
SUPPORTED_MODEL_TYPES = {"MACEField"}

# --------------------------------------------------------------------------
# small IO helpers
# --------------------------------------------------------------------------


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _expand(value: str, base: Path) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if "$" in expanded:
        return Path(expanded)  # unresolved variable; reported as missing
    path = Path(expanded)
    return path if path.is_absolute() else (base / path)


def _ensure_empty(out: Path, force: bool) -> None:
    if out.exists() and any(out.iterdir()):
        if not force:
            raise SafetyError(f"Output directory is not empty: {out} (use --force to replace)")
        if out.resolve() in {Path.cwd().resolve(), Path.home().resolve()} or len(out.resolve().parts) < 3:
            raise SafetyError(f"Refusing to replace a broad directory: {out}")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)


def _hash_tree(root: Path, exclude: Sequence[str] = ("manifest.json",)) -> dict[str, dict[str, Any]]:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in exclude:
            rel = path.relative_to(root).as_posix()
            files[rel] = {"sha256": fr.sha256_file(path), "bytes": path.stat().st_size}
    return files


# --------------------------------------------------------------------------
# prepare
# --------------------------------------------------------------------------


def load_profile(path: Path) -> dict[str, Any]:
    profile = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict) or profile.get("schema") != PROFILE_SCHEMA:
        raise ConfigurationError(f"{path}: expected schema {PROFILE_SCHEMA}")
    for key in ("models", "systems", "fields_V_per_A"):
        if key not in profile:
            raise ConfigurationError(f"{path}: missing '{key}'")
    for name, model in profile["models"].items():
        if model.get("model_type", "MACEField") not in SUPPORTED_MODEL_TYPES:
            raise ConfigurationError(
                f"Model {name}: only MACE-Field checkpoints are accepted (ordinary MACE weights cannot be "
                "used for field calculations, including zero-field controls)")
        if model.get("emulate_field_with_fixed_charges"):
            raise ConfigurationError("Fixed-charge force emulation of a missing field coupling is not allowed")
    ids = [s["id"] for s in profile["systems"]]
    if len(ids) != len(set(ids)):
        raise ConfigurationError("System ids must be unique")
    return profile


def _symmetry_axis(frame: fr.Frame, symprec: float) -> dict[str, Any]:
    try:
        import spglib  # optional
    except ModuleNotFoundError:
        return {"status": "not_checked", "reason": "spglib not installed"}
    numbers = {s: i + 1 for i, s in enumerate(sorted(set(frame.species)))}
    cell = (frame.cell, frame.fractional(), [numbers[s] for s in frame.species])
    data = spglib.get_symmetry_dataset(cell, symprec=symprec)
    if data is None:
        return {"status": "failed", "reason": "spglib found no symmetry"}
    get = (lambda k: getattr(data, k)) if hasattr(data, "international") else (lambda k: data[k])
    axis = fr.polar_axis_from_rotations(get("rotations"), frame.cell)
    return {"status": "ok", "spacegroup": get("international"), "number": int(get("number")),
            "symprec": symprec, "polar_axis_cartesian": None if axis is None else axis.tolist()}


def build_frames(system: Mapping[str, Any], base: Path) -> tuple[list[fr.Frame], dict[str, Any]]:
    """Base frame and its derived frames for one system, with documented transforms."""
    source = _expand(system["structure"], base)
    data = json.loads(source.read_text(encoding="utf-8"))
    structure = data.get("structure", data)
    frame = fr.frame_from_structure_dict(system["id"], structure)
    frame.meta = {"system": system["id"], "phase": system.get("phase"), "role": "base",
                  "source": data.get("source", {}), "source_file": source.name,
                  "source_sha256": fr.sha256_file(source)}
    symmetry = _symmetry_axis(frame, float(system.get("symprec", 1e-3)))
    axis_spec = system.get("polar_axis", "auto")
    if axis_spec == "auto":
        if symmetry.get("status") != "ok":
            raise ConfigurationError(f"{system['id']}: polar_axis 'auto' needs spglib")
        axis = symmetry["polar_axis_cartesian"]
        if axis is None:
            raise ConfigurationError(f"{system['id']}: non-polar point group; give an explicit field axis")
        axis_source = f"symmetry-invariant direction of {symmetry['spacegroup']}"
    elif isinstance(axis_spec, str) and axis_spec in {"a", "b", "c"}:
        vec = frame.cell["abc".index(axis_spec)]
        axis = (vec / np.linalg.norm(vec)).tolist()
        axis_source = f"lattice vector {axis_spec} of the stored cell"
    else:
        vec = np.asarray(axis_spec, dtype=float)
        axis = (vec / np.linalg.norm(vec)).tolist()
        axis_source = "explicit Cartesian vector in profile"
    if symmetry.get("status") == "ok" and symmetry["polar_axis_cartesian"] is not None:
        if abs(abs(float(np.dot(axis, symmetry["polar_axis_cartesian"]))) - 1.0) > 1e-6:
            raise ConfigurationError(f"{system['id']}: field axis differs from the symmetry polar axis")
    frame.meta["field_axis"] = axis
    frame.meta["field_axis_source"] = axis_source
    frames = [frame]
    polar = symmetry.get("polar_axis_cartesian") is not None if symmetry.get("status") == "ok" else bool(
        system.get("polar", False))
    for spec in system.get("displacements", []):
        disp = fr.displace(frame, float(spec["amplitude_A"]), int(spec["seed"]))
        disp.meta["role"] = "displaced"
        frames.append(disp)
    if system.get("reversed_domain", polar):
        for parent in list(frames):
            inv = fr.invert_domain(parent)
            inv.meta["role"] = f"{parent.meta['role']}_reversed"
            inv.meta["domain_partner"] = parent.frame_id
            frames.append(inv)
    if system.get("replicate"):
        rep, parent_index = fr.replicate(frame, system["replicate"])
        rep.meta["role"] = "replicated"
        rep.meta["replica_of"] = frame.frame_id
        rep.meta["parent_index"] = parent_index.tolist()
        rep.meta["n_replicas"] = int(np.prod(system["replicate"]))
        frames.append(rep)
    info = {"system": system["id"], "phase": system.get("phase"), "symmetry": symmetry,
            "polar": polar, "field_axis": axis, "field_axis_source": axis_source,
            "source": data.get("source", {})}
    return frames, info


def _tasks_for(system: Mapping[str, Any], frames: Sequence[fr.Frame], magnitudes: Sequence[float]) -> list[dict]:
    axis = frames[0].meta["field_axis"]
    tasks = []
    full_grid = fr.field_grid(axis, magnitudes)
    extra = dict(system.get("extra_field_directions", {}))
    if system.get("cartesian_axes", False):
        extra.update({"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]})
    small = [min(magnitudes)]
    extra_grid = [g for g in fr.field_grid(axis, small, extra) if g["direction"] not in {"none", "polar"}]
    for frame in frames:
        grid = list(full_grid)
        if frame.meta["role"] == "base":
            grid += extra_grid
        for g in grid:
            tasks.append({"task_id": f"{frame.frame_id}|{g['label']}", "system": system["id"],
                          "model": system["model"], "frame_id": frame.frame_id,
                          "field_label": g["label"], "field_direction": g["direction"],
                          "field_magnitude_V_per_A": g["magnitude"], "field_V_per_A": g["vector"]})
    return tasks


def check_resources(profile: Mapping[str, Any], base: Path) -> dict[str, Any]:
    """Report local resources without fetching or importing heavy packages."""
    report: dict[str, Any] = {"models": {}, "environment": {}, "gpu_backend": {}}
    for name, model in profile["models"].items():
        path = _expand(model["path"], base)
        entry = {"path": str(path), "exists": path.is_file(), "expected_sha256": model.get("sha256")}
        if path.is_file():
            entry["sha256"] = fr.sha256_file(path)
            entry["sha256_matches"] = model.get("sha256") in (None, entry["sha256"])
            if not entry["sha256_matches"]:
                entry["problem"] = "checksum differs from profile; refuse to evaluate"
        else:
            entry["problem"] = ("missing; download the release asset yourself and verify its sha256 "
                                f"({model.get('release', {}).get('asset_url', 'see profile')})")
        report["models"][name] = entry
    env = profile.get("environment", {})
    py = env.get("python")
    if py:
        py_path = _expand(py, base)
        report["environment"]["python"] = {"path": str(py_path), "exists": py_path.is_file()}
    gpu = profile.get("gpu_backend", {})
    for key in ("lammps", "extracted_json"):
        if gpu.get(key):
            path = _expand(gpu[key], base)
            report["gpu_backend"][key] = {"path": str(path), "exists": path.exists()}
    if not gpu:
        report["gpu_backend"]["status"] = "not configured; GPU gates will be reported as not_run"
    report["missing"] = sorted(
        [f"model:{k}" for k, v in report["models"].items() if not v["exists"]]
        + [f"model_checksum:{k}" for k, v in report["models"].items() if v.get("sha256_matches") is False]
        + [f"environment:{k}" for k, v in report["environment"].items() if not v["exists"]]
        + [f"gpu_backend:{k}" for k, v in report["gpu_backend"].items() if isinstance(v, dict) and not v["exists"]])
    return report


def prepare(profile_path: Path, out: Path, force: bool = False) -> dict[str, Any]:
    profile = load_profile(profile_path)
    base = profile_path.parent
    _ensure_empty(out, force)
    magnitudes = [float(m) for m in profile["fields_V_per_A"]]
    frames_all: list[fr.Frame] = []
    systems, tasks = [], []
    for system in profile["systems"]:
        if system["model"] not in profile["models"]:
            raise ConfigurationError(f"{system['id']}: unknown model {system['model']}")
        frames, info = build_frames(system, base)
        model_species = set(profile["models"][system["model"]].get("species", []))
        if model_species and not set(frames[0].species) <= model_species:
            raise ConfigurationError(f"{system['id']}: species {set(frames[0].species)} not in model {model_species}")
        info["frames"] = [{"frame_id": f.frame_id, "role": f.meta["role"], "natoms": f.natoms,
                           "structure_hash": f.structure_hash(), "parent_hash": f.parent_hash,
                           "transform": f.meta.get("transform", "none")} for f in frames]
        systems.append(info)
        frames_all.extend(frames)
        tasks.extend(_tasks_for(system, frames, magnitudes))
    with (out / "frames.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for frame in frames_all:
            handle.write(json.dumps(frame.to_dict()) + "\n")
    resources = check_resources(profile, base)
    plan = {"schema": PLAN_SCHEMA, "profile": profile_path.name, "profile_sha256": fr.sha256_file(profile_path),
            "dtype": profile.get("dtype", "float64"), "models": profile["models"],
            "fields_V_per_A": magnitudes,
            "fields_MV_per_cm": [m * fr.V_PER_A_TO_MV_PER_CM for m in magnitudes],
            "checks": profile.get("checks", {}), "systems": systems, "tasks": tasks}
    _write_json(out / "plan.json", plan)
    _write_json(out / "resources.json", resources)
    shutil.copy2(profile_path, out / "profile.yaml")
    dft = vasp_reference_plan(profile, frames_all, systems, magnitudes)
    _write_json(out / "dft_plan" / "reference_jobs.json", dft)
    (out / "dft_plan" / "reference_jobs.md").write_text(render_dft_table(dft), encoding="utf-8")
    for job in dft["jobs"]:
        job_dir = out / "dft_plan" / "jobs" / job["job_id"]
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "INCAR").write_text(job["incar_text"], encoding="utf-8")
        (job_dir / "POSCAR").write_text(job["poscar_text"], encoding="utf-8")
    manifest = {"stage": "prepare", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "interfaceforge": _git_sha(), "dry_run": True, "files": _hash_tree(out),
                "n_frames": len(frames_all), "n_tasks": len(tasks), "missing_resources": resources["missing"]}
    _write_json(out / "manifest.json", manifest)
    return manifest


def _git_sha() -> str | None:
    head = Path(__file__).resolve().parents[2] / ".git"
    try:
        import subprocess

        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=head.parent, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance best effort
        return None


# --------------------------------------------------------------------------
# VASP reference plan (dry run)
# --------------------------------------------------------------------------

VASP_PROTOCOL = {
    "code": "VASP 6.x (verify EFIELD_PEAD sign/energy definition on the installed build)",
    "xc": "PBE (GGA = PE); matches OMat/MP PBE training data of MH-0",
    "paw": {"Hf": "Hf_pv", "O": "O", "Ba": "Ba_sv", "Ti": "Ti_sv"},
    "encut_eV": 600,
    "kspacing_per_A": 0.25,
    "ediff": 1e-8,
    "occupations": "ISMEAR = 0, SIGMA = 0.01 (insulator; reject frames with gap < 1 eV or partial occupancy)",
    "symmetry": "ISYM = 0 for finite-field and displaced frames",
    "formalism": "EFIELD_PEAD (PEAD finite homogeneous field, insulators only) with LCALCPOL Berry phase; "
                 "never the slab dipole-correction EFIELD/LDIPOL",
    "born_charges": "independent zero-field DFPT (LEPSILON = .TRUE., IBRION = 7/8) per phase",
}


def _incar(kind: str, field: Sequence[float] | None, ediff: float) -> str:
    lines = ["SYSTEM = interfaceforge mace-field reference (dry run; review before use)",
             "PREC = Accurate", f"ENCUT = {VASP_PROTOCOL['encut_eV']}", f"EDIFF = {ediff:.0E}",
             "ISMEAR = 0", "SIGMA = 0.01", "LREAL = .FALSE.", "ADDGRID = .TRUE.", "NELM = 200",
             f"KSPACING = {VASP_PROTOCOL['kspacing_per_A']}", "KGAMMA = .TRUE.", "LWAVE = .FALSE.",
             "LCHARG = .FALSE.", "GGA = PE"]
    if kind == "dfpt":
        lines += ["IBRION = 8", "LEPSILON = .TRUE.", "NSW = 1", "ISYM = 0"]
    elif kind == "relax":
        lines += ["IBRION = 2", "ISIF = 3", "NSW = 200", "EDIFFG = -1E-3", "LCALCPOL = .TRUE."]
    else:
        lines += ["IBRION = -1", "NSW = 0", "ISYM = 0", "LCALCPOL = .TRUE."]
        if field is not None and any(abs(x) > 0 for x in field):
            lines.append("EFIELD_PEAD = " + " ".join(f"{x:.9f}" for x in field)
                         + "   # eV/Å == V/Å x e; VERIFY SIGN with the sign-probe job first")
    return "\n".join(lines) + "\n"


def _poscar(frame: fr.Frame) -> str:
    order = sorted(set(frame.species), key=frame.species.index)
    index = [i for s in order for i, x in enumerate(frame.species) if x == s]
    lines = [f"{frame.frame_id} {frame.structure_hash()[:12]} (atoms regrouped by species: see manifest)",
             "1.0"] + ["  " + " ".join(f"{v:.10f}" for v in row) for row in frame.cell]
    lines += ["  " + " ".join(order), "  " + " ".join(str(frame.species.count(s)) for s in order), "Cartesian"]
    lines += ["  " + " ".join(f"{v:.10f}" for v in frame.positions[i]) for i in index]
    return "\n".join(lines) + "\n"


def vasp_reference_plan(profile: Mapping[str, Any], frames: Sequence[fr.Frame], systems: Sequence[Mapping],
                        magnitudes: Sequence[float]) -> dict[str, Any]:
    """Prioritised DFT job list with labels available/missing.  Nothing is submitted."""
    targets = set(profile.get("dft_reference", {}).get("systems", [s["system"] for s in systems]))
    by_id = {f.frame_id: f for f in frames}
    jobs: list[dict[str, Any]] = []

    def add(priority: int, purpose: str, frame: fr.Frame, field: Sequence[float] | None, kind: str = "field",
            ediff: float = 1e-8) -> None:
        field = None if field is None else fr.field_key(field)
        label = "E0" if field is None or not any(field) else "E" + "_".join(f"{x:+.4f}" for x in field)
        job_id = f"p{priority}_{frame.frame_id}_{kind}_{label}".replace("|", "_")
        order = sorted(set(frame.species), key=frame.species.index)
        index = [i for s in order for i, x in enumerate(frame.species) if x == s]
        field = None if field is None else list(fr.field_key(field))
        jobs.append({"job_id": job_id, "priority": priority, "purpose": purpose, "frame_id": frame.frame_id,
                     "structure_hash": frame.structure_hash(), "kind": kind,
                     "field_V_per_A": None if field is None else list(field),
                     "poscar_atom_order": index, "labels_expected": _labels(kind),
                     "labels_available": [], "status": "planned (dry run; not submitted)",
                     "incar_text": _incar(kind, field, ediff), "poscar_text": _poscar(frame)})

    small = min(magnitudes)
    for info in systems:
        if info["system"] not in targets:
            continue
        axis = np.asarray(info["field_axis"])
        rows = [by_id[f["frame_id"]] for f in info["frames"] if f["role"] != "replicated"]
        displaced = [f for f in rows if f.meta["role"] == "displaced"]
        reversed_ = [f for f in rows if f.meta["role"] == "displaced_reversed"]
        base = rows[0]
        first = displaced[0] if displaced else base
        polar = info["polar"]
        p1 = 1 if polar else 3
        if polar and not jobs:
            add(0, "sign probe: verify EFIELD_PEAD sign/units and energy definition", first, tuple(small * axis))
        for sign in (0.0, 1.0, -1.0):
            add(p1, "minimal budget: displaced frame, ±smallest field", first,
                None if sign == 0 else tuple(sign * small * axis))
        if polar and reversed_:
            for sign in (0.0, 1.0, -1.0):
                add(2, "reversed domain of displaced frame", reversed_[0],
                    None if sign == 0 else tuple(sign * small * axis))
        add(p1, "noise floor: tighter EDIFF repeat of zero-field frame", first, None, ediff=1e-9)
        for m in magnitudes:
            if m == small:
                continue
            for sign in (1.0, -1.0):
                add(4, "linearity: larger field", first, tuple(sign * m * axis))
        add(3, "zero-field DFPT Born charges", base, None, kind="dfpt")
        add(5, "phase ordering: consistent zero-field relaxation", base, None, kind="relax")
    jobs.sort(key=lambda j: (j["priority"], j["job_id"]))
    return {"schema": "interfaceforge.mace_field_dft_plan.v1", "dry_run": True, "protocol": VASP_PROTOCOL,
            "fields_MV_per_cm": [m * 100 for m in magnitudes], "jobs": jobs,
            "counts": {"total": len(jobs), "by_priority": _count(jobs, "priority"), "by_kind": _count(jobs, "kind")},
            "cost_basis": "Each 'field' job is one ISYM=0 SCF (12-atom HfO2, KSPACING 0.25 => ~6x6x6 k-points). "
                          "Time one zero-field job on the target machine and multiply; EFIELD_PEAD SCFs typically "
                          "need more electronic steps than zero field. DFPT and relaxation are separate costs.",
            "not_planned": ["defects", "electrodes", "metallic slabs", "mobile charges", "switching paths"]}


def _labels(kind: str) -> list[str]:
    return {"field": ["energy (electric enthalpy, definition to verify)", "forces", "stress",
                      "Berry-phase polarization (ionic+electronic, quantum)", "band gap"],
            "dfpt": ["Born effective charges", "epsilon_inf", "forces"],
            "relax": ["relaxed cell", "energy per formula unit", "polarization"]}[kind]


def _count(jobs: Sequence[Mapping], key: str) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for job in jobs:
        counts[str(job[key])] += 1
    return dict(sorted(counts.items()))


def render_dft_table(plan: Mapping[str, Any]) -> str:
    lines = ["# DFT reference plan (dry run; nothing submitted)", "",
             f"Protocol: {plan['protocol']['xc']}; ENCUT {plan['protocol']['encut_eV']} eV; "
             f"{plan['protocol']['formalism']}.", "",
             "| priority | frame | kind | field (V/Å) | purpose | labels available | labels missing |",
             "|---|---|---|---|---|---|---|"]
    for job in plan["jobs"]:
        field = "0" if not job["field_V_per_A"] else ", ".join(f"{x:+.4f}" for x in job["field_V_per_A"])
        lines.append(f"| {job['priority']} | {job['frame_id']} | {job['kind']} | {field} | {job['purpose']} | "
                     f"none | {'; '.join(job['labels_expected'])} |")
    lines += ["", f"Total jobs: {plan['counts']['total']} ({plan['counts']['by_kind']}).", "",
              plan["cost_basis"], ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# evaluate (torch backend; lazy)
# --------------------------------------------------------------------------


class TorchMaceField:
    """Lazy adapter around ``mace.calculators.MACECalculator`` for MACE-Field checkpoints.

    ``api="mace-field"`` targets mace-field-torch >= 1.1 (``model_type="MACEField"``,
    output ``polarization``).  ``api="legacy-v1.0"`` targets the mdi-group/mace-field
    ``v1.0`` tag (distribution name ``mace-torch`` 0.3.13; ``model_type="ScaleShiftFieldMACE"``,
    output ``polarisation``, stress not computed), which is what ``MACE-field-BaTiO3.model``
    was pickled with.  Each needs its own isolated environment.
    """

    backend = "mace-field-torch"

    def __init__(self, model_path: Path, *, head: str | None, dtype: str, device: str,
                 compute_becs: bool = False, api: str = "mace-field") -> None:
        try:
            import ase  # noqa: F401
            import mace
            import torch
            from mace.calculators import MACECalculator
        except ModuleNotFoundError as exc:
            raise DependencyError("evaluate needs an isolated environment with mace-field-torch, torch and ase "
                                  "(see docs/mace-field.md)") from exc
        dist = _distribution_versions(["mace-field-torch", "mace-torch", "torch", "e3nn", "ase", "numpy"])
        if dist.get("mace-torch") and dist.get("mace-field-torch"):
            raise DependencyError("Both mace-torch and mace-field-torch are installed; they share the 'mace' "
                                  "namespace. Use an isolated environment.")
        if api == "mace-field":
            if not dist.get("mace-field-torch"):
                raise DependencyError(f"The importable 'mace' ({mace.__file__}) is not mace-field-torch")
            model_type = "MACEField"
        elif api == "legacy-v1.0":
            import mace.modules.models as legacy_models

            if dist.get("mace-field-torch") or not hasattr(legacy_models, "ScaleShiftFieldMACE"):
                raise DependencyError("legacy-v1.0 needs the mdi-group/mace-field v1.0 checkout "
                                      "(defines ScaleShiftFieldMACE) in its own environment")
            model_type = "ScaleShiftFieldMACE"
            self.backend = "mace-field-legacy-v1.0"
        else:
            raise ConfigurationError(f"Unknown MACE-Field api {api!r}")
        self._torch = torch
        self.api = api
        self.model_path = Path(model_path)
        self.head = head
        self.dtype = dtype
        self.device = device
        self.stored_dtype = _stored_dtype(torch, self.model_path)
        kwargs: dict[str, Any] = {"model_paths": str(model_path), "device": device, "default_dtype": dtype,
                                  "model_type": model_type, "electric_field": [0.0, 0.0, 0.0]}
        if api == "mace-field":
            kwargs.update(compute_polarization=True, compute_becs=compute_becs, compute_polarizability=False)
        if head:
            kwargs["head"] = head
        self.calc = MACECalculator(**kwargs)
        self.versions = dist
        self.model_card = self._model_card()

    def _model_card(self) -> dict[str, Any]:
        model = self.calc.models[0]
        has_field = hasattr(model, "field_feats") and hasattr(model, "field_linear")
        if not has_field:
            raise SafetyError(f"{self.model_path} is not a MACE-Field model (no field coupling modules)")
        heads = list(getattr(model, "heads", []) or [])
        if self.head and heads and self.head not in heads:
            raise SafetyError(f"Head {self.head!r} not in model heads {heads}")
        if len(heads) > 1 and not self.head:
            raise SafetyError(f"Model has heads {heads}; select one explicitly")
        param_dtype = str(next(model.parameters()).dtype).replace("torch.", "")
        field_modules = [n for n, _ in model.named_children() if n.startswith("field_")]
        card = {
            "class": type(model).__name__,
            "api": self.api,
            "atomic_numbers": [int(z) for z in model.atomic_numbers.tolist()],
            "r_max": float(model.r_max),
            "num_interactions": int(model.num_interactions),
            "heads": heads,
            "selected_head": self.head or (heads[0] if heads else None),
            "stored_dtype": self.stored_dtype,
            "evaluation_dtype": param_dtype,
            "dtype_note": None if self.stored_dtype in (None, param_dtype) else
            f"checkpoint stored as {self.stored_dtype}; parameters cast to {param_dtype} for evaluation",
            "field_modules": field_modules,
            "n_field_couplings": len(getattr(model, "field_feats", [])),
            "field_coupling": "node_feats -= field_linear(field_feats(node_feats, E)) after each interaction "
                              "except the last (upstream)",
            "hidden_irreps": str(getattr(model.products[0].linear, "irreps_out", "unknown")),
        }
        card["symmetrix_precheck"] = symmetrix_precheck(card)
        return card

    def fresh(self) -> TorchMaceField:
        return TorchMaceField(self.model_path, head=self.head, dtype=self.dtype, device=self.device,
                              compute_becs=True, api=self.api)

    def evaluate(self, frame: fr.Frame, field: Sequence[float], *, reset: bool = True) -> dict[str, Any]:
        from ase import Atoms

        atoms = Atoms(frame.species, positions=frame.positions, cell=frame.cell, pbc=frame.pbc)
        atoms.info["electric_field"] = [float(x) for x in field]  # list: ndarray info is not change-tracked
        self.calc.electric_field = [float(x) for x in field]
        if reset:
            self.calc.reset()
        atoms.calc = self.calc
        energy = atoms.get_potential_energy()
        raw: dict[str, Any] = {"energy": energy, "forces": atoms.get_forces()}
        if "stress" in self.calc.results or self.api == "mace-field":
            raw["stress"] = atoms.get_stress(voigt=True)
        results = self.calc.results
        if "polarization" in results:
            raw["polarization"] = np.asarray(results["polarization"]).reshape(-1)[:3]
        elif "polarisation" in results:
            raw["polarization"] = np.asarray(results["polarisation"]).reshape(-1)[:3]
        for key in ("becs", "polarizability", "polarisability"):
            if key in results:
                raw[key] = np.asarray(results[key])
        return raw


def _stored_dtype(torch: Any, path: Path) -> str | None:
    try:
        model = torch.load(str(path), map_location="cpu", weights_only=False)
        return str(next(model.parameters()).dtype).replace("torch.", "")
    except Exception:  # noqa: BLE001 - provenance best effort
        return None


def symmetrix_precheck(card: Mapping[str, Any]) -> dict[str, Any]:
    """Mirror the Symmetrix extractor's documented layout constraints (extractor itself not run)."""
    problems = []
    if card.get("num_interactions") != 2:
        problems.append(f"num_interactions={card.get('num_interactions')} (fork needs 2 with coupling after layer 1)")
    if len(card.get("field_modules", [])) == 0:
        problems.append("no field coupling modules")
    return {"compatible_by_precheck": not problems, "problems": problems,
            "note": "precheck only; run symmetrix.extract_mace_field.extract_mace_field_data for the real test"}


def _distribution_versions(names: Sequence[str]) -> dict[str, str | None]:
    from importlib import metadata

    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _record_from_raw(frame: fr.Frame, task: Mapping, raw: Mapping, adapter: Any, model_entry: Mapping,
                     run_id: str) -> dict:
    model = {"name": task["model"], "sha256": model_entry["sha256"], "head": adapter.model_card["selected_head"],
             "file": Path(model_entry["path"]).name}
    body = {"energy": raw["energy"], "forces": raw["forces"], "stress": raw.get("stress")}
    if "polarization" in raw:
        body["polarization"] = raw["polarization"]
    if "dipole" in raw:
        body["dipole"] = raw["dipole"]
    missing = {} if body["stress"] is not None else {"stress": "backend does not compute stress (legacy API)"}
    record = fr.normalize_record(frame, task["field_V_per_A"], body, backend=adapter.backend, model=model,
                                 precision=adapter.dtype, run_id=run_id, missing=missing,
                                 extra={"task_id": task["task_id"], "field_label": task["field_label"],
                                        "field_direction": task["field_direction"],
                                        "field_magnitude_V_per_A": task["field_magnitude_V_per_A"],
                                        "role": frame.meta.get("role"), "system": task["system"],
                                        "becs": raw.get("becs")})
    record["raw"] = {k: fr._jsonable(v) for k, v in raw.items()}
    return record


def _diagnostics(adapter: TorchMaceField, frame: fr.Frame, axis: Sequence[float], checks: Mapping) -> dict:
    """Model-internal sign/units/caching checks on one frame (no reference data needed)."""

    def ev(pos, field):
        f = fr.Frame(frame.frame_id, frame.species, frame.cell, pos, frame.pbc)
        raw = adapter.evaluate(f, field)
        return {"energy": raw["energy"], "forces": raw["forces"], "dipole": np.asarray(raw["polarization"]) * f.volume}

    out: dict[str, Any] = {"frame_id": frame.frame_id}
    field0 = np.asarray(axis) * float(checks.get("fd_field_V_per_A", 0.001))
    steps = checks.get("fd_field_steps_V_per_A", [3e-2, 1e-2, 3e-3, 1e-3, 3e-4])
    out["fd_dipole"] = fr.fd_dipole_check(ev, frame.positions, field0, steps)
    atoms = checks.get("fd_atoms", [0, frame.natoms - 1])
    out["fd_forces"] = fr.fd_force_check(ev, frame.positions, field0, atoms,
                                         checks.get("fd_displacement_steps_A", [1e-2, 3e-3, 1e-3, 3e-4]))
    born = fr.born_charges_two_ways(ev, frame.positions, list(range(frame.natoms)))
    born["acoustic_sum_from_forces"] = fr.acoustic_sum_rule(born["Z_from_forces"]).tolist()
    raw0 = adapter.evaluate(frame, [0.0, 0.0, 0.0])
    if "becs" in raw0:
        becs = np.asarray(raw0["becs"]).reshape(-1, 3, 3)
        born["Z_calculator_becs"] = becs.tolist()
        born["calculator_vs_forces_max_abs_e"] = float(np.max(np.abs(becs - np.asarray(born["Z_from_forces"]))))
        born["calculator_vs_forces_max_abs_transposed_e"] = float(
            np.max(np.abs(becs.transpose(0, 2, 1) - np.asarray(born["Z_from_forces"]))))
    out["born_charges"] = born
    out["cache"] = cache_check(adapter, frame, np.asarray(axis) * float(checks.get("cache_field_V_per_A", 0.003)))
    return out


def cache_check(adapter: Any, frame: fr.Frame, field: Sequence[float]) -> dict[str, Any]:
    """Field-only change on the same structure, then back to zero; compare with fresh evaluations.

    Reports the upstream stale-cache hazard (no reset) and verifies the
    adapter's reset path returns field-dependent and reproducible results.
    """
    zero = [0.0, 0.0, 0.0]
    r0 = adapter.evaluate(frame, zero, reset=True)
    stale = adapter.evaluate(frame, field, reset=False)
    rf = adapter.evaluate(frame, field, reset=True)
    back = adapter.evaluate(frame, zero, reset=True)
    fresh = None
    if hasattr(adapter, "fresh"):
        fresh = adapter.fresh().evaluate(frame, field, reset=True)

    def fdiff(a, b):
        return float(np.max(np.abs(np.asarray(a["forces"]) - np.asarray(b["forces"]))))

    result = {
        "field_V_per_A": list(map(float, field)),
        "field_changes_forces_max_eV_per_A": fdiff(r0, rf),
        "no_reset_returns_stale_zero_field_result": fdiff(stale, r0) == 0.0 and fdiff(r0, rf) > 0,
        "return_to_zero_max_diff_eV_per_A": fdiff(back, r0),
        "return_to_zero_energy_diff_eV": abs(float(back["energy"]) - float(r0["energy"])),
    }
    if fresh is not None:
        result["fresh_calculator_max_diff_eV_per_A"] = fdiff(fresh, rf)
        result["fresh_calculator_energy_diff_eV"] = abs(float(fresh["energy"]) - float(rf["energy"]))
    result["adapter_reset_ok"] = (result["field_changes_forces_max_eV_per_A"] > 0
                                  and result["return_to_zero_max_diff_eV_per_A"] < 1e-10
                                  and result.get("fresh_calculator_max_diff_eV_per_A", 0.0) < 1e-10)
    return result


def evaluate(prep: Path, out: Path, model_name: str, *, device: str = "cpu", dtype: str | None = None,
             run_id: str | None = None, checks: bool = True, force: bool = False,
             adapter_factory: Any = None) -> dict[str, Any]:
    plan = json.loads((prep / "plan.json").read_text(encoding="utf-8"))
    frames = {f["frame_id"]: fr.Frame.from_dict(f) for f in _read_jsonl(prep / "frames.jsonl")}
    if model_name not in plan["models"]:
        raise ConfigurationError(f"Unknown model {model_name}; plan has {sorted(plan['models'])}")
    model_entry = dict(plan["models"][model_name])
    model_entry["path"] = str(_expand(model_entry["path"], prep))
    if not Path(model_entry["path"]).is_file():
        raise SafetyError(f"Model file missing: {model_entry['path']} (preparation never fetches weights)")
    digest = fr.sha256_file(model_entry["path"])
    if model_entry.get("sha256") and digest != model_entry["sha256"]:
        raise SafetyError(f"Model checksum mismatch for {model_name}: {digest}")
    model_entry["sha256"] = digest
    dtype = dtype or plan.get("dtype", "float64")
    run_id = run_id or f"{model_name}-{dtype}-{device}-{time.strftime('%Y%m%dT%H%M%S')}"
    _ensure_empty(out, force)
    partial = out / "records.partial.jsonl"
    factory = adapter_factory or (lambda: TorchMaceField(Path(model_entry["path"]), head=model_entry.get("head"),
                                                         dtype=dtype, device=device, compute_becs=True,
                                                         api=model_entry.get("api", "mace-field")))
    adapter = factory()
    if not hasattr(adapter, "fresh"):
        adapter.fresh = factory  # type: ignore[attr-defined]
    expected = set(model_entry.get("species", []))
    card = adapter.model_card
    if expected:
        from_model = {_SYMBOLS[z] for z in card["atomic_numbers"]}
        if not expected <= from_model:
            raise SafetyError(f"Model species {sorted(from_model)} lack profile species {sorted(expected)}")
    owner = model_entry.get("tasks_of") or model_name
    tasks = [dict(t, model=model_name) for t in plan["tasks"] if t["model"] == owner]
    if not tasks:
        raise ConfigurationError(f"No planned tasks for model {model_name}")
    t0 = time.perf_counter()
    diagnostics = []
    try:
        with partial.open("w", encoding="utf-8", newline="\n") as handle:
            for task in tasks:
                frame = frames[task["frame_id"]]
                raw = adapter.evaluate(frame, task["field_V_per_A"])
                handle.write(json.dumps(_record_from_raw(frame, task, raw, adapter, model_entry, run_id)) + "\n")
            handle.flush()
        if checks:
            for system in plan["systems"]:
                if any(t["system"] == system["system"] for t in tasks):
                    base = frames[system["frames"][0]["frame_id"]]
                    diag = _diagnostics(adapter, base, system["field_axis"], plan.get("checks", {}))
                    diag["system"] = system["system"]
                    diagnostics.append(diag)
    except BaseException as exc:
        quarantine = out / "quarantine"
        quarantine.mkdir(exist_ok=True)
        if partial.exists():
            partial.replace(quarantine / partial.name)
        _write_json(quarantine / "error.json", {"error": repr(exc), "traceback": traceback.format_exc()})
        raise
    partial.replace(out / "records.jsonl")
    if diagnostics:
        _write_json(out / "diagnostics.json", diagnostics)
    run = {"stage": "evaluate", "run_id": run_id, "model": model_name, "model_sha256": digest,
           "model_entry": model_entry, "model_card": card, "backend": adapter.backend, "dtype": dtype,
           "device": device, "n_records": len(tasks), "wall_seconds": time.perf_counter() - t0,
           "plan_sha256": fr.sha256_file(prep / "plan.json"),
           "frames_sha256": fr.sha256_file(prep / "frames.jsonl"),
           "environment": {"python": sys.version, "platform": platform.platform(),
                           "versions": getattr(adapter, "versions", {}), "threads": _threads()},
           "note": "timings include diagnostics and are not a benchmark"}
    _write_json(out / "run.json", run)
    _write_json(out / "manifest.json", {"stage": "evaluate", "files": _hash_tree(out)})
    return run


def _threads() -> dict[str, Any]:
    try:
        import torch

        return {"torch_threads": torch.get_num_threads()}
    except Exception:  # noqa: BLE001
        return {}


_SYMBOLS = ["X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar",
            "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
            "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe",
            "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
            "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra",
            "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db",
            "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"]


# --------------------------------------------------------------------------
# compare (NumPy only)
# --------------------------------------------------------------------------


def _by_frame_field(records: Sequence[Mapping]) -> dict[tuple[str, tuple], dict]:
    return {(r["frame_id"], fr.field_key(r["field_V_per_A"])): dict(r) for r in records}


def response_table(records: Sequence[Mapping], frames_meta: Mapping[str, Mapping]) -> list[dict[str, Any]]:
    """Field-odd forces and ΔP for every frame and every ± field pair in one run."""
    index = _by_frame_field(records)
    rows = []
    for rec in records:
        extra = rec.get("extra", {})
        mag = extra.get("field_magnitude_V_per_A", 0.0)
        if mag <= 0:
            continue
        e_plus = np.asarray(rec["field_V_per_A"])
        mag = float(np.linalg.norm(e_plus))  # actual stored vector, not the nominal label
        minus = index.get((rec["frame_id"], fr.field_key(-e_plus)))
        zero = index.get((rec["frame_id"], (0.0, 0.0, 0.0)))
        if minus is None or zero is None:
            continue
        unit = e_plus / np.linalg.norm(e_plus)
        f_odd = fr.field_odd_forces(rec["forces_eV_per_A"], minus["forces_eV_per_A"])
        f_even = 0.5 * (np.asarray(rec["forces_eV_per_A"]) + np.asarray(minus["forces_eV_per_A"])) - np.asarray(
            zero["forces_eV_per_A"])
        dp_plus, amb_p = fr.branch_difference(rec["polarization_e_per_A2"], zero["polarization_e_per_A2"], rec["cell"])
        dp_minus, amb_m = fr.branch_difference(minus["polarization_e_per_A2"], zero["polarization_e_per_A2"],
                                               rec["cell"])
        dg_odd = 0.5 * (rec["energy_eV"] - minus["energy_eV"])
        dipole_zero = np.asarray(zero["dipole_eA"])
        rows.append({
            "system": extra.get("system"), "frame_id": rec["frame_id"], "role": extra.get("role"),
            "phase": frames_meta.get(rec["frame_id"], {}).get("phase"),
            "direction": extra.get("field_direction"), "field_V_per_A": float(mag),
            "field_MV_per_cm": float(mag) * 100, "unit": unit.tolist(), "natoms": len(rec["species"]),
            "species": rec["species"],
            "forces_odd": f_odd, "forces_odd_slope_e": f_odd / mag, "forces_even_residual": f_even,
            "delta_p_plus_e_per_A2": dp_plus, "delta_p_minus_e_per_A2": dp_minus,
            "delta_p_odd_C_per_m2": fr.e_per_a2_to_c_per_m2(0.5 * (dp_plus - dp_minus)),
            "branch_ambiguous": amb_p or amb_m,
            "dG_odd_eV": dg_odd, "dG_odd_expected_eV": float(-mag * unit @ dipole_zero),
            "volume_A3": rec["volume_A3"], "record_plus": rec, "record_minus": minus, "record_zero": zero,
        })
    return rows


def self_consistency(rows: Sequence[Mapping], frames_meta: Mapping[str, Mapping]) -> dict[str, Any]:
    """Domain reversal, replication, linearity and non-axial superposition checks within one model."""
    by = {(r["frame_id"], r["direction"], round(r["field_V_per_A"], 9)): r for r in rows}
    checks: dict[str, list] = {"domain_reversal": [], "replication": [], "linearity": [], "superposition": [],
                               "even_residual": []}
    for (fid, direction, mag), row in by.items():
        meta = frames_meta.get(fid, {})
        partner = meta.get("domain_partner")
        if partner and (partner, direction, mag) in by:
            a = by[(partner, direction, mag)]
            # F_B(+E) = −F_A(−E)  ⇒ F_odd,B = F_odd,A ;  ΔP_B(+E) = −ΔP_A(−E)
            plus_b = np.asarray(row["record_plus"]["forces_eV_per_A"])
            minus_a = np.asarray(a["record_minus"]["forces_eV_per_A"])
            checks["domain_reversal"].append({
                "frame": fid, "partner": partner, "field_V_per_A": mag,
                "max_abs_F_B(+E)+F_A(-E)": float(np.max(np.abs(plus_b + minus_a))),
                "max_abs_dP_B(+E)+dP_A(-E)_e_per_A2": float(np.max(np.abs(
                    np.asarray(row["delta_p_plus_e_per_A2"]) + np.asarray(a["delta_p_minus_e_per_A2"])))),
                "energy_B(+E)-A(-E)_eV": float(row["record_plus"]["energy_eV"] - a["record_minus"]["energy_eV"]),
            })
        rep_of = meta.get("replica_of")
        if rep_of and (rep_of, direction, mag) in by:
            parent = by[(rep_of, direction, mag)]
            idx = np.asarray(meta["parent_index"])
            n = int(meta["n_replicas"])
            checks["replication"].append({
                "frame": fid, "parent": rep_of, "field_V_per_A": mag, "n_replicas": n,
                "max_abs_force_diff_eV_per_A": float(np.max(np.abs(
                    np.asarray(row["record_plus"]["forces_eV_per_A"])
                    - np.asarray(parent["record_plus"]["forces_eV_per_A"])[idx]))),
                "energy_per_replica_diff_eV": float(row["record_plus"]["energy_eV"] / n
                                                    - parent["record_plus"]["energy_eV"]),
                "max_abs_dP_diff_e_per_A2": float(np.max(np.abs(
                    np.asarray(row["delta_p_plus_e_per_A2"]) - np.asarray(parent["delta_p_plus_e_per_A2"])))),
                "dipole_ratio_dP": _ratio(row["delta_p_plus_e_per_A2"] * np.asarray(row["volume_A3"]),
                                          parent["delta_p_plus_e_per_A2"] * np.asarray(parent["volume_A3"])),
            })
        checks["even_residual"].append({"frame": fid, "direction": direction, "field_V_per_A": mag,
                                        "max_abs_even_force_eV_per_A": float(np.max(np.abs(
                                            row["forces_even_residual"]))),
                                        "max_abs_odd_force_eV_per_A": float(np.max(np.abs(row["forces_odd"])))})
    mags = sorted({k[2] for k in by})
    if len(mags) >= 2:
        lo, hi = mags[0], mags[-1]
        for (fid, direction, mag), row in by.items():
            if mag == lo and (fid, direction, hi) in by:
                s_lo, s_hi = row["forces_odd_slope_e"], by[(fid, direction, hi)]["forces_odd_slope_e"]
                checks["linearity"].append({"frame": fid, "direction": direction, "fields": [lo, hi],
                                            "max_abs_slope_diff_e": float(np.max(np.abs(s_lo - s_hi))),
                                            "max_abs_slope_e": float(np.max(np.abs(s_hi)))})
    for (fid, direction, mag), row in by.items():
        if direction in {"x", "y", "z", "polar"}:
            continue
        axes = [by.get((fid, a, mag)) for a in ("x", "y", "z")]
        if all(axes):
            unit = np.asarray(row["unit"])
            predicted = sum(unit[i] * axes[i]["forces_odd_slope_e"] for i in range(3))
            checks["superposition"].append({"frame": fid, "direction": direction, "field_V_per_A": mag,
                                            "max_abs_diff_e": float(np.max(np.abs(predicted
                                                                                  - row["forces_odd_slope_e"]))),
                                            "max_abs_slope_e": float(np.max(np.abs(row["forces_odd_slope_e"])))})
    return checks


def _ratio(a: Any, b: Any) -> float | None:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    nb = float(np.linalg.norm(b))
    return None if nb == 0 else float(np.linalg.norm(a) / nb)


def per_group_metrics(rows: Sequence[Mapping], reference_rows: Sequence[Mapping] | None = None,
                      noise: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Per phase/species/direction summaries of field-odd slopes (vs DFT when reference rows exist)."""
    noise = noise or {}
    ref_index = {(r["frame_id"], r["direction"], round(r["field_V_per_A"], 6)): r for r in reference_rows or []}
    out: dict[str, Any] = {}
    for row in rows:
        key = (row["frame_id"], row["direction"], round(row["field_V_per_A"], 6))
        ref = ref_index.get(key)
        phase = row.get("phase") or row.get("system")
        group = out.setdefault(f"{phase}|{row['direction']}|{row['field_V_per_A']:g}", {"per_species": {}})
        species = np.asarray(row["species"])
        for sp in sorted(set(row["species"])):
            mask = species == sp
            entry = {"model_max_abs_slope_e": float(np.max(np.abs(row["forces_odd_slope_e"][mask]))),
                     "model_rms_slope_e": float(np.sqrt(np.mean(row["forces_odd_slope_e"][mask] ** 2)))}
            if ref is not None:
                entry["vs_dft"] = fr.response_metrics(row["forces_odd"][mask], ref["forces_odd"][mask],
                                                      noise.get("force_eV_per_A", 0.0))
            group["per_species"].setdefault(sp, []).append({"frame_id": row["frame_id"], **entry})
        if ref is not None:
            group.setdefault("forces_odd", []).append(fr.response_metrics(
                row["forces_odd"], ref["forces_odd"], noise.get("force_eV_per_A", 0.0)))
            group.setdefault("delta_p", []).append(fr.response_metrics(
                row["delta_p_plus_e_per_A2"], ref["delta_p_plus_e_per_A2"], noise.get("polarization_e_per_A2", 0.0)))
        group.setdefault("model_delta_p_slope_C_per_m2_per_V_per_A", []).append(
            {"frame_id": row["frame_id"],
             "value": (np.asarray(row["delta_p_odd_C_per_m2"]) / row["field_V_per_A"]).tolist(),
             "branch_ambiguous": row["branch_ambiguous"]})
    return out


def _load_run(run: Path) -> tuple[list[dict], dict, list | None]:
    records = _read_jsonl(run / "records.jsonl")
    meta = json.loads((run / "run.json").read_text(encoding="utf-8")) if (run / "run.json").exists() else {}
    diag = json.loads((run / "diagnostics.json").read_text(encoding="utf-8")) if (run / "diagnostics.json").exists() \
        else None
    if (run / "quarantine").exists():
        raise SafetyError(f"{run} contains quarantined (incomplete) output; it cannot be compared")
    return records, meta, diag


def compare(prep: Path, runs: Sequence[Path], out: Path, *, reference: Path | None = None,
            parity_against: Path | None = None, force: bool = False) -> dict[str, Any]:
    plan = json.loads((prep / "plan.json").read_text(encoding="utf-8"))
    frames_meta = {}
    for f in _read_jsonl(prep / "frames.jsonl"):
        frames_meta[f["frame_id"]] = {**f["meta"], "phase": f["meta"].get("phase")}
    _ensure_empty(out, force)
    reference_rows = None
    noise: dict[str, float] = {}
    if reference is not None:
        ref_records = _read_jsonl(reference)
        reference_rows = response_table(ref_records, frames_meta)
        noise_path = reference.with_name("noise.json")
        if noise_path.exists():
            noise = json.loads(noise_path.read_text(encoding="utf-8"))
    results: dict[str, Any] = {"runs": {}, "gates": {}}
    csv_rows = []
    for run in runs:
        records, meta, diag = _load_run(run)
        owner = (plan["models"].get(meta.get("model"), {}) or {}).get("tasks_of") or meta.get("model")
        planned = {(t["frame_id"], fr.field_key(t["field_V_per_A"])) for t in plan["tasks"]
                   if t["model"] == (owner or t["model"])}
        got = {(r["frame_id"], fr.field_key(r["field_V_per_A"])) for r in records}
        if not got <= planned:
            raise SafetyError(f"{run}: records not in this plan (frame or field drift)")
        frames_hash = fr.sha256_file(prep / "frames.jsonl")
        if meta.get("frames_sha256") not in (None, frames_hash):
            raise SafetyError(f"{run}: evaluated against a different frames.jsonl than {prep}")
        rows = response_table(records, frames_meta)
        matched_ref = []
        if reference_rows is not None:
            pairs, unmatched = fr.match_records(
                [r["record_plus"] for r in reference_rows], [r["record_plus"] for r in rows])
            matched_ref = [r for r in reference_rows
                           if any(r["frame_id"] == p[0]["frame_id"] for p in pairs)]
        else:
            unmatched = []
        results["runs"][meta.get("run_id", run.name)] = {
            "model": meta.get("model"), "model_sha256": meta.get("model_sha256"),
            "head": (meta.get("model_card") or {}).get("selected_head"), "backend": meta.get("backend"),
            "dtype": meta.get("dtype"), "n_records": len(records), "missing_planned": len(planned - got),
            "self_consistency": self_consistency(rows, frames_meta),
            "metrics": per_group_metrics(rows, matched_ref or None, noise),
            "diagnostics": diag, "unmatched_reference": unmatched,
            "dft_status": "reference supplied" if reference_rows is not None else
            "pending: no DFT labels; results are model-only",
        }
        for row in rows:
            ref = next((r for r in (reference_rows or []) if r["frame_id"] == row["frame_id"]
                        and r["direction"] == row["direction"]
                        and abs(r["field_V_per_A"] - row["field_V_per_A"]) < 1e-9), None)
            for i, sp in enumerate(row["species"]):
                csv_rows.append({
                    "run_id": meta.get("run_id", run.name), "model": meta.get("model"), "system": row["system"],
                    "phase": row["phase"], "frame_id": row["frame_id"], "role": row["role"],
                    "direction": row["direction"], "field_V_per_A": row["field_V_per_A"], "atom": i, "species": sp,
                    "model_Fodd_x": row["forces_odd"][i][0], "model_Fodd_y": row["forces_odd"][i][1],
                    "model_Fodd_z": row["forces_odd"][i][2],
                    "dft_Fodd_x": None if ref is None else ref["forces_odd"][i][0],
                    "dft_Fodd_y": None if ref is None else ref["forces_odd"][i][1],
                    "dft_Fodd_z": None if ref is None else ref["forces_odd"][i][2],
                    "field_unit_x": row["unit"][0], "field_unit_y": row["unit"][1], "field_unit_z": row["unit"][2],
                    "model_dP_odd_C_per_m2": ";".join(f"{v:.6e}" for v in row["delta_p_odd_C_per_m2"]),
                    "branch_ambiguous": row["branch_ambiguous"],
                    "structure_hash": row["record_plus"]["structure_hash"],
                    "model_sha256": (row["record_plus"].get("model") or {}).get("sha256"),
                    "head": (row["record_plus"].get("model") or {}).get("head"),
                    "backend": row["record_plus"]["backend"], "precision": row["record_plus"]["precision"],
                })
    if parity_against is not None:
        ref_records, ref_meta, _ = _load_run(parity_against)
        cand_records = [r for run in runs for r in _load_run(run)[0]]
        pairs, unmatched = fr.match_records(ref_records, cand_records, require_same_model=True)
        results["gates"]["gpu_vs_torch"] = {**fr.engine_parity_gate(pairs), "unmatched": unmatched}
    else:
        results["gates"]["gpu_vs_torch"] = {"state": "not_run",
                                            "reason": "no second-backend run of the same checkpoint and head"}
    if reference_rows is None:
        results["gates"]["hfo2_response"] = {"state": "not_run", "reason": "DFT labels pending (dry-run plan only)"}
    else:
        per_phase = {}
        for run in results["runs"].values():
            for group, m in run["metrics"].items():
                phase = group.split("|")[0]
                if "forces_odd" in m:
                    per_phase.setdefault(phase, {})["forces_odd"] = _worst(m["forces_odd"])
                    per_phase[phase]["delta_p"] = _worst(m["delta_p"])
        results["gates"]["hfo2_response"] = fr.response_gate(per_phase)
    results["gates"]["switching_readiness"] = {"state": "not_run",
                                               "reason": "needs DFT phase ordering and a held-out reversal path"}
    _write_csv(out / "matched_frames.csv", csv_rows)
    _write_json(out / "metrics.json", results)
    _write_json(out / "manifest.json", {"stage": "compare", "runs": [str(r) for r in runs],
                                        "reference": None if reference is None else str(reference),
                                        "inputs": {str(r): _hash_tree(r) for r in runs},
                                        "files": _hash_tree(out)})
    return results


def _worst(metrics: Sequence[Mapping]) -> dict:
    resolved = [m for m in metrics if m["resolved_above_noise"]]
    if not resolved:
        return {**metrics[0], "resolved_above_noise": False}
    return max(resolved, key=lambda m: (not m["sign_agrees"], m["relative_norm_error"] or 0))


def _write_csv(path: Path, rows: Sequence[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def report(compare_dir: Path, out: Path, force: bool = False) -> dict[str, Any]:
    metrics = json.loads((compare_dir / "metrics.json").read_text(encoding="utf-8"))
    _ensure_empty(out, force)
    rows = list(csv.DictReader((compare_dir / "matched_frames.csv").open(encoding="utf-8")))
    figure = _figure(rows, out / "field_response.png")
    gates = metrics["gates"]
    lines = ["# MACE-Field finite-field report", "",
             "Model-only unless a DFT reference was supplied. A backend match is not physical validation.", "",
             "| gate | state | note |", "|---|---|---|"]
    for name, gate in gates.items():
        lines.append(f"| {name} | {gate['state']} | {gate.get('reason', '')} |")
    lines.append("")
    for run_id, run in metrics["runs"].items():
        lines += [f"## {run_id}", "", f"model {run['model']} head {run['head']} ({run['backend']}, {run['dtype']}); "
                  f"{run['dft_status']}", ""]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = {"stage": "report", "compare_manifest_sha256": fr.sha256_file(compare_dir / "manifest.json"),
                "figure": figure, "files": _hash_tree(out)}
    _write_json(out / "manifest.json", manifest)
    return manifest


SPECIES_STYLE = {  # reference categorical slots 1-4, fixed order; marker = secondary encoding
    "Ba": ("#257de0", "o"), "Ti": ("#f47230", "s"), "O": ("#00b894", "^"), "Hf": ("#f2a600", "D")}
EPS0 = 8.8541878128e-12


def _figure(rows: Sequence[Mapping], path: Path) -> str | None:
    """Two panels, one x category per (model head, phase), polar-axis fields on base/displaced frames.

    Left: per-atom field-odd force projected on the field, F_odd·ê/|E| (e, signed).
    Right: clamped-ion ε∞ = 1 + ê·ΔP_odd/(ε0|E|).  Both field magnitudes are drawn
    (filled 0.1 MV/cm, hollow 0.3 MV/cm) so linearity is visible.  DFT points are
    overlaid as black crosses when present; otherwise the title says MODEL ONLY.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        return None
    polar = [r for r in rows if r["direction"] == "polar" and r["role"] in {"base", "displaced"}]
    if not polar:
        return None
    has_dft = any(r.get("dft_Fodd_x") not in ("", None) for r in polar)
    groups = sorted({(r["model"], r["phase"] or r["system"]) for r in polar})
    xpos = {g: i for i, g in enumerate(groups)}
    fields = sorted({float(r["field_V_per_A"]) for r in polar})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    ink, grid = "#3d3d3d", "#e4e4e4"
    seen_species: set[str] = set()
    eps_points: dict[tuple, float] = {}
    for r in polar:
        g = (r["model"], r["phase"] or r["system"])
        unit = np.array([float(r[f"field_unit_{c}"]) for c in "xyz"])
        mag = float(r["field_V_per_A"])
        fodd = np.array([float(r[f"model_Fodd_{c}"]) for c in "xyz"])
        color, marker = SPECIES_STYLE.get(r["species"], ("#7f7f7f", "o"))
        hollow = mag != fields[0]
        jitter = (fields.index(mag) - 0.5 * (len(fields) - 1)) * 0.18
        axes[0].scatter(xpos[g] + jitter, fodd @ unit / mag, s=36, marker=marker,
                        facecolors="none" if hollow else color, edgecolors=color, linewidths=1.2,
                        label=r["species"] if r["species"] not in seen_species else None, zorder=3)
        seen_species.add(r["species"])
        if has_dft and r.get("dft_Fodd_x") not in ("", None):
            dft = np.array([float(r[f"dft_Fodd_{c}"]) for c in "xyz"])
            axes[0].scatter(xpos[g] + jitter, dft @ unit / mag, s=30, marker="x", color="black", zorder=4)
        dp = np.array([float(v) for v in r["model_dP_odd_C_per_m2"].split(";")])
        eps_points[(g, r["frame_id"], mag)] = 1.0 + float(dp @ unit) / (mag * 1e10) / EPS0
    for (g, _frame, mag), eps in eps_points.items():
        hollow = mag != fields[0]
        jitter = (fields.index(mag) - 0.5 * (len(fields) - 1)) * 0.18
        axes[1].scatter(xpos[g] + jitter, eps, s=44, marker="o", facecolors="none" if hollow else "#257de0",
                        edgecolors="#257de0", linewidths=1.2, zorder=3)
    tag = "" if has_dft else "  [MODEL ONLY: DFT pending]"
    axes[0].set_title("Field-odd force along the field" + tag, fontsize=10, color=ink, loc="left")
    axes[0].set_ylabel("F_odd·ê / |E|  (e)", color=ink)
    axes[0].axhline(0, color="#9c9c9c", linewidth=1)
    axes[1].set_title("Clamped-ion ΔP slope as ε∞" + tag, fontsize=10, color=ink, loc="left")
    axes[1].set_ylabel("1 + ê·ΔP_odd / (ε₀|E|)", color=ink)
    for ax in axes:
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([f"{m}\n{ph}" for m, ph in groups], rotation=30, ha="right", fontsize=8)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=ink, labelsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D

    handles += [Line2D([], [], marker="o", linestyle="", color="#7f7f7f", label=f"{fields[0] * 100:g} MV/cm (filled)")]
    if len(fields) > 1:
        handles += [Line2D([], [], marker="o", linestyle="", markerfacecolor="none", color="#7f7f7f",
                           label=f"{fields[-1] * 100:g} MV/cm (hollow)")]
    if has_dft:
        handles += [Line2D([], [], marker="x", linestyle="", color="black", label="DFT")]
    axes[0].legend(handles=handles, fontsize=8, frameon=False, loc="best")
    fig.text(0.01, 0.01, "Polar-axis field, base and displaced frames, FP64 single points at fixed geometry. "
             "Model numerical noise ≲1e-6 relative (finite-difference sweeps, metrics.json); "
             "no DFT uncertainty until reference labels exist.", fontsize=7, color=ink)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path.name


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="iface-mace-field", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="offline: frames, field grid, task plan, DFT dry-run plan, resource check")
    p.add_argument("profile", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--force", action="store_true")
    e = sub.add_parser("evaluate", help="run one model on the plan (isolated MACE-Field env)")
    e.add_argument("prep", type=Path)
    e.add_argument("--model", required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--device", default="cpu")
    e.add_argument("--dtype", choices=["float64", "float32"], default=None)
    e.add_argument("--run-id")
    e.add_argument("--no-checks", action="store_true")
    e.add_argument("--force", action="store_true")
    c = sub.add_parser("compare", help="match frames/fields, compute response metrics and gates")
    c.add_argument("prep", type=Path)
    c.add_argument("runs", type=Path, nargs="+")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--reference", type=Path, help="DFT records.jsonl in the same contract")
    c.add_argument("--parity-against", type=Path, help="FP64 torch run to compare a second backend against")
    c.add_argument("--force", action="store_true")
    r = sub.add_parser("report", help="figure, gate table and hashed manifest")
    r.add_argument("compare_dir", type=Path)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.profile, args.out, args.force)
        print(json.dumps({k: result[k] for k in ("n_frames", "n_tasks", "missing_resources")}, indent=2))
    elif args.command == "evaluate":
        result = evaluate(args.prep, args.out, args.model, device=args.device, dtype=args.dtype,
                          run_id=args.run_id, checks=not args.no_checks, force=args.force)
        print(json.dumps({k: result[k] for k in ("run_id", "n_records", "wall_seconds")}, indent=2))
    elif args.command == "compare":
        result = compare(args.prep, args.runs, args.out, reference=args.reference,
                         parity_against=args.parity_against, force=args.force)
        print(json.dumps({k: v["state"] for k, v in result["gates"].items()}, indent=2))
    else:
        result = report(args.compare_dir, args.out, args.force)
        print(json.dumps({"figure": result["figure"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
