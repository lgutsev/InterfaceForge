"""Config-driven runner and report writers for ``iface validate reference-physics``."""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..errors import ConfigurationError, SafetyError
from .core import (
    EVIDENCE_CLASSES,
    EXCLUSION_COLUMNS,
    FIDELITY,
    METRIC_COLUMNS,
    SENSITIVITY,
    UNTESTED,
    WORST_COLUMNS,
    CheckResult,
    require,
    sha256_file,
)
from .forces import run_motif_forces, run_size_transfer
from .frames import input_paths, resolve_path
from .phases import run_phase_ordering
from .surface_water import run_interface_water

CHECKS = {
    "motif_forces": run_motif_forces,
    "phase_ordering": run_phase_ordering,
    "size_transfer": run_size_transfer,
    "interface_water": run_interface_water,
}
OUTPUTS = ("manifest.json", "metrics.csv", "exclusions.csv", "worst_frames.csv", "decision.md")


def load_config(path: str | Path, root_overrides: Mapping[str, str] | None = None
                ) -> tuple[dict[str, Any], dict[str, str], Path]:
    config_path = Path(path).resolve()
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"cannot read {config_path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ConfigurationError(f"{config_path}: top level must be a mapping")
    evidence = config.get("evidence")
    if evidence not in EVIDENCE_CLASSES:
        raise ConfigurationError(
            f"{config_path}: `evidence` must be one of {EVIDENCE_CLASSES}; synthetic fixtures "
            "and campaign data are never mixed in one run")
    checks = config.get("checks")
    if not isinstance(checks, list) or not checks:
        raise ConfigurationError(f"{config_path}: `checks` must be a non-empty list")
    for index, check in enumerate(checks):
        if not isinstance(check, dict) or check.get("kind") not in CHECKS:
            raise ConfigurationError(
                f"{config_path}: checks[{index}].kind must be one of {sorted(CHECKS)}")
    roots = {str(k): str(v) for k, v in (config.get("roots") or {}).items()}
    roots.update(root_overrides or {})
    return config, roots, config_path.parent


def _frame_specs(check: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    specs: list[Mapping[str, Any]] = []
    holders: list[Mapping[str, Any]] = [check]
    holders += list((check.get("sets") or {}).values())
    holders += list(check.get("trajectories") or [])
    for holder in holders:
        for key in ("reference", "predictions", "sensitivity_reference", "model", "sensitivity"):
            value = holder.get(key)
            if isinstance(value, Mapping) and (value.get("path") or value.get("calibration")):
                specs.append(value)
    return specs


def dry_run(config: Mapping[str, Any], roots: Mapping[str, str], base: Path) -> dict[str, Any]:
    """Resolve every input path and say whether it exists. Reads no data, writes nothing."""
    checks = []
    for check in config["checks"]:
        paths = []
        for spec in _frame_specs(check):
            paths += input_paths(spec, roots, base)
        for holder in [check, *list((check.get("sets") or {}).values())]:
            ledger = holder.get("split_history")
            if ledger:
                paths.append(resolve_path(ledger["path"], roots, base))
        if check.get("table"):
            paths.append(resolve_path(check["table"], roots, base))
        checks.append({
            "system": check.get("system"), "kind": check["kind"],
            "inputs": [{"path": str(p), "exists": p.exists()} for p in paths],
        })
    return {
        "evidence": config["evidence"], "roots": dict(roots), "checks": checks,
        "ready": all(i["exists"] for c in checks for i in c["inputs"]),
        "launches_jobs": False,
    }


def _git(args: Sequence[str], cwd: Path) -> str:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                              check=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version(), "numpy": np.__version__,
           "platform": platform.platform()}
    for name in ("ase", "matplotlib", "yaml"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001 - optional and version attribute varies
            out[name] = "not installed"
    return out


def _models(config: Mapping[str, Any], roots: Mapping[str, str], base: Path
            ) -> list[dict[str, Any]]:
    """Checkpoints stay where they are; only their hashes are recorded."""
    out = []
    for item in config.get("models") or []:
        entry = {"id": require(item, "id", "models"), "sha256": item.get("sha256"),
                 "sha256_source": "declared", "path": item.get("path")}
        if item.get("path"):
            path = resolve_path(item["path"], roots, base)
            entry["path"] = str(path)
            if path.is_file():
                digest = sha256_file(path)
                if item.get("sha256") and item["sha256"] != digest:
                    raise SafetyError(
                        f"model {entry['id']}: {path} hashes to {digest}, not the declared "
                        f"{item['sha256']}")
                entry.update(sha256=digest, sha256_source="computed")
        out.append(entry)
    return out


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _plots(results: Sequence[CheckResult], out: Path, evidence: str) -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    written = []
    banner = "SYNTHETIC FIXTURE - not campaign evidence" if evidence == "synthetic" else \
        "campaign data"
    for result in results:
        slug = "".join(c if c.isalnum() else "_" for c in result.system).strip("_")
        if result.plot.get("kind") == "pooled_vs_motif":
            groups = result.plot["groups"]
            names = ["all", *sorted((g for g in groups if g != "all"),
                                    key=lambda g: groups[g]["rmse"])]
            values = [groups[g]["rmse"] for g in names]
            colors = ["#444444" if g == "all" else
                      ("#b0b0b0" if groups[g]["sparse"] else "#3b6fb6") for g in names]
            fig, ax = plt.subplots(figsize=(7.0, 0.27 * len(names) + 1.6))
            ax.barh(range(len(names)), values, color=colors, height=0.7)
            for k, g in enumerate(names):
                if groups[g]["ci"]:
                    ax.plot(groups[g]["ci"], [k, k], color="black", lw=1.2)
                edge = max(values[k], groups[g]["ci"][1] if groups[g]["ci"] else 0.0)
                ax.text(edge, k, f"  {values[k]:.0f}  (n={groups[g]['n_atoms']})",
                        va="center", fontsize=7)
            ax.axvline(groups["all"]["rmse"], color="#444444", ls="--", lw=1)
            tolerance = result.plot.get("tolerance")
            if tolerance is not None:
                ax.axvline(tolerance.value, color="#c0392b", lw=1)
                ax.text(tolerance.value, len(names) - 0.4, " tolerance", color="#c0392b",
                        fontsize=7, va="top")
            ax.set_yticks(range(len(names)), ["pooled (all atoms)" if g == "all" else g
                                              for g in names], fontsize=7)
            ax.set_xlim(0, max(max(values), max((groups[g]["ci"][1] for g in names
                                                 if groups[g]["ci"]), default=0.0)) * 1.3)
            ax.set_ylim(-0.7, len(names) - 0.3)
            ax.set_xlabel(f"force component RMSE ({result.plot['unit']}); bar = 95% trajectory "
                          "bootstrap; grey = sparse", fontsize=8)
            ax.set_title(f"{result.system}: pooled vs motif-specific force error\n{banner}",
                         fontsize=9)
            name = f"pooled_vs_motif_{slug}.png"
        elif result.plot.get("kind") == "phase_ordering":
            table = result.plot["table"]
            reference = result.plot["reference"]
            protocols = [p for p in result.plot["protocols"]
                         if any(key[:2] == p for key in table)]
            fig, axes = plt.subplots(1, len(protocols), figsize=(3.6 * len(protocols), 3.4),
                                     sharey=True, squeeze=False)
            palette = {p: c for p, c in zip(result.plot["phases"], plt.cm.tab10.colors,
                                            strict=False)}
            for ax, (source, protocol) in zip(axes[0], protocols, strict=True):
                for phase in result.plot["phases"]:
                    series = table.get((source, protocol, "common_volume"), {})
                    points = sorted((v, e[phase] - e[reference]) for v, e in series.items()
                                    if phase in e and reference in e)
                    if points:
                        ax.plot([p[0] for p in points], [p[1] * 1000 for p in points], "-o",
                                ms=3, lw=1, color=palette[phase], label=phase)
                relaxed = table.get((source, protocol, "relaxed"), {}).get(None, {})
                for phase in result.plot["phases"]:
                    if phase in relaxed and reference in relaxed:
                        volume = result.plot["volumes"].get((source, protocol, phase))
                        if volume is not None:
                            ax.plot([volume], [(relaxed[phase] - relaxed[reference]) * 1000],
                                    "s", ms=6, mfc="none", color=palette[phase],
                                    label=f"{phase} (relaxed)")
                ax.axhline(0, color="black", lw=0.5)
                ax.set_title(f"{protocol} ({source})", fontsize=9)
                ax.set_xlabel("volume per formula unit (A^3)", fontsize=8)
            axes[0][0].set_ylabel(f"E - E({reference}) (meV/atom)", fontsize=8)
            handles, labels = axes[0][0].get_legend_handles_labels()
            if handles:
                axes[0][0].legend(fontsize=6, title="lines: common volume; squares: relaxed",
                                  title_fontsize=6)
            fig.suptitle(f"{result.system}: static phase ordering per protocol - {banner}",
                         fontsize=9)
            name = f"phase_ordering_{slug}.png"
        else:
            continue
        fig.tight_layout()
        fig.savefig(out / name, dpi=170)
        plt.close(fig)
        written.append(name)
    return written


def _next_step(result: CheckResult) -> str:
    """Smallest calculation that would resolve the leading open comparison of a check."""
    open_rows = [r for r in result.rows if r.status == UNTESTED
                 and r.comparison in (FIDELITY, SENSITIVITY)]
    if result.weakest:
        group = result.weakest["group"]
        gap = next((r for r in open_rows if r.group == group
                    and r.comparison == SENSITIVITY), None)
        if gap:
            return (f"Label the frames carrying `{group}` (see worst_frames.csv) with a second "
                    "functional or protocol on the same geometries. That single comparison "
                    "separates model error from reference sensitivity for the weakest motif.")
    if open_rows:
        first = open_rows[0]
        return f"Supply the missing comparator for `{first.observable}`: {first.detail}."
    return "No untested comparison remains in this check."


def _decision_md(config: Mapping[str, Any], results: Sequence[CheckResult], plots: Sequence[str],
                 manifest: Mapping[str, Any]) -> str:
    evidence = config["evidence"]
    lines = ["# Reference-physics decision", ""]
    if evidence == "synthetic":
        lines += ["> **SYNTHETIC FIXTURE OUTPUT.** Every number below comes from deterministic "
                  "generated inputs. It demonstrates the checks; it is not campaign evidence.", ""]
    else:
        lines += ["> **Campaign data.** Read offline from existing predictions and DFT outputs; "
                  "no job was launched and no label, split or record was changed.", ""]
    lines += [f"Run {manifest['created_utc']}, code `{manifest['code']['git_commit'][:12]}`"
              f"{' (dirty tree)' if manifest['code']['git_dirty'] else ''}, "
              f"{manifest['runtime_seconds']:.1f} s.", "",
              "A reference that disagrees with a second protocol is **sensitive**, not wrong. "
              "Calling a reference wrong needs independent evidence, which is reported as its "
              "own comparison when configured.", ""]
    for result in results:
        lines += [f"## {result.system} ({result.check})", ""]
        counts = "; ".join(f"{k}: {v}" for k, v in result.counts.items())
        if counts:
            lines += [f"Counts: {counts}. Exclusions: {len(result.exclusions)}.", ""]
        lines += ["| Observable | Model fidelity | Reference sensitivity | Decision | Why |",
                  "|---|---|---|---|---|"]
        for d in result.decisions:
            lines.append(f"| `{d.observable}` | {d.fidelity} | {d.sensitivity} | "
                         f"**{d.decision}** | {d.reason} |")
        lines.append("")
        missing = sorted({m for d in result.decisions for m in d.missing})
        if missing:
            lines += ["Missing evidence:", ""] + [f"- {m}" for m in missing[:25]]
            if len(missing) > 25:
                lines.append(f"- ... and {len(missing) - 25} more (see metrics.csv)")
            lines.append("")
        if result.weakest:
            w = result.weakest
            interval = (f", 95% trajectory interval {w['ci'][0]:.0f}-{w['ci'][1]:.0f}"
                        if w["ci"] else "")
            lines += [f"**Weakest supported motif:** `{w['group']}`: component RMSE "
                      f"{w['rmse']:.1f} meV/Ang{interval}, {w['ratio']:.2f} x the pooled "
                      f"{w['pooled_rmse']:.1f} meV/Ang ({w['n_atoms']} atoms, {w['n_frames']} "
                      f"frames, {w['n_trajectories']} trajectories; sparse groups are not "
                      "eligible).", ""]
        lines += [f"**Smallest next calculation:** {_next_step(result)}", ""]
        notes = list(dict.fromkeys(result.notes))
        lines += [f"- {note}" for note in notes] + ([""] if notes else [])
    if plots:
        lines += ["## Figures", ""] + [f"![{name}]({name})" for name in plots] + [""]
    return "\n".join(lines)


def run_reference_physics(
    config_path: str | Path, out: str | Path, *, roots: Mapping[str, str] | None = None,
    dry: bool = False, command: str = "",
) -> dict[str, Any]:
    started = time.time()
    config, resolved_roots, base = load_config(config_path, roots)
    out_dir = Path(out)
    if dry:
        return dry_run(config, resolved_roots, base)
    if out_dir.exists() and any((out_dir / name).exists() for name in OUTPUTS):
        raise SafetyError(f"{out_dir} already holds reference-physics results; choose a new "
                          "--out directory (results are never overwritten)")
    results = []
    for index, check in enumerate(config["checks"]):
        results.append(CHECKS[check["kind"]](check, resolved_roots, base, f"checks[{index}]"))
    out_dir.mkdir(parents=True, exist_ok=True)
    evidence = config["evidence"]
    _write_csv(out_dir / "metrics.csv", METRIC_COLUMNS,
               [row.as_dict(evidence) for result in results for row in result.rows])
    _write_csv(out_dir / "exclusions.csv", EXCLUSION_COLUMNS,
               [{"evidence": evidence, **item} for result in results
                for item in result.exclusions])
    _write_csv(out_dir / "worst_frames.csv", WORST_COLUMNS,
               [{"evidence": evidence, **item} for result in results for item in result.worst])
    plots = _plots(results, out_dir, evidence)
    package = Path(__file__).resolve().parent
    repo = package.parents[2]
    inputs = sorted({path.resolve() for result in results for path in result.inputs})
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evidence": evidence,
        "command": command or " ".join(sys.argv),
        "config": {"path": str(Path(config_path).resolve()),
                   "sha256": sha256_file(config_path)},
        "roots": resolved_roots,
        "code": {
            "git_commit": _git(["rev-parse", "HEAD"], repo),
            "git_dirty": bool(_git(["status", "--porcelain", "--", "src"], repo)),
            "module_sha256": {p.name: sha256_file(p) for p in sorted(package.glob("*.py"))},
        },
        "models": _models(config, resolved_roots, base),
        "inputs": [{"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}
                   for p in inputs],
        "versions": _versions(),
        "checks": [{
            "system": r.system, "kind": r.check, "counts": r.counts,
            "rows": len(r.rows), "exclusions": len(r.exclusions),
            "status_counts": {
                comparison: {status: sum(1 for row in r.rows if row.comparison == comparison
                                         and row.status == status)
                             for status in sorted({row.status for row in r.rows
                                                   if row.comparison == comparison})}
                for comparison in sorted({row.comparison for row in r.rows})},
            "decisions": [vars(d) for d in r.decisions], "weakest_supported_motif": r.weakest,
            "notes": r.notes,
        } for r in results],
        "plots": plots,
        "launches_jobs": False,
    }
    manifest["runtime_seconds"] = round(time.time() - started, 2)
    (out_dir / "decision.md").write_text(_decision_md(config, results, plots, manifest),
                                         encoding="utf-8")
    manifest["runtime_seconds"] = round(time.time() - started, 2)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist")
                   else str(o)) + "\n", encoding="utf-8")
    return {"out": str(out_dir), "evidence": evidence, "plots": plots,
            "runtime_seconds": manifest["runtime_seconds"],
            "checks": manifest["checks"]}
