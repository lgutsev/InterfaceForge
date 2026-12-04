# ruff: noqa: E501
"""Write the synthetic points.jsonl and manifest.json of this example.

Every energy here comes from a closed-form curve, not from DFT or an MLIP. The
"dft" and "mace" backend names only exercise the committee and reference logic.

    python examples/normal-opening/make_example.py
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CELL = np.array([[4.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.7, 0.4, 30.0]])  # tilted; |a x b| = 12 A^2
AREA = 12.0
W, LAM = 0.2, 0.8  # eV/A^2 and A: g = W [1 - (1 + d/LAM) exp(-d/LAM)], peak T = W/(e LAM) at d = LAM
GRID = [0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.6, 2.0, 2.5, 3.2, 4.0, 5.0, 6.5, 8.0, 10.0, 12.0, 14.0]
TWO_SEAM_GRID = [0.0, 0.04, 0.1, 0.15, 0.22, 0.3, 0.36, 0.45, 0.55, 0.62, 0.7, 0.8, 0.95, 1.1, 1.3, 1.6, 2.0, 2.6, 3.4, 4.5, 6.0, 8.0, 10.0, 12.0]
KBAR_TO_EV_A3 = 0.1 / 160.2176634


def uber(d: float, scale: float = 1.0) -> float:
    return scale * W * (1.0 - (1.0 + d / LAM) * math.exp(-d / LAM))


def rounded(values, digits: int = 12) -> list:
    return [round(float(value), digits) for value in values]


def rows_for(
    path_id, openings, *, scale=1.0, n=1, shift=0.0, backend="dft", member_id="pbe", geometry_source="own_path"
):
    rows = []
    fixed_geometry = geometry_source == "reference_geometry"
    for index, d in enumerate(openings):
        cell = CELL.copy()
        cell[2, 2] += n * d
        owner = "dft/pbe" if fixed_geometry else f"{backend}/{member_id}"
        rows.append(
            {
                "path_id": path_id,
                "backend": backend,
                "member_id": member_id,
                "geometry_source": geometry_source,
                "point_id": f"p{index:02d}",
                "reference_point_id": f"p{index:02d}" if fixed_geometry else None,
                "start_from": None if fixed_geometry else ("d0" if d == 0 else f"p{index - 1:02d}"),
                "opening_per_plane_a": d,
                "grip_displacement_a": round(n * d, 10),
                "measured_local_opening_a": d,
                "n_active_planes": n,
                "planes_equivalent": True if n > 1 else None,
                "cell_a": [rounded(vector, 10) for vector in cell],
                "area_axis": "c",
                "energy_ev": round(-500.0 + n * AREA * (uber(d + shift, scale) - uber(shift, scale)), 10),
                "convergence": "converged",
                "fmax_free_ev_a": None if fixed_geometry else 0.0,
                "ionic_steps": 1,
                "composition": {"X": 2},
                "boundary_id": "rigid_blocks_c_plus_nd",
                "settings_id": f"synthetic:{backend}:{member_id}",
                "structure_ref": f"synthetic/{path_id}/{owner}/p{index:02d}",
            }
        )
    return rows


def two_seam_rows():
    """Two atoms and two Morse seams in a periodic cell; one seam opens and c grows by d."""

    cell0 = np.array([[3.0, 0.0, 0.0], [0.5, 3.0, 0.0], [0.4, 0.3, 6.0]])
    r_a, v1_0 = np.array([0.3, 0.2, 1.0]), np.array([0.2, 0.1, 2.0])
    r0 = float(np.linalg.norm(v1_0))

    def phi(r):
        return (1 - math.exp(-(r - r0))) ** 2 - 1

    def dphi(r):
        return 2 * (1 - math.exp(-(r - r0))) * math.exp(-(r - r0))

    rows = []
    for index, d in enumerate(TWO_SEAM_GRID):
        cell = cell0.copy()
        cell[2, 2] += d
        v1 = v1_0 + np.array([0.0, 0.0, d])
        r_b = r_a + v1
        v2 = cell[2] + r_a - r_b  # the second seam: unchanged along the path, and strained
        r1, r2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        force_b = -dphi(r1) * v1 / r1 + dphi(r2) * v2 / r2
        virial = (dphi(r1) * np.outer(v1, v1) / r1 + dphi(r2) * np.outer(v2, v2) / r2) / abs(np.linalg.det(cell))
        printed = -virial / KBAR_TO_EV_A3  # VASP "in kB" sign: positive is compressive
        rows.append(
            {
                "path_id": "synthetic_two_seam_variable_cell",
                "backend": "dft",
                "member_id": "pbe",
                "geometry_source": "own_path",
                "point_id": f"p{index:02d}",
                "start_from": "d0" if index == 0 else f"p{index - 1:02d}",
                "opening_per_plane_a": d,
                "grip_displacement_a": d,
                "measured_local_opening_a": d,
                "n_active_planes": 1,
                "cell_a": [rounded(vector, 10) for vector in cell],
                "energy_ev": round(phi(r1) + phi(r2), 12),
                "convergence": "converged",
                "fmax_free_ev_a": 0.0,
                "ionic_steps": 1,
                "stress_kbar": rounded(
                    (printed[0, 0], printed[1, 1], printed[2, 2], printed[0, 1], printed[1, 2], printed[2, 0]), 8
                ),
                "grips": [
                    {
                        "id": "moving",
                        "displacement_a": [0.0, 0.0, d],
                        "force_ev_a": rounded(force_b),
                        "force_moment_ev": [rounded(line) for line in np.outer(force_b, r_b)],
                    },
                    {
                        "id": "fixed",
                        "displacement_a": [0.0, 0.0, 0.0],
                        "force_ev_a": rounded(-force_b),
                        "force_moment_ev": [rounded(line) for line in np.outer(-force_b, r_a)],
                    },
                ],
                "composition": {"X": 2},
                "boundary_id": "grips_fixed_xyz_c_plus_d",
                "settings_id": "synthetic:morse",
                "failure_site": "seam_1",
                "structure_ref": f"synthetic/two_seam/p{index:02d}",
            }
        )
    return rows


def main() -> None:
    rows = rows_for("synthetic_one_plane", GRID)
    for member, scale in (("seed11", 0.92), ("seed23", 1.00), ("seed37", 1.06)):
        rows += rows_for("synthetic_one_plane", GRID, scale=scale, backend="mace", member_id=member)
        rows += rows_for(
            "synthetic_one_plane", GRID, scale=scale + 0.03, backend="mace", member_id=member,
            geometry_source="reference_geometry",
        )
    rows += rows_for("synthetic_two_equivalent_planes", GRID, n=2)
    incomplete = rows_for("synthetic_incomplete", GRID)
    incomplete[GRID.index(0.8)].update(convergence="missing", energy_ev=None, fmax_free_ev_a=None, ionic_steps=None)
    incomplete[GRID.index(2.0)].update(convergence="unconverged", fmax_free_ev_a=0.09, ionic_steps=200)
    rows += incomplete
    rows += rows_for("synthetic_stops_before_peak", [0.0, 0.1, 0.25, 0.4, 0.5, 0.6])
    rows += two_seam_rows()
    # The d = 0 structure is pre-loaded: it sits 0.45 A beyond the zero-traction opening.
    rows += rows_for("synthetic_preloaded_reference", [-0.7, -0.6, -0.5, -0.4, -0.3, -0.15, *GRID], shift=0.45)

    points = HERE / "points.jsonl"
    points.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")
    manifest = {
        "schema": "interfaceforge.normal_opening.manifest/1",
        "description": "Synthetic closed-form curves. Not DFT, not an MLIP.",
        "points": "points.jsonl",
        "points_sha256": hashlib.sha256(points.read_bytes()).hexdigest(),
        "interfaceforge_revision": None,
        "reference_backend": "dft",
        "area_axis": "c",
        "require_fmax": True,
        "tolerances": {
            "fmax_free_ev_a": 0.02,
            "failure_traction_fraction": 0.05,
            "plateau_points": 3,
            "plateau_energy_j_m2": 0.02,
            "plateau_min_span_a": 0.5,
        },
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {len(rows)} rows to {points.name}")


if __name__ == "__main__":
    main()
