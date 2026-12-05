# ruff: noqa: E501
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from interfaceforge.cli import main
from interfaceforge.errors import SafetyError
from interfaceforge.normal_opening import (
    EV_A3_TO_GPA,
    KBAR_TO_EV_A3,
    MANIFEST_SCHEMA,
    _normalize_row,
    analyze_curve,
    analyze_normal_opening,
    analyze_points,
    write_reports,
)
from interfaceforge.validation import EV_A2_TO_J_M2

# Tilted cell: a and b are not orthogonal, c leans over both. |a x b| = 12 A^2.
CELL = np.array([[4.0, 0.0, 0.0], [1.0, 3.0, 0.0], [0.7, 0.4, 30.0]])
AREA = 12.0
W, LAM = 0.2, 0.8  # eV/A^2, A
GRID = [0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.6, 2.0, 2.5, 3.2, 4.0, 5.0, 6.5, 8.0, 10.0, 12.0, 14.0]


def uber(d: float) -> float:
    """Universal-binding-energy g(d) in eV/A^2; T = W d / LAM^2 exp(-d/LAM), peak W/(e LAM) at d = LAM."""

    return W * (1.0 - (1.0 + d / LAM) * math.exp(-d / LAM))


def uber_traction(d: float) -> float:
    return W * d / LAM**2 * math.exp(-d / LAM)


def make_rows(openings, energy, *, n=1, path_id="p", backend="dft", member_id="m0", **extra):
    rows = []
    for index, d in enumerate(openings):
        cell = CELL.copy()
        cell[2, 2] += n * d
        raw = {
            "path_id": path_id,
            "backend": backend,
            "member_id": member_id,
            "point_id": f"p{index:02d}",
            "opening_per_plane_a": d,
            "grip_displacement_a": n * d,
            "n_active_planes": n,
            "planes_equivalent": True if n > 1 else None,
            "cell_a": cell.tolist(),
            "energy_ev": -500.0 + n * AREA * energy(d),
            "convergence": "converged",
            "fmax_free_ev_a": 0.0,
            "structure_ref": f"runs/{path_id}/{backend}/{member_id}/p{index:02d}/CONTCAR",
        }
        raw.update(extra)
        rows.append(raw)
    return rows


def normalized(rows):
    return [_normalize_row(row, f"row {index}") for index, row in enumerate(rows)]


def curve_of(rows, **kwargs):
    return analyze_curve(normalized(rows), **kwargs)


class AnalyticCurveTests(unittest.TestCase):
    def test_quadratic_traction_is_exact_on_nonuniform_spacing_and_tilted_cell(self) -> None:
        stiffness = 0.05  # eV/A^4: g = k d^2 / 2, T = k d
        openings = [0.0, 0.07, 0.2, 0.26, 0.5, 0.61, 0.9]
        curve = curve_of(make_rows(openings, lambda d: 0.5 * stiffness * d * d))
        self.assertEqual(curve["status"], "ok")
        self.assertAlmostEqual(curve["area_a2"], AREA, places=12)
        self.assertEqual(curve["area_source"], "cell_a")
        for point, d in zip(curve["points"], openings, strict=True):
            self.assertAlmostEqual(point["energy_ev_a2"], 0.5 * stiffness * d * d, places=12)
            self.assertAlmostEqual(point["energy_j_m2"], 0.5 * stiffness * d * d * EV_A2_TO_J_M2, places=10)
            self.assertAlmostEqual(point["traction_ev_a3"], stiffness * d, places=12)
            self.assertAlmostEqual(point["traction_gpa"], stiffness * d * EV_A3_TO_GPA, places=9)
        self.assertEqual(
            [point["traction_stencil"] for point in curve["points"]],
            ["forward3", *["central3"] * 5, "backward3"],
        )
        # Raw energies are preserved untouched.
        self.assertAlmostEqual(curve["points"][3]["energy_ev"], -500.0 + AREA * 0.5 * stiffness * 0.26**2, places=12)

    def test_uber_curve_peak_failure_and_work_of_separation(self) -> None:
        curve = curve_of(make_rows(GRID, uber))
        peak = curve["peak"]
        self.assertTrue(peak["resolved"])
        self.assertAlmostEqual(peak["peak_opening_a"], LAM)
        self.assertEqual(peak["bracket_opening_a"], [0.7, 0.9])
        exact_peak = W / (math.e * LAM) * EV_A3_TO_GPA
        self.assertAlmostEqual(peak["peak_traction_gpa"], exact_peak, delta=0.01 * exact_peak)
        for point in curve["points"]:
            d = point["opening_per_plane_a"]
            if 0.0 < d <= 1.3:  # finely sampled interior nodes
                self.assertAlmostEqual(
                    point["traction_gpa"], uber_traction(d) * EV_A3_TO_GPA, delta=0.02 * exact_peak
                )
        work = curve["work_of_separation"]
        self.assertTrue(work["reported"])
        self.assertAlmostEqual(work["work_of_separation_j_m2"], W * EV_A2_TO_J_M2, delta=0.001)
        self.assertAlmostEqual(work["largest_completed_opening_a"], 14.0)
        failure = curve["failure"]
        self.assertTrue(failure["resolved"])
        self.assertEqual(failure["criterion"], "traction_below_fraction_of_peak")
        lower, upper = failure["opening_a"]
        # T/T_peak = (d/LAM) exp(1 - d/LAM) = 0.05 at d = 4.60 A for LAM = 0.8.
        self.assertLessEqual(lower, 4.60)
        self.assertGreaterEqual(upper, 4.60)
        self.assertEqual(failure["traction_fraction_source"], "default")
        self.assertNotIn("peak_unresolved", curve["flags"])

    def test_preloaded_reference_reports_zero_traction_opening(self) -> None:
        shift = 0.45  # the d = 0 structure sits 0.45 A beyond the zero-traction opening

        def energy(d: float) -> float:
            return uber(d + shift) - uber(shift)

        grid = [-0.7, -0.6, -0.5, -0.4, -0.3, -0.15, *GRID]
        curve = curve_of(make_rows(grid, energy))
        star = curve["zero_traction"]
        self.assertTrue(star["resolved"])
        self.assertEqual(star["bracket_opening_a"], [-0.5, -0.4])
        self.assertAlmostEqual(star["d_star_a"], -shift, delta=0.01)  # linear T interpolation on a 0.1 A bracket
        self.assertAlmostEqual(star["energy_at_d_star_j_m2"], -uber(shift) * EV_A2_TO_J_M2, delta=0.002)
        self.assertAlmostEqual(
            star["traction_at_zero_opening_gpa"], uber_traction(shift) * EV_A3_TO_GPA, delta=0.2
        )
        work = curve["work_of_separation"]
        self.assertEqual(work["relative_to"], "d_star_and_d0")
        # g falling toward d_star on the compressive side is not an abrupt change.
        self.assertEqual(curve["abrupt_changes"], [])
        self.assertTrue(curve["peak"]["resolved"])
        self.assertAlmostEqual(work["work_of_separation_j_m2"], (W - uber(shift)) * EV_A2_TO_J_M2, delta=0.001)
        self.assertAlmostEqual(work["work_of_separation_from_d_star_j_m2"], W * EV_A2_TO_J_M2, delta=0.003)
        # A sign change of noise on the far plateau is not taken for d_star.
        noisy = make_rows(GRID, uber)
        for row, wiggle in zip(noisy[-5:], (0.0, -0.002, 0.003, -0.002, 0.001), strict=True):
            row["energy_ev"] += AREA * wiggle
        self.assertIsNone(curve_of(noisy)["zero_traction"]["d_star_a"])
        self.assertGreater(curve["peak"]["largest_secant_traction_gpa"], 0.95 * curve["peak"]["peak_traction_gpa"])
        # Without points below d = 0 the zero-traction opening is not bracketed.
        unbracketed = curve_of(make_rows(GRID, energy))
        self.assertFalse(unbracketed["zero_traction"]["resolved"])
        self.assertEqual(
            unbracketed["zero_traction"]["reason"], "no_accepted_point_on_both_sides_of_zero_traction"
        )
        self.assertEqual(unbracketed["work_of_separation"]["relative_to"], "d0_only")
        self.assertIsNone(unbracketed["work_of_separation"]["work_of_separation_from_d_star_j_m2"])
        self.assertIsNotNone(unbracketed["work_of_separation"]["work_of_separation_j_m2"])

    def test_two_equivalent_planes_match_one_plane(self) -> None:
        one = curve_of(make_rows(GRID, uber, n=1))
        two = curve_of(make_rows(GRID, uber, n=2))
        self.assertEqual(two["status"], "ok")
        self.assertEqual(two["n_active_planes"], 2)
        for left, right in zip(one["points"], two["points"], strict=True):
            self.assertAlmostEqual(left["energy_j_m2"], right["energy_j_m2"], places=10)
            self.assertAlmostEqual(left["traction_gpa"], right["traction_gpa"], places=9)
            # Twice the raw energy change, same normalized value.
            self.assertAlmostEqual(2 * left["delta_energy_ev"], right["delta_energy_ev"], places=9)
        self.assertAlmostEqual(one["peak"]["peak_traction_gpa"], two["peak"]["peak_traction_gpa"], places=9)
        self.assertAlmostEqual(
            one["work_of_separation"]["work_of_separation_j_m2"],
            two["work_of_separation"]["work_of_separation_j_m2"],
            places=10,
        )

    def test_inequivalent_or_undeclared_planes_are_not_normalized(self) -> None:
        rows = make_rows(GRID, uber, n=2)
        for row in rows:
            row["planes_equivalent"] = False
        curve = curve_of(rows)
        self.assertEqual(curve["status"], "inequivalent_planes")
        self.assertIn("inequivalent_planes_need_separate_treatment", curve["flags"])
        self.assertIsNone(curve["peak"])
        self.assertTrue(all(point["energy_j_m2"] is None for point in curve["points"]))
        self.assertTrue(all(point["energy_ev"] is not None for point in curve["points"]))
        for row in rows:
            row["planes_equivalent"] = None
        self.assertEqual(curve_of(rows)["status"], "plane_equivalence_not_declared")

    def test_reference_area_without_cell_and_disagreement(self) -> None:
        rows = make_rows(GRID, uber)
        for row in rows:
            row["cell_a"] = None
            row["reference_area_a2"] = AREA
        curve = curve_of(rows)
        self.assertEqual(curve["area_source"], "reference_area_a2")
        self.assertAlmostEqual(curve["work_of_separation"]["work_of_separation_j_m2"], W * EV_A2_TO_J_M2, delta=0.001)
        rows = make_rows(GRID, uber)
        rows[0]["reference_area_a2"] = AREA * 1.01
        self.assertEqual(curve_of(rows)["status"], "area_inconsistent")


class GapAndBoundaryTests(unittest.TestCase):
    def test_incomplete_path_has_gaps_and_no_stencil_across_them(self) -> None:
        rows = make_rows(GRID, uber)
        missing, unconverged = GRID.index(0.8), GRID.index(2.0)
        rows[missing].update(convergence="missing", energy_ev=None, fmax_free_ev_a=None)
        rows[unconverged].update(convergence="unconverged")
        curve = curve_of(rows)
        points = curve["points"]
        self.assertEqual(points[missing]["gap_reason"], "missing")
        self.assertEqual(points[unconverged]["gap_reason"], "unconverged")
        self.assertIsNone(points[missing]["traction_gpa"])
        self.assertIsNone(points[unconverged]["energy_j_m2"])
        self.assertEqual(points[unconverged]["energy_ev"], rows[unconverged]["energy_ev"])
        self.assertIn("gaps_present", curve["flags"])
        self.assertEqual(points[missing - 1]["traction_stencil"], "backward3")
        self.assertEqual(points[missing + 1]["traction_stencil"], "forward3")
        self.assertEqual(sorted({p["segment"] for p in points if p["accepted"]}), [0, 1, 2])
        # No secant interval spans a gap.
        for interval in curve["intervals"]:
            self.assertNotIn(rows[missing]["point_id"], (interval["from_point_id"], interval["to_point_id"]))
            self.assertLess(interval["opening_a"][1] - interval["opening_a"][0], 2.1)
        # The true peak (d = 0.8) fell in the gap: the sampled maximum touches it.
        self.assertFalse(curve["peak"]["resolved"])
        self.assertEqual(curve["peak"]["reason"], "maximum_adjacent_to_gap")
        self.assertIsNone(curve["peak"]["peak_traction_gpa"])
        self.assertIsNotNone(curve["peak"]["largest_sampled_traction_gpa"])
        self.assertFalse(curve["failure"]["resolved"])
        # The energy at large gap does not need the missing points.
        self.assertTrue(curve["work_of_separation"]["reported"])

    def test_path_ending_before_the_peak(self) -> None:
        curve = curve_of(make_rows([0.0, 0.1, 0.25, 0.4, 0.5, 0.6], uber))
        peak = curve["peak"]
        self.assertFalse(peak["resolved"])
        self.assertEqual(peak["reason"], "maximum_at_path_end")
        self.assertIsNone(peak["peak_traction_gpa"])
        self.assertAlmostEqual(peak["largest_sampled_opening_a"], 0.6)
        work = curve["work_of_separation"]
        self.assertFalse(work["reported"])
        self.assertIsNone(work["work_of_separation_j_m2"])
        self.assertEqual(work["reason"], "large_gap_energy_not_converged")
        self.assertAlmostEqual(work["energy_at_largest_gap_j_m2"], uber(0.6) * EV_A2_TO_J_M2, places=9)
        self.assertAlmostEqual(work["largest_completed_opening_a"], 0.6)
        self.assertFalse(curve["failure"]["resolved"])
        self.assertEqual(curve["failure"]["reason"], "no_accepted_point_on_both_sides_of_peak")
        self.assertIn("peak_unresolved", curve["flags"])
        self.assertIn("work_of_separation_not_converged", curve["flags"])

    def test_zero_reference_is_required_and_must_be_accepted(self) -> None:
        self.assertEqual(curve_of(make_rows([0.1, 0.2, 0.3], uber))["status"], "no_zero_reference")
        rows = make_rows([0.0, 0.1, 0.2], uber)
        rows[0]["convergence"] = "unconverged"
        curve = curve_of(rows)
        self.assertEqual(curve["status"], "zero_reference_not_accepted")
        self.assertIn("zero_reference_unconverged", curve["flags"])

    def test_fmax_is_checked_instead_of_trusting_the_label(self) -> None:
        rows = make_rows(GRID, uber)
        rows[5]["fmax_free_ev_a"] = 0.05
        rows[7]["fmax_free_ev_a"] = None
        curve = curve_of(rows)
        self.assertEqual(curve["points"][5]["gap_reason"], "fmax_exceeds_tolerance")
        self.assertEqual(curve["points"][7]["gap_reason"], "fmax_not_supplied")
        self.assertIn("convergence_label_overridden", curve["points"][5]["flags"])
        self.assertIn("convergence_label_overridden", curve["flags"])
        relaxed = curve_of(rows, require_fmax=False)
        self.assertTrue(relaxed["points"][7]["accepted"])
        self.assertFalse(relaxed["points"][5]["accepted"])

    def test_points_differing_from_the_zero_reference_become_gaps(self) -> None:
        rows = make_rows(GRID, uber, composition={"Ti": 2, "N": 2}, settings_id="s1", boundary_id="b1")
        rows[4]["composition"] = {"Ti": 2, "N": 1}
        rows[6]["settings_id"] = "s2"
        curve = curve_of(rows)
        self.assertEqual(curve["points"][4]["gap_reason"], "composition_differs_from_zero_reference")
        self.assertEqual(curve["points"][6]["gap_reason"], "settings_id_differs_from_zero_reference")
        self.assertEqual(curve["reference_checks"], {"composition": "mismatch", "boundary_id": "ok", "settings_id": "mismatch"})
        undeclared = curve_of(make_rows(GRID, uber))
        self.assertEqual(undeclared["reference_checks"]["composition"], "not_declared")
        self.assertIn("composition_not_declared", undeclared["flags"])

    def test_abrupt_change_gives_interval_and_failure(self) -> None:
        openings = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.3, 1.6]
        snap = 0.55

        def energy(d: float) -> float:  # elastic loading, then a snap to a separated state
            return 0.5 * 0.4 * d * d if d < snap else 0.03

        rows = make_rows(openings, energy)
        for row in rows:
            d = row["opening_per_plane_a"]
            row["measured_local_opening_a"] = 0.2 * d if d < snap else d + 0.5
            row["failure_site"] = "seam_A"
        curve = curve_of(rows)
        self.assertEqual(len(curve["abrupt_changes"]), 1)
        change = curve["abrupt_changes"][0]
        self.assertEqual(change["opening_a"], [0.5, 0.6])
        self.assertEqual(change["reasons"], ["energy_drop", "local_opening_jump"])
        self.assertIn("abrupt_configuration_change", curve["flags"])
        self.assertFalse(curve["peak"]["resolved"])
        self.assertEqual(curve["peak"]["reason"], "maximum_adjacent_to_abrupt_change")
        # The stencil at d = 0.5 is one-sided: it does not reach across the snap.
        self.assertEqual(curve["points"][5]["traction_stencil"], "backward3")
        self.assertAlmostEqual(curve["points"][5]["traction_ev_a3"], 0.4 * 0.5, places=12)
        failure = curve["failure"]
        self.assertTrue(failure["resolved"])
        self.assertEqual(failure["criterion"], "abrupt_change")
        self.assertEqual(failure["opening_a"], [0.5, 0.6])
        self.assertAlmostEqual(failure["measured_local_opening_a"][0], 0.1)
        self.assertAlmostEqual(failure["measured_local_opening_a"][1], 1.1)
        self.assertEqual(failure["failure_site"], "seam_A")
        self.assertTrue(curve["work_of_separation"]["reported"])
        self.assertAlmostEqual(curve["work_of_separation"]["work_of_separation_j_m2"], 0.03 * EV_A2_TO_J_M2)
        # The same plateau over too short a span of openings is not accepted.
        short = curve_of(rows[:11])
        self.assertEqual(short["work_of_separation"]["reason"], "plateau_span_too_short")

    def test_configuration_tag_change_is_reported(self) -> None:
        rows = make_rows(GRID, uber)
        for row in rows:
            row["configuration_tag"] = "bonded" if row["opening_per_plane_a"] < 1.2 else "separated"
        curve = curve_of(rows)
        self.assertEqual(curve["abrupt_changes"][0]["opening_a"], [1.15, 1.3])
        self.assertEqual(curve["abrupt_changes"][0]["reasons"], ["configuration_tag_change"])

    def test_same_opening_twice_is_rejected(self) -> None:
        rows = make_rows([0.0, 0.1, 0.1], uber)
        with self.assertRaises(SafetyError):
            curve_of(rows)


class GripForceTests(unittest.TestCase):
    def test_fixed_cell_grip_forces_agree_and_wrong_sign_is_flagged(self) -> None:
        openings = [0.0, 0.05, 0.12, 0.2, 0.3, 0.4, 0.55, 0.7, 0.8, 0.9, 1.05, 1.2]

        def rows_with(sign: float, grid=openings):
            rows = make_rows(grid, uber)
            for row in rows:
                d = row["opening_per_plane_a"]
                row["cell_a"] = CELL.tolist()  # vacuum cell: fixed along the path
                pull = sign * AREA * uber_traction(d)  # dE/dd = A T = -F_upper . z
                row["grips"] = [
                    {"id": "upper", "displacement_a": [0.0, 0.0, d], "force_ev_a": [0.01, 0.0, -pull]},
                    {"id": "lower", "displacement_a": [0.0, 0.0, 0.0], "force_ev_a": [-0.01, 0.0, pull]},
                ]
            return rows

        good = curve_of(rows_with(1.0))
        self.assertEqual(good["force_check"]["intervals_checked"], len(openings) - 1)
        self.assertEqual(good["force_check"]["disagree"], 0)
        self.assertEqual(good["intervals"][0]["force_check"]["relation"], "fixed_cell")
        self.assertLess(good["force_check"]["max_abs_difference_gpa"], 0.1)
        bad = curve_of(rows_with(-1.0))
        self.assertGreater(bad["force_check"]["disagree"], 0)
        self.assertIn("grip_force_disagrees_with_energy_slope", bad["flags"])
        # Intervals next to the largest force traction are never blamed; the rest of a wrong-sign path is.
        self.assertGreaterEqual(bad["force_check"]["disagree_unexplained"], bad["force_check"]["disagree"] - 2)
        # Correct forces on a grid too coarse for the trapezoid: the disagreement is labelled, not blamed.
        coarse = curve_of(rows_with(1.0, [0.0, 0.5, 1.1, 2.0, 3.5, 6.0]))
        self.assertGreater(coarse["force_check"]["disagree"], 0)
        self.assertEqual(coarse["force_check"]["disagree_unexplained"], 0)
        self.assertNotIn("grip_force_disagrees_with_energy_slope", coarse["flags"])
        self.assertIn("grip_force_disagreement_spans_failure_or_curvature", coarse["flags"])
        # A small steady force on the flat tail gets its own label, not "unexplained".
        tail = rows_with(1.0, [*openings, 6.0, 7.0, 8.0])
        for row in tail[-3:]:
            row["grips"][0]["force_ev_a"][2] -= AREA * 0.2 / 160.2176634
        tail_curve = curve_of(tail)
        self.assertEqual(tail_curve["force_check"]["disagree_flat_energy_small_traction"], 2)
        self.assertIn("grip_force_small_on_flat_energy", tail_curve["flags"])

    @staticmethod
    def _two_seam_rows(openings, *, with_stress=True, freeze_cell=False):
        """Two atoms, two Morse seams in a periodic tilted cell; only seam 1 opens (c -> c + d)."""

        cell0 = np.array([[3.0, 0.0, 0.0], [0.5, 3.0, 0.0], [0.4, 0.3, 6.0]])
        r_a = np.array([0.3, 0.2, 1.0])
        v1_0 = np.array([0.2, 0.1, 2.0])
        depth, width, r0 = 1.0, 1.0, float(np.linalg.norm(v1_0))

        def phi(r):
            return depth * ((1 - math.exp(-width * (r - r0))) ** 2 - 1)

        def dphi(r):
            return 2 * depth * width * (1 - math.exp(-width * (r - r0))) * math.exp(-width * (r - r0))

        rows = []
        for index, d in enumerate(openings):
            cell = cell0.copy()
            cell[2, 2] += d
            v1 = v1_0 + np.array([0.0, 0.0, d])
            r_b = r_a + v1
            v2 = cell[2] + r_a - r_b  # constant along the path, and strained (|v2| != r0)
            r1, r2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            force_b = -dphi(r1) * v1 / r1 + dphi(r2) * v2 / r2
            volume = abs(float(np.linalg.det(cell)))
            virial = (dphi(r1) * np.outer(v1, v1) / r1 + dphi(r2) * np.outer(v2, v2) / r2) / volume
            printed = -virial / KBAR_TO_EV_A3
            rows.append(
                {
                    "path_id": "two_seam",
                    "backend": "dft",
                    "member_id": "m0",
                    "point_id": f"p{index:02d}",
                    "opening_per_plane_a": d,
                    "grip_displacement_a": d,
                    "n_active_planes": 1,
                    "cell_a": (cell0 if freeze_cell else cell).tolist(),
                    "energy_ev": phi(r1) + phi(r2),
                    "convergence": "converged",
                    "fmax_free_ev_a": 0.0,
                    "boundary_id": "grips_fixed_xyz_c_plus_d",
                    "stress_kbar": [
                        printed[0, 0], printed[1, 1], printed[2, 2], printed[0, 1], printed[1, 2], printed[2, 0],
                    ] if with_stress else None,
                    "grips": [
                        {
                            "id": "moving", "displacement_a": [0.0, 0.0, d], "force_ev_a": force_b.tolist(),
                            "force_moment_ev": np.outer(force_b, r_b).tolist(),
                        },
                        {
                            "id": "fixed", "displacement_a": [0.0, 0.0, 0.0], "force_ev_a": (-force_b).tolist(),
                            "force_moment_ev": np.outer(-force_b, r_a).tolist(),
                        },
                    ],
                    "structure_ref": f"two_seam/p{index:02d}",
                }
            )
        return rows

    def test_variable_cell_relation_needs_stress_and_force_moments(self) -> None:
        openings = [0.0, 0.04, 0.1, 0.15, 0.22, 0.3, 0.36, 0.45, 0.55, 0.62, 0.7]
        curve = curve_of(self._two_seam_rows(openings))
        self.assertEqual(curve["status"], "ok")
        self.assertEqual(curve["force_check"]["status_counts"], {"agree": len(openings) - 1})
        self.assertEqual(curve["intervals"][0]["force_check"]["relation"], "variable_cell")
        self.assertLess(curve["force_check"]["max_abs_difference_gpa"], 0.05)
        # Force-derived node tractions are exact for this model: dE/dd = phi'(r1) v1z / r1.
        v1_0, area = np.array([0.2, 0.1, 2.0]), 9.0
        r0 = float(np.linalg.norm(v1_0))
        for point in curve["points"]:
            r1 = float(np.linalg.norm(v1_0 + np.array([0.0, 0.0, point["opening_per_plane_a"]])))
            exact = 2 * (1 - math.exp(-(r1 - r0))) * math.exp(-(r1 - r0)) * (2.0 + point["opening_per_plane_a"]) / r1
            self.assertAlmostEqual(point["force_traction_ev_a3"], exact / area, places=9)
        best = max(curve["points"], key=lambda point: point["force_traction_gpa"])
        self.assertEqual(curve["peak"]["largest_force_traction_point_id"], best["point_id"])
        self.assertAlmostEqual(curve["peak"]["largest_force_traction_gpa"], best["force_traction_gpa"])
        # The path starts at the zero-traction opening, so d_star is not bracketed ...
        self.assertIsNone(curve["zero_traction"]["d_star_a"])
        self.assertIsNone(curve["zero_traction"]["d_star_from_t_gen_a"])
        # ... until points on the compressive side are added; both estimates then find d = 0.
        wider = curve_of(self._two_seam_rows([-0.3, -0.2, -0.1, -0.04, *openings]))
        self.assertEqual(wider["force_check"]["disagree"], 0)
        self.assertAlmostEqual(wider["zero_traction"]["d_star_a"], 0.0, delta=0.005)
        self.assertAlmostEqual(wider["zero_traction"]["d_star_from_t_gen_a"], 0.0, delta=0.005)
        # Without the stress the check is declined, not run with the fixed-cell formula.
        declined = curve_of(self._two_seam_rows(openings, with_stress=False))
        self.assertTrue(all(point["force_traction_gpa"] is None for point in declined["points"]))
        self.assertEqual(
            declined["force_check"]["status_counts"],
            {"not_applicable_variable_cell_needs_stress_and_force_moments": len(openings) - 1},
        )
        # The grip forces alone (cell reported as fixed) do not reproduce the slope.
        naive = curve_of(self._two_seam_rows(openings, freeze_cell=True))
        self.assertGreater(naive["force_check"]["disagree"], 0)


class CommitteeTests(unittest.TestCase):
    def _rows(self):
        rows = make_rows(GRID, uber)
        scales = {"seed1": 0.9, "seed2": 1.0, "seed3": 1.1}
        for member, scale in scales.items():
            rows += make_rows(GRID, lambda d, s=scale: s * uber(d), backend="mace", member_id=member)
            reference_geometry = make_rows(
                GRID, lambda d, s=scale: (s + 0.05) * uber(d), backend="mace", member_id=member,
                geometry_source="reference_geometry",
            )
            for row in reference_geometry:
                row["reference_point_id"] = row["point_id"]
                row["fmax_free_ev_a"] = None  # single points: free-atom forces are not relaxed
            rows += reference_geometry
        return rows

    def test_spread_and_reference_error_are_separate(self) -> None:
        result = analyze_points(normalized(self._rows()))
        self.assertEqual(len(result["curves"]), 7)
        groups = {(g["backend"], g["geometry_source"]): g for g in result["backends"]}
        self.assertEqual(set(groups), {("dft", "own_path"), ("mace", "own_path"), ("mace", "reference_geometry")})
        w_ref = W * EV_A2_TO_J_M2
        own = groups[("mace", "own_path")]
        stat = own["scalars"]["work_of_separation_j_m2"]
        self.assertEqual(stat["n_members"], 3)
        self.assertAlmostEqual(stat["mean"], w_ref, delta=0.001)
        self.assertAlmostEqual(stat["spread"], 0.1 * w_ref, delta=0.001)
        delta = own["delta_vs_reference"]
        self.assertEqual(delta["comparison"], "own_relaxed_path")
        self.assertAlmostEqual(
            delta["scalars"]["work_of_separation_j_m2"]["committee_mean_minus_reference"], 0.0, delta=1e-9
        )
        self.assertAlmostEqual(
            delta["scalars"]["work_of_separation_j_m2"]["members_minus_reference"]["seed3"], 0.1 * w_ref, delta=0.001
        )
        fixed = groups[("mace", "reference_geometry")]
        self.assertEqual(fixed["delta_vs_reference"]["comparison"], "identical_geometry")
        self.assertAlmostEqual(
            fixed["delta_vs_reference"]["scalars"]["work_of_separation_j_m2"]["committee_mean_minus_reference"],
            0.05 * w_ref, delta=0.001,
        )
        self.assertEqual(fixed["delta_vs_reference"]["energy_j_m2"]["n_points"], len(GRID))
        self.assertGreater(fixed["delta_vs_reference"]["traction_gpa"]["max_abs"], 0.0)
        # A single-member backend has no spread; the reference has no delta against itself.
        self.assertIsNone(groups[("dft", "own_path")]["scalars"]["peak_traction_gpa"]["spread"])
        self.assertIsNone(groups[("dft", "own_path")]["delta_vs_reference"])
        point = own["pointwise"][GRID.index(1.0)]
        self.assertEqual(point["energy_n_available"], 3)
        self.assertAlmostEqual(point["energy_spread_j_m2"], 0.1 * uber(1.0) * EV_A2_TO_J_M2, places=9)

    def test_reference_geometry_rows_follow_the_reference_points(self) -> None:
        rows = self._rows()
        gap = GRID.index(2.0)
        for row in rows:
            if row["backend"] == "dft" and row["point_id"] == f"p{gap:02d}":
                row["convergence"] = "failed"
        result = analyze_points(normalized(rows))
        for curve in result["curves"]:
            point = curve["points"][gap]
            if curve["backend"] == "dft":
                self.assertEqual(point["gap_reason"], "failed")
            elif curve["geometry_source"] == "reference_geometry":
                self.assertEqual(point["gap_reason"], "reference_point_not_accepted")
            else:
                self.assertTrue(point["accepted"])


class EntryPointTests(unittest.TestCase):
    def _write(self, root: Path, rows, **manifest_extra) -> Path:
        points = root / "points.jsonl"
        points.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        manifest = {
            "schema": MANIFEST_SCHEMA,
            "points": "points.jsonl",
            "points_sha256": hashlib.sha256(points.read_bytes()).hexdigest(),
            "reference_backend": "dft",
            "tolerances": {"failure_traction_fraction": 0.1},
            **manifest_extra,
        }
        target = root / "manifest.json"
        target.write_text(json.dumps(manifest), encoding="utf-8")
        return target

    def test_cli_writes_table_plots_and_regeneration_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = make_rows(GRID, uber, protocol="chain", plane_spacing_growth_a=[0.1, 0.2])
            rows += make_rows([0.0, 0.1, 0.25, 0.4], uber, path_id="short")
            manifest = self._write(root, rows)
            out = root / "out"
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                self.assertEqual(main(["validate", "normal-opening", str(manifest), str(out)]), 0)
            summary = json.loads(buffer.getvalue())
            self.assertEqual(len(summary["curves"]), 2)
            for name in (
                "normal_opening.json", "normal_opening.md", "normal_opening_points.csv",
                "normal_opening_curves.csv", "normal_opening_energy.png", "normal_opening_energy.svg",
                "normal_opening_traction.png", "normal_opening_traction.svg",
            ):
                self.assertTrue((out / name).is_file(), name)
            payload = json.loads((out / "normal_opening.json").read_text(encoding="utf-8"))
            self.assertIn("iface validate normal-opening", payload["regenerate_command"])
            self.assertEqual(payload["provenance"]["points_sha256"], hashlib.sha256((root / "points.jsonl").read_bytes()).hexdigest())
            self.assertEqual(len(payload["provenance"]["manifest_sha256"]), 64)
            self.assertIn("code_revision_not_pinned", payload["flags"])
            self.assertEqual(payload["tolerances"]["failure_traction_fraction"], 0.1)
            self.assertEqual(payload["curves"][0]["failure"]["traction_fraction_source"], "manifest")
            with (out / "normal_opening_points.csv").open(encoding="utf-8", newline="") as handle:
                table = list(csv.DictReader(handle))
            self.assertEqual(len(table), len(rows))
            self.assertEqual(table[3]["structure_ref"], rows[3]["structure_ref"])
            # Fields the tool does not know pass through to the JSON and the table.
            self.assertEqual(payload["curves"][0]["points"][3]["extra"], {"protocol": "chain", "plane_spacing_growth_a": [0.1, 0.2]})
            self.assertEqual(table[3]["extra.protocol"], "chain")
            self.assertEqual(json.loads(table[3]["extra.plane_spacing_growth_a"]), [0.1, 0.2])
            self.assertEqual(table[-1]["extra.protocol"], "")
            self.assertAlmostEqual(float(table[9]["traction_gpa"]), payload["curves"][0]["points"][9]["traction_gpa"])
            with (out / "normal_opening_curves.csv").open(encoding="utf-8", newline="") as handle:
                curves = {row["path_id"]: row for row in csv.DictReader(handle)}
            self.assertEqual(curves["p"]["peak_resolved"], "True")
            self.assertEqual(curves["short"]["peak_reason"], "maximum_at_path_end")
            self.assertEqual(curves["short"]["work_of_separation_j_m2"], "")
            self.assertIn("Regenerate with", (out / "normal_opening.md").read_text(encoding="utf-8"))

    def test_pins_are_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._write(root, make_rows(GRID, uber), interfaceforge_revision="0" * 40)
            payload = analyze_normal_opening(manifest)
            self.assertIn("code_revision_differs_from_pin", payload["flags"])
            with self.assertRaises(SafetyError):
                analyze_normal_opening(manifest, strict_revision=True)
            with (root / "points.jsonl").open("a", encoding="utf-8") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(SafetyError, "sha256"):
                analyze_normal_opening(manifest)

    def test_bare_points_file_and_bad_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write(root, make_rows(GRID, uber))
            payload = analyze_normal_opening(root / "points.jsonl")
            self.assertIn("no_manifest_defaults_used", payload["flags"])
            outputs = write_reports(payload, root / "out", plots=False)
            self.assertNotIn("normal_opening_energy_png", outputs)
            bad = make_rows([0.0, 0.1], uber)
            bad[1]["convergence"] = "done"
            (root / "bad.jsonl").write_text("".join(json.dumps(row) + "\n" for row in bad), encoding="utf-8")
            with self.assertRaisesRegex(SafetyError, "bad.jsonl:2"):
                analyze_normal_opening(root / "bad.jsonl")
            with self.assertRaisesRegex(SafetyError, "Unknown tolerance"):
                analyze_points(normalized(make_rows(GRID, uber)), tolerances={"plateau": 1})


if __name__ == "__main__":
    unittest.main()
