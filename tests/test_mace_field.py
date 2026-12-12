"""Offline tests for the finite-field MACE-Field workflow (no torch / MACE / GPU needed)."""
from __future__ import annotations

import copy
import itertools
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from interfaceforge import field_response as fr
from interfaceforge import mace_field as mf
from interfaceforge.errors import ConfigurationError, DependencyError, SafetyError

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "mace-field"
CHARGES = {"Ba": 2.0, "Ti": 4.0, "O": -2.0, "Hf": 4.0}


class PairFieldModel:
    """Analytic O(3)-invariant periodic model with a fixed-charge field term.

    G(R, E) = Σ_pairs A (rc − d)² − E·Σ q_i r_i − ½ α Ω |E|²   (eV, E in V/Å)
    so dipole = Σ q_i r_i + α Ω E, F_i = −∂G/∂r_i, Born charges Z_i = q_i·1.
    Used only to test bookkeeping, never as a physical model.
    """

    backend = "analytic-mock"

    def __init__(self, a=0.7, rc=3.2, alpha=0.05, permute_field=False, head="mock"):
        self.a, self.rc, self.alpha, self.permute = a, rc, alpha, permute_field
        self.dtype = "float64"
        self.versions = {"mock": "1"}
        self.model_card = {"class": "Mock", "atomic_numbers": [8, 22, 56, 72], "selected_head": head,
                           "num_interactions": 2, "field_modules": ["field_feats"]}
        self._cache = None
        self.calls = 0

    def _pair(self, frame):
        cell, pos = frame.cell, frame.positions
        energy, forces = 0.0, np.zeros_like(pos)
        n = len(pos)
        reach = [int(np.ceil(self.rc / (frame.volume / np.linalg.norm(np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3])))))
                 for k in range(3)]
        shifts = [np.array(s) @ cell for s in itertools.product(*[range(-r, r + 1) for r in reach])]
        for i in range(n):
            for j in range(n):
                for s in shifts:
                    if i == j and not np.any(s):
                        continue
                    d = pos[j] + s - pos[i]
                    r = np.linalg.norm(d)
                    if r < self.rc:
                        energy += 0.5 * self.a * (self.rc - r) ** 2
                        forces[i] -= 2 * self.a * (self.rc - r) * d / r  # ordered pairs: each unordered pair twice
        return energy, forces

    def evaluate(self, frame, field, reset=True):
        key = frame.positions.tobytes()
        if not reset and self._cache is not None and self._cache[0] == key:
            return copy.deepcopy(self._cache[1])  # mimic upstream stale-field cache hazard
        self.calls += 1
        e = np.asarray(field, dtype=float)
        e_model = e[[1, 0, 2]] if self.permute else e
        q = np.array([CHARGES[s] for s in frame.species])
        energy, forces = self._pair(frame)
        dip = (q[:, None] * frame.positions).sum(0) + self.alpha * frame.volume * e
        energy += -e_model @ (q[:, None] * frame.positions).sum(0) - 0.5 * self.alpha * frame.volume * e @ e
        forces = forces + q[:, None] * e_model[None, :]
        out = {"energy": energy, "forces": forces, "stress": np.zeros(6), "polarization": dip / frame.volume,
               "becs": np.tile(np.eye(3).ravel(), (frame.natoms, 1)) * q[:, None]}
        self._cache = (key, copy.deepcopy(out))
        return out


def bto():
    data = json.loads((EXAMPLE / "structures" / "BaTiO3_P4mm_mp-5986.json").read_text())
    return fr.frame_from_structure_dict("BTO", data)


def evaluator(model, frame):
    def ev(pos, field):
        f = fr.Frame(frame.frame_id, frame.species, frame.cell, pos)
        raw = model.evaluate(f, field)
        return {"energy": raw["energy"], "forces": raw["forces"], "dipole": raw["polarization"] * f.volume}
    return ev


class UnitsTest(unittest.TestCase):
    def test_field_and_polarization_units(self):
        self.assertAlmostEqual(fr.field_v_per_a_to_mv_per_cm(0.001), 0.1)
        self.assertAlmostEqual(fr.field_v_per_a_to_mv_per_cm(0.003), 0.3)
        p = fr.polarization_from_dipole([0.0, 0.0, 2.0], 64.0)
        np.testing.assert_allclose(p, [0, 0, 2 / 64])
        np.testing.assert_allclose(fr.e_per_a2_to_c_per_m2(1.0), 16.02176634)

    def test_dipole_divided_by_volume_exactly_once(self):
        frame = bto()
        rec = fr.normalize_record(frame, [0, 0, 0], {"energy": 1.0, "dipole": [0, 0, 3.0]}, backend="lammps",
                                  model=None, precision="float64", run_id="r")
        self.assertAlmostEqual(rec["polarization_e_per_A2"][2], 3.0 / frame.volume)
        rec2 = fr.normalize_record(frame, [0, 0, 0], {"energy": 1.0, "polarization": [0, 0, 3.0 / frame.volume]},
                                   backend="ase", model=None, precision="float64", run_id="r")
        self.assertAlmostEqual(rec2["dipole_eA"][2], 3.0)

    def test_vasp_stress_sign_and_order(self):
        voigt = fr.vasp_stress_to_voigt([10, 20, 30, 1, 2, 3])  # XX YY ZZ XY YZ ZX (kB, compressive +)
        np.testing.assert_allclose(voigt, -np.array([10, 20, 30, 2, 3, 1]) / 1602.1766208)
        np.testing.assert_allclose(fr.full_to_voigt([[1, 6, 5], [6, 2, 4], [5, 4, 3]]), [1, 2, 3, 4, 5, 6])

    def test_missing_quantities_are_null_with_reason(self):
        rec = fr.normalize_record(bto(), [0, 0, 0], {"energy": 1.0}, backend="vasp", model=None,
                                  precision="float64", run_id="r", missing={"stress": "ISIF=0"})
        self.assertIsNone(rec["forces_eV_per_A"])
        self.assertEqual(rec["missing"]["stress"], "ISIF=0")
        self.assertIn("forces", rec["missing"])
        self.assertIsNone(rec["polarization_C_per_m2"])


class GeometryTest(unittest.TestCase):
    def test_polar_axis_from_symmetry(self):
        c4 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        mx = np.diag([-1, 1, 1])
        group = [np.linalg.matrix_power(c4, k) @ m for k in range(4) for m in (np.eye(3), mx)]
        np.testing.assert_allclose(fr.polar_axis_from_rotations(group, np.diag([4, 4, 4.1])), [0, 0, 1], atol=1e-12)
        self.assertIsNone(fr.polar_axis_from_rotations([np.eye(3), -np.eye(3)], np.eye(3)))

    def test_branch_difference_removes_quanta(self):
        cell = np.diag([4.0, 4.0, 4.0])
        q = fr.polarization_quanta(cell)
        dp, amb = fr.branch_difference(np.array([0, 0, 0.001]) + q[2], [0, 0, 0], cell)
        np.testing.assert_allclose(dp, [0, 0, 0.001], atol=1e-12)
        self.assertFalse(amb)
        _, amb = fr.branch_difference(0.4 * q[2], [0, 0, 0], cell)
        self.assertTrue(amb)

    def test_hash_detects_geometry_and_species_order(self):
        frame = bto()
        moved = fr.displace(frame, 0.01, 3)
        self.assertNotEqual(frame.structure_hash(), moved.structure_hash())
        self.assertEqual(moved.parent_hash, frame.structure_hash())
        swapped = fr.Frame("x", frame.species[::-1], frame.cell, frame.positions)
        self.assertNotEqual(swapped.structure_hash(), frame.structure_hash())
        with self.assertRaises(SafetyError):
            fr.Frame.from_dict({**frame.to_dict(), "positions": moved.positions.tolist()})


class ResponseTest(unittest.TestCase):
    def setUp(self):
        self.model = PairFieldModel()
        self.frame = fr.displace(bto(), 0.03, 2)

    def test_field_reversal_and_domain_mapping(self):
        e = np.array([0, 0, 0.003])
        a_plus = self.model.evaluate(self.frame, e)
        a_minus = self.model.evaluate(self.frame, -e)
        inv = fr.invert_domain(self.frame)
        b_plus = self.model.evaluate(inv, e)
        np.testing.assert_allclose(b_plus["forces"], -a_minus["forces"], atol=1e-10)
        # Zero-field enthalpy is inversion invariant (field term differs only by wrapped quanta).
        self.assertAlmostEqual(self.model.evaluate(inv, 0 * e)["energy"],
                               self.model.evaluate(self.frame, 0 * e)["energy"], places=9)
        odd = fr.field_odd_forces(a_plus["forces"], a_minus["forces"])
        q = np.array([CHARGES[s] for s in self.frame.species])
        np.testing.assert_allclose(odd / 0.003, fr.born_projection(np.einsum("i,ab->iab", q, np.eye(3)), e))

    def test_replication_scales_dipole_and_keeps_polarization(self):
        rep, parent = fr.replicate(self.frame, [1, 1, 2])
        e = np.array([0.001, 0.002, 0.003])
        one, two = self.model.evaluate(self.frame, e), self.model.evaluate(rep, e)
        np.testing.assert_allclose(two["forces"], one["forces"][parent], atol=1e-10)
        zero = np.zeros(3)
        self.assertAlmostEqual(self.model.evaluate(rep, zero)["energy"],
                               2 * self.model.evaluate(self.frame, zero)["energy"], places=9)
        dp1, _ = fr.branch_difference(one["polarization"], self.model.evaluate(self.frame, 0 * e)["polarization"],
                                      self.frame.cell)
        dp2, _ = fr.branch_difference(two["polarization"], self.model.evaluate(rep, 0 * e)["polarization"], rep.cell)
        np.testing.assert_allclose(dp1, dp2, atol=1e-12)

    def test_finite_difference_checks_converge(self):
        ev = evaluator(self.model, self.frame)
        dip = fr.fd_dipole_check(ev, self.frame.positions, [0, 0, 0.001])
        self.assertLess(dip["best_max_abs_diff_eA"], 1e-6)
        force = fr.fd_force_check(ev, self.frame.positions, [0, 0, 0.001], [0, 4])
        self.assertLess(force["best_max_abs_diff_eV_per_A"], 1e-5)

    def test_born_two_ways_catches_component_permutation(self):
        good = fr.born_charges_two_ways(evaluator(self.model, self.frame), self.frame.positions, [0, 1, 2])
        self.assertLess(good["max_abs_diff_e"], 1e-6)
        np.testing.assert_allclose(fr.acoustic_sum_rule(
            fr.born_charges_two_ways(evaluator(self.model, self.frame), self.frame.positions,
                                     range(5))["Z_from_forces"]), np.zeros((3, 3)), atol=1e-6)
        bad_model = PairFieldModel(permute_field=True)
        bad = fr.born_charges_two_ways(evaluator(bad_model, self.frame), self.frame.positions, [0, 1, 2])
        self.assertGreater(bad["max_abs_diff_e"], 1.0)

    def test_response_metrics_suppress_noise(self):
        m = fr.response_metrics([1e-9, 0], [2e-9, 0], noise=1e-6)
        self.assertIsNone(m["relative_norm_error"])
        self.assertFalse(m["resolved_above_noise"])
        m = fr.response_metrics([1.1, -0.5], [1.0, -0.5], noise=1e-6)
        self.assertAlmostEqual(m["relative_norm_error"], 0.1 / np.sqrt(1.25))
        self.assertTrue(m["sign_agrees"])


class CacheTest(unittest.TestCase):
    def test_field_only_change_needs_reset_and_returns_to_zero(self):
        model = PairFieldModel()
        result = mf.cache_check(model, fr.displace(bto(), 0.02, 1), [0, 0, 0.003])
        self.assertTrue(result["no_reset_returns_stale_zero_field_result"])
        self.assertTrue(result["adapter_reset_ok"])
        self.assertGreater(result["field_changes_forces_max_eV_per_A"], 0)


class MatchingTest(unittest.TestCase):
    def _rec(self, frame, field, sha="a" * 64, head="h", precision="float64"):
        raw = PairFieldModel().evaluate(frame, field)
        return fr.normalize_record(frame, field, raw, backend="x", model={"sha256": sha, "head": head},
                                   precision=precision, run_id="r")

    def test_mismatched_heads_or_checkpoints_refused_for_engine_parity(self):
        frame = bto()
        a = [self._rec(frame, [0, 0, 0.001])]
        with self.assertRaises(SafetyError):
            fr.match_records(a, [self._rec(frame, [0, 0, 0.001], head="other")], require_same_model=True)
        with self.assertRaises(SafetyError):
            fr.match_records(a, [self._rec(frame, [0, 0, 0.001], sha="b" * 64)], require_same_model=True)
        pairs, _ = fr.match_records(a, [self._rec(frame, [0, 0, 0.001])], require_same_model=True)
        self.assertEqual(fr.engine_parity_gate(pairs)["state"], "pass")

    def test_mismatched_frames_and_fields(self):
        frame = bto()
        moved = fr.displace(frame, 0.01, 1, frame_id="BTO")  # same id, different geometry
        with self.assertRaises(SafetyError):
            fr.match_records([self._rec(frame, [0, 0, 0.001])], [self._rec(moved, [0, 0, 0.001])])
        pairs, unmatched = fr.match_records([self._rec(frame, [0, 0, 0.001])], [self._rec(frame, [0, 0, -0.001])])
        self.assertEqual(pairs, [])
        self.assertEqual(unmatched[0]["reason"], "no candidate at this field")

    def test_parity_gate_fails_outside_tolerance_and_needs_fp64(self):
        frame = bto()
        a, b = self._rec(frame, [0, 0, 0]), self._rec(frame, [0, 0, 0])
        b["forces_eV_per_A"][0][0] += 1e-5
        self.assertEqual(fr.engine_parity_gate([(a, b)])["state"], "fail")
        self.assertEqual(fr.engine_parity_gate([(a, self._rec(frame, [0, 0, 0], precision="float32"))])["state"],
                         "not_run")
        self.assertEqual(fr.engine_parity_gate([])["state"], "not_run")

    def test_response_gate_states(self):
        good = fr.response_metrics([1.0, 0.1], [1.0, 0.12], noise=1e-3)
        wrong_sign = fr.response_metrics([-1.0, 0.0], [1.0, 0.0], noise=1e-3)
        weak = fr.response_metrics([1e-6, 0], [1e-6, 0], noise=1e-3)
        self.assertEqual(fr.response_gate({"Pca21": {"forces_odd": good, "delta_p": good}})["state"], "pass")
        self.assertEqual(fr.response_gate({"Pca21": {"forces_odd": wrong_sign, "delta_p": good}})["state"], "fail")
        self.assertEqual(fr.response_gate({"Pca21": {"forces_odd": weak, "delta_p": good}})["state"], "inconclusive")
        self.assertEqual(fr.response_gate({})["state"], "not_run")


class WorkflowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        shutil.copytree(EXAMPLE / "structures", self.tmp / "structures")
        profile = yaml.safe_load((EXAMPLE / "profile.yaml").read_text())
        self.model = self.tmp / "fake.model"
        self.model.write_bytes(b"not a real checkpoint")
        sha = fr.sha256_file(self.model)
        for entry in profile["models"].values():
            entry["path"] = str(self.model)
            entry["sha256"] = sha
        profile["environment"] = {}
        profile["systems"] = [s for s in profile["systems"] if s["id"] in {"BTO_P4mm", "HfO2_P42nmc"}]
        profile["dft_reference"] = {"systems": ["HfO2_P42nmc"]}
        self.profile = self.tmp / "profile.yaml"
        self.profile.write_text(yaml.safe_dump(profile))

    def _prepare(self):
        return mf.prepare(self.profile, self.tmp / "prep")

    def test_prepare_is_offline_and_reports_missing_models(self):
        profile = yaml.safe_load(self.profile.read_text())
        profile["models"]["bto_control"]["path"] = "${NOT_SET_ANYWHERE}/x.model"
        self.profile.write_text(yaml.safe_dump(profile))
        manifest = self._prepare()
        self.assertIn("model:bto_control", manifest["missing_resources"])
        self.assertTrue(manifest["dry_run"])
        plan = json.loads((self.tmp / "prep" / "plan.json").read_text())
        labels = {t["field_label"] for t in plan["tasks"] if t["frame_id"] == "BTO_P4mm"}
        self.assertTrue({"E0", "polar_p0.001", "polar_m0.001", "polar_p0.003", "nonaxial_p0.001", "x_m0.001"}
                        <= labels)
        dft = json.loads((self.tmp / "prep" / "dft_plan" / "reference_jobs.json").read_text())
        self.assertTrue(all(j["status"].startswith("planned") for j in dft["jobs"]))
        self.assertTrue(all("POTCAR" not in p.name for p in (self.tmp / "prep").rglob("*")))
        incar = next(j["incar_text"] for j in dft["jobs"] if j["field_V_per_A"] and j["kind"] == "field")
        self.assertIn("EFIELD_PEAD", incar)
        self.assertIn("LCALCPOL = .TRUE.", incar)
        self.assertNotIn("LDIPOL", incar)
        with self.assertRaises(SafetyError):
            self._prepare()  # non-empty output without --force

    def test_unsupported_models_rejected(self):
        for patch in ({"model_type": "MACE"}, {"emulate_field_with_fixed_charges": True}):
            profile = yaml.safe_load(self.profile.read_text())
            profile["models"]["bto_control"].update(patch)
            self.profile.write_text(yaml.safe_dump(profile))
            with self.assertRaises(ConfigurationError):
                mf.load_profile(self.profile)

    def test_species_outside_model_rejected(self):
        profile = yaml.safe_load(self.profile.read_text())
        profile["systems"][1]["model"] = "bto_control"
        self.profile.write_text(yaml.safe_dump(profile))
        with self.assertRaises(ConfigurationError):
            self._prepare()

    def test_evaluate_compare_report_with_mock_backend(self):
        self._prepare()
        prep = self.tmp / "prep"
        run = mf.evaluate(prep, self.tmp / "run_bto", "bto_control", adapter_factory=PairFieldModel)
        self.assertEqual(run["n_records"], len(list((self.tmp / "run_bto" / "records.jsonl").open())))
        diag = json.loads((self.tmp / "run_bto" / "diagnostics.json").read_text())[0]
        self.assertLess(diag["fd_dipole"]["best_max_abs_diff_eA"], 1e-6)
        self.assertLess(diag["born_charges"]["max_abs_diff_e"], 1e-5)
        self.assertTrue(diag["cache"]["adapter_reset_ok"])
        result = mf.compare(prep, [self.tmp / "run_bto"], self.tmp / "cmp")
        sc = result["runs"][run["run_id"]]["self_consistency"]
        self.assertTrue(sc["domain_reversal"])
        self.assertLess(max(c["max_abs_F_B(+E)+F_A(-E)"] for c in sc["domain_reversal"]), 1e-9)
        self.assertLess(max(c["max_abs_force_diff_eV_per_A"] for c in sc["replication"]), 1e-9)
        self.assertLess(max(c["max_abs_dP_diff_e_per_A2"] for c in sc["replication"]), 1e-12)
        self.assertLess(max(c["max_abs_diff_e"] for c in sc["superposition"]), 1e-9)
        self.assertEqual(result["gates"]["gpu_vs_torch"]["state"], "not_run")
        self.assertEqual(result["gates"]["hfo2_response"]["state"], "not_run")
        self.assertTrue((self.tmp / "cmp" / "matched_frames.csv").read_text().startswith("run_id,"))
        rep = mf.report(self.tmp / "cmp", self.tmp / "report")
        self.assertIn("model-only", (self.tmp / "report" / "report.md").read_text().lower())
        manifest = json.loads((self.tmp / "report" / "manifest.json").read_text())
        self.assertIn("report.md", manifest["files"])
        self.assertIn("figure", rep)

    def test_second_head_reuses_tasks_and_parity_refuses_different_head(self):
        self._prepare()
        prep = self.tmp / "prep"
        mf.evaluate(prep, self.tmp / "a", "mh0_dielectric", adapter_factory=lambda: PairFieldModel(head="mp-d"),
                    checks=False)
        mf.evaluate(prep, self.tmp / "b", "mh0_ferroelectric",
                    adapter_factory=lambda: PairFieldModel(head="mp-f"), checks=False)
        with self.assertRaises(SafetyError):
            mf.compare(prep, [self.tmp / "b"], self.tmp / "cmp", parity_against=self.tmp / "a")

    def test_against_dft_reference_contract(self):
        self._prepare()
        prep = self.tmp / "prep"
        mf.evaluate(prep, self.tmp / "m", "mh0_dielectric", adapter_factory=PairFieldModel, checks=False)
        ref = self.tmp / "dft" / "records.jsonl"
        ref.parent.mkdir()
        lines = []
        for line in (self.tmp / "m" / "records.jsonl").read_text().splitlines():
            rec = json.loads(line)
            rec["backend"] = "vasp"
            rec["forces_eV_per_A"] = (np.asarray(rec["forces_eV_per_A"]) * 1.1).tolist()
            lines.append(json.dumps(rec))
        ref.write_text("\n".join(lines) + "\n")
        (ref.parent / "noise.json").write_text(json.dumps({"force_eV_per_A": 1e-5, "polarization_e_per_A2": 1e-7}))
        result = mf.compare(prep, [self.tmp / "m"], self.tmp / "cmp", reference=ref)
        self.assertIn(result["gates"]["hfo2_response"]["state"], {"pass", "fail", "inconclusive"})
        csv_text = (self.tmp / "cmp" / "matched_frames.csv").read_text()
        self.assertIn("dft_Fodd_x", csv_text.splitlines()[0])

    def test_incomplete_run_is_quarantined_and_refused(self):
        self._prepare()

        class Boom(PairFieldModel):
            def evaluate(self, frame, field, reset=True):
                if self.calls > 3:
                    raise RuntimeError("simulated crash")
                return super().evaluate(frame, field, reset)

        with self.assertRaises(RuntimeError):
            mf.evaluate(self.tmp / "prep", self.tmp / "run", "bto_control", adapter_factory=Boom)
        self.assertTrue((self.tmp / "run" / "quarantine" / "records.partial.jsonl").exists())
        self.assertFalse((self.tmp / "run" / "records.jsonl").exists())

    def test_checksum_mismatch_refused(self):
        self._prepare()
        self.model.write_bytes(b"tampered")
        with self.assertRaises(SafetyError):
            mf.evaluate(self.tmp / "prep", self.tmp / "run", "bto_control", adapter_factory=PairFieldModel)


class BackendAvailabilityTest(unittest.TestCase):
    def test_torch_adapter_requires_isolated_env(self):
        try:
            import mace  # noqa: F401
        except ModuleNotFoundError:
            with self.assertRaises(DependencyError):
                mf.TorchMaceField(Path("x.model"), head=None, dtype="float64", device="cpu")
        else:
            self.skipTest("a 'mace' namespace is importable here; adapter import path covered by real runs")

    def test_gpu_backend_skips_explicitly(self):
        if shutil.which("lmp") is None and shutil.which("lmp_kokkos_cuda_mpi") is None:
            self.skipTest("Symmetrix/Kokkos LAMMPS not available: GPU parity is not run here")

    def test_symmetrix_precheck(self):
        self.assertTrue(mf.symmetrix_precheck({"num_interactions": 2, "field_modules": ["f"]})
                        ["compatible_by_precheck"])
        self.assertFalse(mf.symmetrix_precheck({"num_interactions": 3, "field_modules": ["f"]})
                         ["compatible_by_precheck"])


if __name__ == "__main__":
    unittest.main()
