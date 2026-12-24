from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from interfaceforge.errors import ConfigurationError, SafetyError
from interfaceforge.reference_physics import (
    CHECK_REFERENCE,
    COLLECT_EVIDENCE,
    IMPROVE_MLIP,
    Row,
    decide,
    run_reference_physics,
    write_fixtures,
)
from interfaceforge.reference_physics.core import (
    FIDELITY,
    SENSITIVITY,
    judge,
    load_tolerances,
    unit_factor,
)
from interfaceforge.reference_physics.forces import tiling
from interfaceforge.reference_physics.frames import Frame, verify_pair

VERDICTS = {"pass", "insensitive", "consistent"}


def _rows(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class FixtureRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.config = write_fixtures(cls.root / "fixtures")
        cls.out = cls.root / "results"
        cls.summary = run_reference_physics(cls.config, cls.out)
        cls.metrics = _rows(cls.out / "metrics.csv")
        cls.exclusions = _rows(cls.out / "exclusions.csv")
        cls.manifest = json.loads((cls.out / "manifest.json").read_text(encoding="utf-8"))
        cls.decisions = {(c["system"], d["observable"]): d
                         for c in cls.manifest["checks"] for d in c["decisions"]}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def pick(self, **want: str) -> list[dict[str, str]]:
        return [r for r in self.metrics if all(r[k] == v for k, v in want.items())]

    def variant(self, edit) -> dict:
        config = yaml.safe_load(self.config.read_text(encoding="utf-8"))
        edit(config)
        path = self.config.parent / f"variant_{self._testMethodName}.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        out = self.root / f"out_{self._testMethodName}"
        run_reference_physics(path, out)
        return {"metrics": _rows(out / "metrics.csv"),
                "exclusions": _rows(out / "exclusions.csv"),
                "manifest": json.loads((out / "manifest.json").read_text(encoding="utf-8"))}

    def test_outputs_are_written_and_stamped_synthetic(self) -> None:
        for name in ("manifest.json", "metrics.csv", "exclusions.csv", "worst_frames.csv",
                     "decision.md"):
            self.assertTrue((self.out / name).is_file(), name)
        self.assertEqual({r["evidence"] for r in self.metrics}, {"synthetic"})
        self.assertIn("SYNTHETIC FIXTURE OUTPUT", (self.out / "decision.md").read_text("utf-8"))
        self.assertFalse(self.manifest["launches_jobs"])
        self.assertTrue(all(len(i["sha256"]) == 64 for i in self.manifest["inputs"]))
        self.assertEqual(len(self.manifest["checks"]), 4)
        self.assertTrue(any(p.startswith("pooled_vs_motif") for p in self.manifest["plots"]))

    def test_results_are_never_overwritten(self) -> None:
        with self.assertRaises(SafetyError):
            run_reference_physics(self.config, self.out)

    def test_dry_run_lists_inputs_and_writes_nothing(self) -> None:
        target = self.root / "dry"
        payload = run_reference_physics(self.config, target, dry=True)
        self.assertFalse(target.exists())
        self.assertTrue(payload["ready"])
        missing = run_reference_physics(self.config, target, dry=True,
                                        roots={"unused": "/nowhere"})
        self.assertEqual(missing["roots"], {"unused": "/nowhere"})

    def test_localized_nn_error_is_masked_by_the_pooled_rmse(self) -> None:
        pooled = self.pick(observable="forces:all", metric="force_component_rmse",
                           subset="all_atoms", comparison=FIDELITY)[0]
        motif = self.pick(observable="forces:short_NN=yes", metric="force_component_rmse",
                          subset="all_atoms")[0]
        self.assertEqual(pooled["status"], "pass")
        self.assertEqual(motif["status"], "fail")
        self.assertGreater(float(motif["value"]), 3 * float(pooled["value"]))
        self.assertEqual(motif["n_trajectories"], "4")
        self.assertTrue(motif["ci_low"] and motif["ci_high"])
        weakest = self.manifest["checks"][0]["weakest_supported_motif"]
        self.assertEqual(weakest["group"], "short_NN=yes")
        self.assertEqual(self.decisions["SiN-TiN (synthetic)", "forces:short_NN=yes"]["decision"],
                         IMPROVE_MLIP)
        worst = _rows(self.out / "worst_frames.csv")[0]
        self.assertEqual(worst["species"], "N")
        self.assertIn("nearest_contact_A=1.400", worst["context"])

    def test_mismatched_order_duplicates_and_training_frames_are_excluded(self) -> None:
        reasons = {(r["trajectory"], r["source_frame"]): r["reason"] for r in self.exclusions
                   if r["check"] == "motif_forces"}
        self.assertEqual(reasons["synthetic_ifc_1", "20"], "atom_order_mismatch")
        self.assertEqual(reasons["synthetic_ifc_3", "50"], "in_training_split")
        self.assertIn("duplicate_prediction_key",
                      {r["reason"] for r in self.exclusions if r["trajectory"] == "synthetic_ifc_2"})
        pooled = self.pick(observable="forces:all", metric="force_component_rmse",
                           subset="all_atoms", comparison=FIDELITY)[0]
        self.assertEqual(pooled["n_frames"], "21")
        self.assertIn("trajectory_shared_with_training:11/21", pooled["flags"])

    def test_constrained_atoms_keep_raw_forces_and_mobile_only_is_separate(self) -> None:
        both = {r["subset"]: r for r in self.pick(observable="forces:all",
                                                  metric="force_component_rmse",
                                                  comparison=FIDELITY)}
        self.assertEqual(int(both["all_atoms"]["n_atoms"]), 21 * 72)
        self.assertEqual(int(both["mobile_only"]["n_atoms"]), 21 * 63)

    def test_static_points_do_not_get_a_persistence_statement(self) -> None:
        result = self.variant(lambda c: c["checks"][0].pop("time_ordered"))
        rows = [r for r in result["metrics"] if r["observable"] == "short_NN_persistence"]
        self.assertEqual([r["status"] for r in rows], ["untested"])
        self.assertIn("static points cannot establish stability", rows[0]["detail"])

    def test_missing_comparator_never_produces_a_verdict(self) -> None:
        sensitivity = [r for r in self.metrics if r["comparison"] == SENSITIVITY
                       and r["check"] != "phase_ordering"]
        self.assertTrue(sensitivity)
        self.assertEqual({r["status"] for r in sensitivity}, {"untested"})
        self.assertEqual({r["value"] for r in sensitivity}, {""})
        for (system, _), decision in self.decisions.items():
            if "HfO2" not in system:
                self.assertNotEqual(decision["decision"], "no_action", decision)

        def no_tolerances(config: dict) -> None:
            for check in config["checks"]:
                check.pop("tolerances", None)

        bare = self.variant(no_tolerances)
        self.assertFalse(VERDICTS & {r["status"] for r in bare["metrics"]})
        self.assertFalse({"fail", "sensitive"} & {r["status"] for r in bare["metrics"]})

    def test_perfect_fit_with_reversed_ordering_under_second_xc(self) -> None:
        fidelity = self.pick(check="phase_ordering", comparison=FIDELITY,
                             metric="relative_energy_difference")
        self.assertTrue(fidelity)
        self.assertEqual({r["status"] for r in fidelity}, {"pass"})
        self.assertTrue(all(abs(float(r["value"])) < 1e-6 for r in fidelity))
        ordering = self.pick(observable="phase_ordering", comparison=SENSITIVITY,
                             subset="relaxed")[0]
        self.assertEqual(ordering["status"], "sensitive")
        self.assertIn("reversed", ordering["detail"])
        decision = self.decisions["HfO2 (synthetic)", "phase_ordering"]
        self.assertEqual(decision["decision"], CHECK_REFERENCE)
        self.assertIn("not which reference is right", decision["reason"])
        self.assertIn("missing_phase", {r["reason"] for r in self.exclusions})
        self.assertTrue(any("missing_phase" in r["flags"] for r in self.metrics))
        geometries = {r["subset"] for r in fidelity}
        self.assertEqual(geometries, {"common_volume", "relaxed"})

    def test_tiled_supercell_is_a_control_not_size_evidence(self) -> None:
        self.assertIn("tiled_supercell_control", {r["reason"] for r in self.exclusions})
        control = self.pick(observable="tiling_consistency")
        self.assertEqual({r["status"] for r in control}, {"pass"})
        ratio = self.pick(observable="size_transfer:all", metric="large_over_small")[0]
        self.assertEqual(ratio["status"], "fail")
        self.assertAlmostEqual(float(ratio["value"]), 1.5, delta=0.15)
        self.assertEqual(self.pick(observable="size_coverage", group="large")[0]["value"], "9.0")

        def only_tiled(config: dict) -> None:
            for side in ("reference", "predictions"):
                config["checks"][2]["sets"]["large"][side]["select"] = {
                    "source_run": "tiled_control"}

        result = self.variant(only_tiled)
        rows = [r for r in result["metrics"] if r["observable"] == "size_transfer:all"
                and r["comparison"] == FIDELITY]
        self.assertEqual({r["status"] for r in rows}, {"untested"})
        self.assertIn("missing size coverage", rows[0]["detail"])

    def test_unlike_conditions_block_the_size_verdict(self) -> None:
        def hotter(config: dict) -> None:
            config["checks"][2]["sets"]["large"]["conditions"]["temperature_K"] = 800

        result = self.variant(hotter)
        rows = [r for r in result["metrics"] if r["metric"] == "large_over_small"]
        self.assertEqual({r["status"] for r in rows}, {"untested"})
        self.assertIn("temperature_K", rows[0]["detail"])

    def test_proton_crossing_a_periodic_boundary_keeps_its_bond(self) -> None:
        for role in ("reference", "model"):
            top = self.pick(observable="oh_occupancy:top", group=f"pair_0/{role}/top")[0]
            self.assertAlmostEqual(float(top["value"]), 0.125)
            dynamics = self.pick(observable="oh_occupancy:dynamics", group=f"pair_0/{role}")[0]
            self.assertIn("transitions with hysteresis 0, single threshold 0", dynamics["detail"])
        self.assertEqual(self.pick(observable="oh_occupancy:top", comparison=FIDELITY)[0]["status"],
                         "pass")

    def test_dry_face_gives_no_water_statistic_and_faces_are_separate(self) -> None:
        top = self.pick(observable="water_orientation:top", comparison=FIDELITY)[0]
        bottom = self.pick(observable="water_orientation:bottom", comparison=FIDELITY)[0]
        self.assertEqual(top["status"], "pass")
        self.assertEqual((bottom["status"], bottom["value"]), ("untested", ""))
        self.assertIn("dry slab cannot supply a water statistic", bottom["detail"])
        self.assertIn("sparse:trajectories=1", top["flags"])

    def test_phosphonate_contact_inside_the_hysteresis_band_stays_bound(self) -> None:
        model = self.pick(observable="phosphonate_binding", group="pair_0/model/P0")[0]
        self.assertEqual(float(model["value"]), 1.0)
        self.assertIn("initial denticity 1, 0 transitions", model["detail"])


class Rules(unittest.TestCase):
    def test_tolerance_needs_unit_and_rationale(self) -> None:
        with self.assertRaises(ConfigurationError):
            load_tolerances({"force_component_rmse": {"value": 50, "unit": "meV/Ang"}}, "t")
        tolerances = load_tolerances(
            {"x": {"value": 50, "unit": "meV/Ang", "rationale": "recorded"}}, "t")
        row = Row("s", "c", FIDELITY, "o", "m", 10.0, "eV/Ang")
        with self.assertRaises(ConfigurationError):
            judge(row, tolerances, "x")

    def test_missing_tolerance_measures_and_missing_value_is_untested(self) -> None:
        row = judge(Row("s", "c", FIDELITY, "o", "m", 10.0, "meV/Ang"), {}, "x")
        self.assertEqual(row.status, "measured")
        row = judge(Row("s", "c", FIDELITY, "o", "m", float("nan"), "meV/Ang"), {}, "x")
        self.assertEqual((row.status, row.value), ("untested", None))

    def test_decisions(self) -> None:
        def row(comparison: str, status: str) -> Row:
            return Row("s", "c", comparison, "o", "m", 1.0, "u", status=status)

        self.assertEqual(decide("s", "o", [row(FIDELITY, "fail")]).decision, IMPROVE_MLIP)
        sensitive = decide("s", "o", [row(FIDELITY, "pass"), row(SENSITIVITY, "sensitive")])
        self.assertEqual(sensitive.decision, CHECK_REFERENCE)
        self.assertTrue(any("independent evidence" in m for m in sensitive.missing))
        for rows in ([row(FIDELITY, "pass")], [row(FIDELITY, "untested")],
                     [row(FIDELITY, "pass"), row(FIDELITY, "untested"),
                      row(SENSITIVITY, "insensitive")],
                     [row(FIDELITY, "measured"), row(SENSITIVITY, "insensitive")]):
            self.assertEqual(decide("s", "o", rows).decision, COLLECT_EVIDENCE)

    def test_units_must_be_declared(self) -> None:
        self.assertAlmostEqual(unit_factor("force", "meV/Ang", "t"), 1e-3)
        with self.assertRaises(ConfigurationError):
            unit_factor("force", None, "t")
        with self.assertRaises(ConfigurationError):
            unit_factor("length", "pm", "t")

    def test_verify_pair_reports_the_specific_mismatch(self) -> None:
        cell = np.eye(3) * 5.0
        positions = np.array([[0.0, 0, 0], [1.0, 0, 0], [0, 2.0, 0]])
        symbols = np.array(["Ti", "N", "N"])

        def frame(**change) -> Frame:
            data = dict(key=("c", "t", 0), symbols=symbols, positions=positions, cell=cell,
                        pbc=(True, True, True))
            data.update(change)
            return Frame(**data)

        def reason(**change) -> str | None:
            found = verify_pair(frame(), frame(**change), position_tolerance=1e-4,
                                cell_tolerance=1e-4)
            return found[0] if found else None

        self.assertIsNone(reason())
        self.assertIsNone(reason(positions=positions + [5.0, 0, 0]))  # periodic image
        self.assertEqual(reason(symbols=symbols[[1, 0, 2]]), "atom_order_mismatch")
        self.assertEqual(reason(positions=positions[[0, 2, 1]]), "atom_order_mismatch")
        self.assertEqual(reason(symbols=np.array(["Ti", "N", "O"])), "species_mismatch")
        self.assertEqual(reason(positions=positions + [0.0, 0, 0.3]), "position_mismatch")
        self.assertEqual(reason(cell=cell * 1.01), "cell_mismatch")
        self.assertEqual(reason(pbc=(True, True, False)), "periodicity_mismatch")
        self.assertEqual(reason(symbols=symbols[:2], positions=positions[:2]), "natoms_mismatch")

    def test_tiling_detects_only_exact_supercells(self) -> None:
        rng = np.random.default_rng(0)
        unit = rng.uniform(0, 4, (5, 3))
        shifts = np.array([[i, 0, k] for i in range(2) for k in range(3)]) * [4.0, 0, 4.0]
        positions = np.concatenate([unit + s for s in shifts])
        symbols = np.array(["Pb", "I", "I", "N", "H"] * 6)
        cell = np.diag([8.0, 4.0, 12.0])
        exact = Frame(("c", "t", 0), symbols, positions, cell, (True, True, True))
        self.assertEqual(tiling(exact), (2, 1, 3))
        moved = Frame(("c", "t", 0), symbols, positions + rng.normal(0, 0.05, positions.shape),
                      cell, (True, True, True))
        self.assertEqual(tiling(moved), (1, 1, 1))


if __name__ == "__main__":
    unittest.main()
