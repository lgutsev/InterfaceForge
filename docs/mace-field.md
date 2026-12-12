# Finite-field MACE-Field single points (`iface-mace-field`)

Optional workflow that asks one question at fixed geometry: does a MACE-Field
model resolve the change in forces and polarization when the applied field is
reversed, and does it agree with finite-field DFT? It covers a BaTiO₃ positive
control and an HfO₂ screen (P2₁/c, P4₂/nmc, Pca2₁). Hysteresis, switching paths,
active learning and production MD are out of scope.

Status: **automated-test only** for the workflow code. Model-only CPU results
from 2026-12-12 are in [mace-field-pilot-2026-12-12.md](mace-field-pilot-2026-12-12.md).
No DFT labels exist yet, and no GPU (Symmetrix) run has been made.

## Stages

| stage | needs | does |
|---|---|---|
| `prepare` | NumPy, PyYAML (spglib optional, for `polar_axis: auto`) | Builds frames, the field grid and the task plan; reports missing models/environments; writes a **dry-run** VASP reference plan. Works offline. Never fetches weights or submits jobs. |
| `evaluate` | isolated MACE-Field env | Runs one model+head on every planned (frame, field). Hash-checks the checkpoint, keeps raw calculator output, and runs model-internal sign/units/cache diagnostics. An interrupted run is moved to `quarantine/`. |
| `compare` | NumPy | Matches records by frame id, structure hash and field. Computes field-odd forces, ΔP on a continuous branch, domain-reversal/replication/linearity/superposition checks, and the gates. Writes `matched_frames.csv` and `metrics.json`. |
| `report` | NumPy (matplotlib for the figure) | Writes the gate table, the figure (labelled MODEL ONLY until DFT exists) and a hashed manifest. |

## Environment

`mace-field-torch` installs the Python package `mace`. That **collides with
`mace-torch`**: never put both in one environment. The adapter refuses to run if
both distributions are installed. Pinned CPU environment used for the pilot:

```powershell
micromamba create -y -n macefield -c conda-forge python=3.12 pip
```

```powershell
micromamba run -n macefield python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
```

```powershell
micromamba run -n macefield python -m pip install mace-field-torch==1.1.0 e3nn==0.4.4 ase==3.25.0 "numpy<2.3" pyyaml matplotlib
```

```powershell
micromamba run -n macefield python -m pip install --no-deps -e .
```

`evaluate` writes the resolved versions it actually saw to `run.json`
(`environment.versions`).

`MACE-field-BaTiO3.model` was pickled with the `v1.0` tag code (class
`ScaleShiftFieldMACE`), which mace-field-torch 1.1.0 cannot load. It needs a
second environment built from that commit, whose distribution name is
`mace-torch` 0.3.13. `pip install git+…@v1.0` fails during checkout, so install
from the commit's source archive instead:

```powershell
micromamba create -y -n macefield_v10 -c conda-forge python=3.12 pip
```

```powershell
micromamba run -n macefield_v10 python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
```

```powershell
micromamba run -n macefield_v10 python -m pip install <path to extracted mace-field-0886c7f10bd219e702d2fe39543fd5e6b71a113c> e3nn==0.4.4 ase==3.25.0 "numpy<2.3" pyyaml
```

The legacy API names its output `polarisation` and computes no stress. The
adapter maps the name and records stress as missing.

## Models

Download the release assets yourself, check them, and point
`MACE_FIELD_MODELS` at their folder. Preparation only reports missing files and
never downloads anything.

| profile name | asset (release) | sha256 | head |
|---|---|---|---|
| `bto_control` (`api: legacy-v1.0`) | `MACE-field-BaTiO3.model` (mdi-group/mace-field `v1.0`) | `1c81170725eba2ce26524a9120ab41d273a547651f53473a80949ac22b91c21d` | single head |
| `mh0_dielectric` | `MACEField-MH-0-omat-dielectric.model` (`1.0.2`) | `f92e043aaf2cd8879919db8452503553fe7b608cb749d8d169dd96d4aa094aa2` | `mp-dielectric` |
| `mh0_ferroelectric` | same file | same | `mp-ferroelectric` (`tasks_of: mh0_dielectric`) |

- **License.** Both models are MIT (`LICENSE.md` in mdi-group/mace-field).
- **Training overlap.** Overlap with the evaluated structures is unknown for MH-0 and is recorded in the profile. An evaluation without further fitting does not show that the model handles unseen chemistry.
- **Rejected inputs.** The profile loader rejects ordinary MACE weights (`model_type` other than `MACEField`) and any request to emulate a missing field coupling with fixed charges.
- **Model checks at load time.** The adapter checks the loaded model's class, `atomic_numbers`, `r_max`, `num_interactions`, heads, parameter dtype and field-coupling modules, and stores them in `run.json` (`model_card`).

## Commands

```powershell
$env:MACE_FIELD_MODELS = "D:\MLIP_Foundational_Models\mace-field"
```

```powershell
iface-mace-field prepare examples/mace-field/profile.yaml --out runs/mace_field/prep
```

```powershell
micromamba run -n macefield_v10 iface-mace-field evaluate runs/mace_field/prep --model bto_control --out runs/mace_field/bto_fp64
```

```powershell
micromamba run -n macefield iface-mace-field evaluate runs/mace_field/prep --model mh0_dielectric --out runs/mace_field/mh0_diel_fp64
```

```powershell
iface-mace-field compare runs/mace_field/prep runs/mace_field/bto_fp64 runs/mace_field/mh0_diel_fp64 --out runs/mace_field/compare
```

```powershell
iface-mace-field report runs/mace_field/compare --out runs/mace_field/report
```

Add `--reference dft/records.jsonl` to `compare` once DFT labels exist. Use the
same record contract and put a `noise.json` beside it with
`force_eV_per_A` and `polarization_e_per_A2` noise floors. Add
`--parity-against <torch run>` to compare a second backend run of the **same
checkpoint and head**. Different checkpoints or heads are refused.

## Conventions (the comparison contract)

Each record stores:

- **Identity:** frame id, structure hash, parent hash, ordered species, cell, PBC and positions.
- **Field and model:** field vector (V/Å, Cartesian), model sha256 and head, backend, precision and run id.
- **Values:**
  - electric enthalpy *G* (eV/cell)
  - forces (eV/Å)
  - stress (eV/Å³, ASE sign: tensile positive; Voigt order xx, yy, zz, yz, xz, xy)
  - dipole (e·Å/cell)
  - polarization (e/Å² and C/m², ×16.02176634)
- **Raw output:** the backend's values, unmodified.
- **Gaps:** a missing quantity stays `null`, with a reason.

Some details matter when you add a backend or a reference:

- **Field units.** 0.001 V/Å = 0.1 MV/cm.
- **MACE-Field ASE output.** It returns `polarization` already divided by |det cell| (e/Å²), with P = −∂G/∂E / Ω.
- **Symmetrix output.** `compute pair` returns the cell dipole in e·Å. Divide it by the instantaneous volume exactly once.
- **VASP stress.** The `in kB` line is XX YY ZZ XY YZ ZX with compressive positive. `vasp_stress_to_voigt` converts it.
- **Upstream cache hazard.** `MACECalculator.check_state` does not notice a change to `calc.electric_field`, and it ignores `atoms.info` values that are NumPy arrays. The adapter therefore resets the calculator before every evaluation and stores the field as a list. The `cache` diagnostic records the hazard and checks that the reset path works.
- **Polarization differences.** ΔP is wrapped to the branch nearest zero in units of the polarization quanta e·R/Ω. A component larger than ¼ quantum is flagged as ambiguous.
- **Opposite domain.** It is the inversion image (r → −r, atom *i* ↦ *i*). An O(3)-invariant model must satisfy F_B(+E) = −F_A(−E), ΔP_B(+E) = −ΔP_A(−E) and G_B(+E) = G_A(−E).
- **Field axis.** `polar_axis: auto` takes the axis from the point group (spglib). In the Materials Project setting of Pca2₁ (mp-685097) it is Cartesian **y**, not z. Centrosymmetric phases use an explicit lattice axis.

## Model-internal diagnostics (no reference needed)

These checks catch sign, unit and caching mistakes in the adapter. They are not
validation against DFT.

- **−∂G/∂E vs. Ω·P.** Central differences of the same *G*, with a sweep over the field step.
- **−∂G/∂R vs. F.** Central differences in atomic displacement, with a step sweep.
- **Born charges two ways.** ∂F_iβ/∂E_α should equal ∂(ΩP_α)/∂r_iβ (a Maxwell relation of *G*). The check also compares them with the calculator's own `becs`. A permuted or sign-flipped field component breaks this equality.
- **Acoustic sum rule.** The Born charges should sum to zero.
- **Field-only change.** Change only the field on the same structure, return to zero, and compare against a fresh calculator.

## Gates (proposed pilot criteria)

| gate | pass condition | state today |
|---|---|---|
| offline tests | `tests/test_mace_field.py` | see the pilot note |
| GPU vs torch | same weights/head/frames, FP64: max force diff ≤1e-6 eV/Å, energy ≤1e-6 eV/atom, polarization ≤1e-6 C/m² | not run |
| HfO₂ response | DFT signal >3× noise. For resolved cases: correct dominant sign and ≤20 % relative norm error for field-odd forces and ΔP, per phase | not run (DFT pending) |
| switching readiness | the above, plus DFT phase ordering and a held-out reversal path | not run |

## DFT reference plan (dry run)

`prepare` writes `dft_plan/reference_jobs.{json,md}` and `dft_plan/jobs/*/{INCAR,POSCAR}`. It does not write POTCARs and submits nothing.

- **Physics.** PEAD finite field (`EFIELD_PEAD`, in eV/Å) with `LCALCPOL`. Zero-field DFPT (`LEPSILON`, `IBRION = 8`) gives independent Born charges. One tighter-`EDIFF` repeat estimates the noise floor. Zero-field `ISIF = 3` relaxations are used for phase ordering.
- **Run order.** Job priority 0 is a sign probe. Before you trust any label, check the field sign, coordinate basis and energy definition (enthalpy or not) on the installed VASP build.
- **Rejection rules.** Reject metallic or unconverged frames. Compare Berry-phase polarizations only on a continuous branch.
- **Never** substitute the slab dipole-correction field (`EFIELD`/`LDIPOL`).
