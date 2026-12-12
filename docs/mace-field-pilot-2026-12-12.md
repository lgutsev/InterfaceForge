# MACE-Field finite-field pilot: decision memo (2026-12-12)

**Question.** Can we resolve how HfO₂ forces and polarization change when the
field is reversed, accurately enough to justify a switching study for the
AFOSR–Taiwan collaboration? Separately, can Symmetrix reproduce the validated
model fast enough for larger cells?

**Short answer.** Not yet decidable, because no DFT labels and no GPU runs exist.

- **What was established.** The workflow, units, field sign handling and cache
  handling are correct, shown by model-internal checks on real checkpoints.
- **HfO₂ baseline.** MACEField-MH-0 gives a physically plausible local response
  (Born charges and ε∞), but it mis-orders the HfO₂ phases on unrelaxed MP
  geometries.
- **BaTiO₃ control.** The released BaTiO₃ model fails as a *physical* positive
  control. It still works as an *adapter* control.

Scope of any claim here: local, clamped-geometry bulk response of the tested
structures at 0.1–0.3 MV/cm. Coercive fields, switching paths, devices,
vacancies and halide perovskites are untouched.

## Verdicts by gate

| gate | verdict | evidence |
|---|---|---|
| Offline tests | **pass** | 27 new tests pass and 1 is skipped explicitly (no Symmetrix/Kokkos LAMMPS). Full suite and lint are covered below. |
| Field response: model self-consistency (not a gate; prerequisite) | **pass** | All four model/head runs pass, CPU FP64. See "What ran". |
| GPU against torch | **not run** | Symmetrix needs a Kokkos-CUDA LAMMPS build (Linux/WSL, LAMMPS ≥ 10 Sep 2025). None exists on this Windows laptop (RTX 5070 Laptop, sm_120, 8 GB) or in the repo. Export pre-check: MH-0 fits the fork's layout (2 interactions, 1 coupling, 128x0e+128x1o). The BaTiO₃ checkpoint can't be loaded by mace-field-torch 1.1.0, which the extractor needs. |
| Throughput | **not run** | Parity must come first. The CPU wall times below include diagnostics and are not benchmarks. |
| HfO₂ response vs DFT | **not run** | There are no DFT labels yet. A dry-run reference plan of 28 jobs is prepared. |
| Switching readiness | **not run** | Needs DFT phase ordering and a held-out reversal path. The model-only phase ordering already disagrees with MP PBE (see below). |

A backend match would not be physical validation. The self-consistency pass
above is not physical validation either.

## What ran

**Starting point.**

- Base commit: `ee2557e`, on branch `feature/mace-field-validation`.
- Host: Windows 11, 32 logical CPUs, torch with 24 threads, CPU FP64.
- Raw outputs are kept outside Git in `D:\MLIP_Work_Folder\mace_field_pilot_2026-12-12`.
- The hashed summary artifacts are in [mace-field-pilot-2026-12-12/](mace-field-pilot-2026-12-12/) (`MANIFEST.json`).

**Environments.** There are two isolated, pinned environments, because two
checkpoint generations need incompatible code.

| env | package | why |
|---|---|---|
| `macefield` | `mace-field-torch==1.1.0`, torch 2.6.0+cpu, e3nn 0.4.4, ase 3.25.0, numpy 2.2.6, Python 3.12 | MH-0 model. Installs the `mace` namespace, so it can't share an env with mace-torch. |
| `macefield_v10` | mdi-group/mace-field tag `v1.0` @ `0886c7f10bd219e702d2fe39543fd5e6b71a113c` (distribution name **`mace-torch` 0.3.13**), same torch/e3nn/ase/numpy | `MACE-field-BaTiO3.model` was pickled with class `ScaleShiftFieldMACE`. 1.1.0 raises `AttributeError` on load. |

The `pip install git+…@v1.0` route failed during checkout because the repository
carries large foundation-model files. Installing from the commit's source
archive worked (sha256 `77d81288131e433ece9a009e29a63fe6329a9e6086b1f7a9e00e8db1d416d4e2`).

**Models.** Downloaded from mdi-group/mace-field releases. The SHA-256 of each
file matched the GitHub release digest. Both are MIT-licensed.

| model | tag | sha256 | as loaded |
|---|---|---|---|
| `MACE-field-BaTiO3.model` | v1.0 | `1c811707…b22b91c21d` | `ScaleShiftFieldMACE`, Z = {8, 22, 56}, r_max 5.0 Å, 2 interactions, 1 field coupling, hidden 64x0e+64x1o, stored float64, single head `Default`. No stress output in this API. |
| `MACEField-MH-0-omat-dielectric.model` | 1.0.2 | `f92e043a…4aa094aa2` | `MACEField`, 79 elements, r_max 6.0 Å, 2 interactions, 1 field coupling (after layer 1), hidden 128x0e+128x1o, stored **float32**, cast to float64 for evaluation. Heads: `pt_head`, `mp-dielectric`, `mp-ferroelectric`. |

**Training overlap.**

- BaTiO₃: the model was trained on Allegro-pol 300 K MD with zero-field labels, so the control geometry is in-domain.
- MH-0: unknown. The MP DFPT and MPContribs ferroelectric sets may contain HfO₂. Evaluating without further fitting is not proof that the model handles unseen chemistry.

**Structures.** Materials Project database 2026.09.28 (CC-BY-4.0), PBE-relaxed
by MP and not re-relaxed:

- BaTiO₃ P4mm: mp-5986
- HfO₂ P2₁/c: mp-352
- HfO₂ P4₂/nmc: mp-1018721
- HfO₂ Pca2₁: mp-685097

The polar axis was derived from the point group: z for P4mm, and **y** for
Pca2₁ in MP's cell setting. The centrosymmetric phases use b (P2₁/c) and c
(P4₂/nmc).

Frames per system:

- base
- one 0.02 Å random displacement
- the inversion image of each polar frame, giving the reversed domain (atom *i* ↦ *i*)
- a 1×1×2 replica

Fields: 0, ±0.001 and ±0.003 V/Å (0.1 and 0.3 MV/cm) along the axis.
Non-axial (1,2,3)/√14 and x/y/z fields were applied to the base polar frames.
Totals: 14 frames, 86 planned single points, and 192 records over four model/head runs.

**Model self-consistency (all four runs).** Worst case for each check:

| check | result |
|---|---|
| −∂G/∂E vs Ω·P (central differences, step sweep 0.03→0.0003 V/Å) | converges as h², to ≤ 9e-8 e·Å |
| −∂G/∂R vs F | ≤ 1.3e-6 eV/Å |
| Born charges ∂F/∂E vs ∂(ΩP)/∂R | ≤ 1e-5 e |
| Acoustic sum rule | 0 to printed precision |
| MACE-Field 1.1.0 `becs` layout | matches Z_iαβ = ∂(ΩP_α)/∂r_iβ to ≤ 1.2e-6 e. The transposed layout is off by up to 1.4 e on Pca2₁, so the row index is the field component. |
| Domain reversal, F_B(+E) + F_A(−E) | ≤ 5e-14 eV/Å, with matching ΔP and G |
| Replication, 1×1×2 | forces equal to ≤ 1e-13 eV/Å, ΔP invariant, dipole ratio 2.000000000000 |
| Non-axial superposition | ≤ 2e-7 relative to the slope |
| Linearity between 0.1 and 0.3 MV/cm | ≤ 2e-6 relative |
| Field-only change, then back to zero, plus a fresh calculator | identical to the bit |

**Upstream cache hazard.**

- **Legacy v1.0 calculator.** A field change without `reset()` **returns the stale zero-field result**.
- **1.1.0 used through this adapter.** No stale result, because the field is also placed in `atoms.info` as a list.
- **Adapter.** It resets the calculator before every evaluation anyway.

**Physical plausibility (model only, not validation).**

| model/head | Born charges, diagonal (e) | ε∞ from clamped-ion ΔP | phase energy vs P2₁/c (eV/f.u.), unrelaxed MP geometry |
|---|---|---|---|
| BaTiO₃ control | Ba ≈ +0.07, **Ti ≈ −1.33**, O ≈ +0.2 to +0.9 | 1.33–1.43 | — |
| MH-0 `mp-dielectric` | Hf ≈ +4.6 to +5.8, O ≈ −1.9 to −3.8 | 4.9–5.4 | P4₂/nmc +0.017, Pca2₁ +0.066 |
| MH-0 `mp-ferroelectric` | Hf ≈ +4.4 to +6.1, O ≈ −1.6 to −4.0 | 3.2–5.3 | P4₂/nmc −0.007, Pca2₁ +0.257 |
| MH-0 `pt_head` | Hf ≈ +4.9 to +5.7, O ≈ −1.9 to −3.2 | 4.8–5.8 | P4₂/nmc +0.080, Pca2₁ +0.143 |

**BaTiO₃ reading.**

- **Wrong sign.** Ti sits above its O plane, so the physical P points along +z. The model gives P = −0.061 C/m², with Ti Born charge −1.33 e and ε∞ ≈ 1.4.
- **Too small.** Published DFPT for cubic BaTiO₃ gives Ti ≈ +7.3 e, Ba ≈ +2.8 e and ε∞ ≈ 6.
- **Matches upstream's own handling.** The paper repository's `plot_hysteresis.py` negates `MACE_polarization` without explanation.

So the shipped checkpoint (or its training labels' convention) has the opposite
sign and roughly 5× too small a response at this geometry. That makes it unusable
as a physical positive control. The adapter's sign and units are confirmed by
MH-0 instead, which gives cation Z* > 0 and ε∞ ≈ 5.

**HfO₂ reading.**

- **Response.** MH-0's Born charges and ε∞ are in the range expected from published HfO₂ DFPT.
- **Phase ordering.** MP's PBE hull puts Pca2₁ at +0.066 and P4₂/nmc at +0.153 eV/f.u. above P2₁/c. Every head places P4₂/nmc below Pca2₁, and the response heads' total energies are offset from `pt_head` by about 0.14 eV/f.u. (`mp-dielectric`) and 0.8 eV/f.u. (`mp-ferroelectric`).
- **Caveat.** Residual forces on the MP geometries reach 0.16–1.2 eV/Å, so this ordering is indicative only. The gate asks for consistently relaxed geometries.

**Wall time (CPU FP64, including all diagnostics, not a benchmark).**

| run | single points | wall time |
|---|---|---|
| BaTiO₃ | 33 | 77 s |
| MH-0 `mp-dielectric` | 53 | 647 s |
| MH-0 `mp-ferroelectric` | 53 | 655 s |
| MH-0 `pt_head` | 53 | 491 s |

## What failed

- **BaTiO₃ positive control (physics).** Its sign and magnitude are inconsistent with BaTiO₃ DFPT, as described above.
- **BaTiO₃ checkpoint vs current code.** The checkpoint is incompatible with mace-field-torch 1.1.0. As a consequence it is also incompatible with the Symmetrix extractor as documented.
- **Direct `pip install` of the v1.0 tag.** It fails during checkout; the source archive works.

## What remains untested

- GPU parity
- FP32 and mixed precision
- LAMMPS field ramping
- NVE stability
- Throughput
- Any DFT comparison
- Relaxed phase ordering
- Reversal paths and hysteresis
- Whether MH-0's ΔP and field-odd forces agree with finite-field DFT in sign and magnitude at 0.1 MV/cm

## Smallest next calculation

Run the first four priority jobs in `dft_reference_plan.md` on LONI. Review
them first: the plan is a dry run, and no POTCARs are written.

1. Sign probe: displaced Pca2₁ at +0.001 V/Å along y.
2. The same frame at 0 and −0.001 V/Å.
3. The tighter-EDIFF zero-field repeat, for the noise floor.

That is four ISYM = 0 PEAD/Berry-phase SCFs on a 12-atom cell (KSPACING 0.25,
about 6×6×6 k-points).

**Cost basis.** Time one zero-field SCF on the target node and multiply by
about 4. PEAD SCFs usually need more electronic steps than zero-field ones.

**Expected signal.**

- Model field-odd forces at 0.001 V/Å are 2–6 meV/Å per atom, so the DFT force noise must be ≲ 0.7 meV/Å to resolve them at 3×.
- If the noise is worse, run the ±0.003 V/Å pair (priority 4) before deciding.

Then extend to the reversed domain (priority 2), DFPT Born charges (priority 3)
and the other phases.

**For the GPU question.** Build Symmetrix LAMMPS with Kokkos on a Linux GPU node
(Ampere, as documented, or Blackwell with an architecture flag the fork has not
documented). Then run MH-0 `mp-dielectric` single points on these same frames
and compare with `iface-mace-field compare --parity-against`.

## Files

- [`metrics.json`](mace-field-pilot-2026-12-12/metrics.json): per-run self-consistency, per phase/species/direction slopes, diagnostics and gates
- [`matched_frames.csv`](mace-field-pilot-2026-12-12/matched_frames.csv): per-atom field-odd forces and ΔP. The DFT columns are empty.
- [`field_response.png`](mace-field-pilot-2026-12-12/field_response.png): labelled MODEL ONLY
- [`dft_reference_plan.md`](mace-field-pilot-2026-12-12/dft_reference_plan.md): structures × fields × labels available/missing
- `run_*.json`: environment versions, model cards and hashes
- `*_manifest.json` and `MANIFEST.json`: file hashes

The `run.json` files were amended once to back-fill `frames_sha256`. The
manifests record the original hashes.
