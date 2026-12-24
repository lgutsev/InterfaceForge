# Reference-physics validation

> **Verification note (2026-12-24).** Automated tests cover all four checks on
> deterministic synthetic fixtures. Two checks have also been run on existing
> campaign data: `motif_forces` on the SiN–TiN A2 release with the accepted
> A2.1 committee, and `phase_ordering` on HfO₂ DFT statics with three
> foundation models. `size_transfer` (FAPbI₃) and `interface_water` (NiO/SAM)
> have run on synthetic fixtures only; the inputs they need do not exist yet
> (see [What has run on real data](#what-has-run-on-real-data)).

A pooled error against one DFT level cannot say whether to improve the model
or question the reference. This opt-in stage reports, per observable, two
separate comparisons and a decision:

| Comparison | Question | Statuses |
|---|---|---|
| `model_fidelity` | Does the model reproduce the DFT level it was trained on? | `pass` / `fail` |
| `reference_sensitivity` | Does that DFT level agree with a second functional, volume protocol or numerical protocol on like geometries? | `insensitive` / `sensitive` |
| `independent_evidence` | Does a reference agree with a measurement that does not share its approximations? | `consistent` / `inconsistent` |

Every comparison can also be `measured` (a number, no tolerance configured, so
no verdict) or `untested` (comparator missing, or the two sides are not on
like conditions). Neither is ever a pass.

| Model fidelity | Reference sensitivity | Decision |
|---|---|---|
| `fail` | any | `improve_mlip` (with a note when the reference is also sensitive or untested) |
| `pass` | `sensitive` | `check_dft_reference` |
| `pass` | `insensitive` | `no_action` |
| anything else | anything else | `collect_missing_evidence`, with the missing inputs listed |

A disagreement between two functionals establishes **sensitivity**. It never
labels a reference wrong; that needs an `independent_evidence` comparison.

## Command

```bash
iface validate reference-physics CONFIG --out RESULTS            # run
iface validate reference-physics CONFIG --dry-run                # list inputs, read nothing
iface validate reference-physics CONFIG --out RESULTS \
  --root release=/path/on/this/machine                           # override a config root
iface validate reference-physics --write-fixtures DIR            # synthetic fixtures + config
```

It reads existing predictions and DFT outputs offline. It never runs a model,
launches a job, or writes to a source directory, label set, split or campaign
record. `RESULTS` must be new; results are never overwritten. Needs ASE
(`pip install -e '.[vasp]'`); the plots need matplotlib (`'.[report]'`).

`RESULTS` receives:

- `manifest.json`: command, config hash, resolved roots, git commit and
  per-module hashes, model hashes, a SHA-256 of every input file, package
  versions, runtime, per-check counts, decisions and the weakest supported motif;
- `metrics.csv`: one row per number, with comparison, comparator, subset,
  group, unit, tolerance and its rationale, status, counts of independent
  trajectories, frames and atoms, a trajectory-level interval where supported,
  and flags;
- `exclusions.csv`: every frame or entry left out, with the reason;
- `worst_frames.csv`: largest errors per group with trajectory, source frame,
  atom index and local context;
- `decision.md`: the decision table, missing evidence, the weakest supported
  motif and the smallest next calculation;
- `pooled_vs_motif_<system>.png`, `phase_ordering_<system>.png`.

## Config

```yaml
evidence: campaign          # or synthetic; required, stamped on every row and file
roots: {release: /path}     # optional; used as {release} in paths; --root overrides
models:                     # checkpoints stay in storage; only hashes are recorded
  - {id: my-model, sha256: ..., path: optional/readable/checkpoint}
checks:
  - kind: motif_forces | phase_ordering | size_transfer | interface_water
    system: ...
    tolerances:
      <key>: {value: 60, unit: meV/Ang, rationale: "why this number"}
```

A tolerance without a unit and a rationale is a configuration error. A metric
with no tolerance is reported as `measured`. Force, length and energy units
must be declared on every input (`eV/Ang`, `meV/Ang`, `Ha/Bohr`; `Ang`,
`Bohr`, `nm`; `eV`, `meV`, `Ha`, `Ry`).

Working examples: [`examples/reference-physics/sin_tin_a2.yaml`](../examples/reference-physics/sin_tin_a2.yaml)
(campaign) and the config written by `--write-fixtures` (all four checks).

### Matching (force checks)

Frames are paired by `(campaign, trajectory, source_frame)` and then verified:
atom count, species and order, positions (minimum image), cell and
periodicity. Anything that fails is excluded with a specific reason
(`atom_order_mismatch`, `position_mismatch`, `cell_mismatch`, ...). Duplicate
identities on either side are ambiguous and none of the copies is used.
Unconverged references are excluded; an absent convergence record is flagged
`convergence_not_recorded` (or excluded with `matching.require_converged`).

`split_history` points at a ledger. Frames in a training split, or whose
geometry digest also appears in training, are excluded. Frames whose
trajectory also supplied training frames stay in and are flagged
`trajectory_shared_with_training`; frames the ledger does not know are flagged
`split_unknown`. Without a ledger every frame is `split_unknown`.

Raw forces on constrained atoms are kept: `subset=all_atoms` uses every atom,
`subset=mobile_only` is reported beside it when the reference carries a mask.

Uncertainty is a 95 % bootstrap over whole trajectories, never over atoms or
frames. Groups below `statistics.min_trajectories` / `min_atoms` are flagged
`sparse` and cannot be the "weakest supported motif".

### `motif_forces` (SiN–TiN A2)

Component RMSE (meV/Å), 95th percentile and maximum vector error with frame
and atom ID, for the full set and for each species, interface region, local
coordination and short-contact group. Groups are independent slices, not a
partition.

- `motifs.region`: an atom is `interface` when a marker species of *both*
  sides lies within `cutoff` (periodic neighbours).
- `motifs.coordination.pair_cutoffs`: bonded-neighbour cutoffs per pair.
- `motifs.short_contacts`: species pair, `cutoff`, a required
  `cutoff_rationale`, and `sensitivity_deltas`. The group is rescored at each
  shifted cutoff and the number of contacts inside the band is reported.
- Contacts are measured on the DFT frames, and the shortest one is reported,
  so a short contact is attributed to the reference trajectory before any
  model error is discussed.
- `time_ordered.enabled`: pair and coordination persistence along the sampled
  DFT MD. Without it, persistence is `untested`: static points cannot
  establish stability. Model-versus-DFT persistence needs model MD and is
  reported `untested` until supplied.
- `sensitivity_reference`: a second set of labels on the same geometries
  (`kind`, `label`, then the same keys as `reference`).

`predictions.format: dispatch_calibration` reads the dispatcher's existing
committee-calibration product (per-atom `|<F> − F_DFT|`). Only error norms
were stored, so norm-derived metrics are available (component RMSE is exact:
`sqrt(Σ|ΔF|² / 3N)`); signed and per-direction errors are not.

### `phase_ordering` (HfO₂)

Input is a CSV with `source` (`dft`/`model`), `protocol`, `geometry`
(`common_volume`/`relaxed`), `phase`, `volume_A3_per_fu`, `energy`, `n_atoms`,
optional `converged`. Energies become differences to `reference_phase` within
each protocol and geometry class, in meV/atom. Common-volume points are
compared only at shared volumes; relaxed results are kept separate. Phases in
`phases` that are absent are flagged, not skipped. Tolerances:
`phase_energy_difference`, `reference_phase_energy_shift` and `near_tie`
(the resolution of a static energy difference; without it an ordering change
is counted but gets no verdict). Finite-temperature phase selection is outside
the static verdict and the report says so.

### `size_transfer` (FAPbI₃ / HYDRA-PV)

Per-species force RMSE of a `small` and a `large` set for one fixed
checkpoint, with the difference and, when defined, the ratio. Declared
`conditions` (`composition`, `hydration`, `temperature_K`,
`defect_concentration`, `dft_settings`) must match; a mismatch blocks the
verdict and an unrecorded condition caps it at `measured`. Large cells that
are exact tilings of a smaller cell are detected, excluded from the size
statistics and scored as a `consistency_control` (forces on translational
images must agree). With no independently sampled large cell the result is
`untested` with "missing size coverage".

### `interface_water` (NiO/SAM)

For matched time-ordered trajectories (`reference`, `model`, optional
`sensitivity`), each slab face separately:

- first-layer water orientation, `cos θ` between the water bisector and the
  outward normal of that face;
- surface OH occupancy per surface metal site;
- phosphonate binding state (number of P–O oxygens bound to the metal) and
  its persistence, transitions and dwell.

All distances are minimum-image. Each H belongs to its nearest O and changes
owner only when another O is closer by `proton_sharing_margin`; metal–O
contacts use `metal_o_on` / `metal_o_off`. Single-threshold counts and the
number of shared-proton frames are reported beside the hysteresis values. The
example cutoffs follow the NiO project (`O–H 1.25 Å`, `P–O 1.90 Å`,
`Ni–O 2.40 / 2.80 Å`). A face with no first-layer water yields `untested`,
never zero. `coverage`, `spin`, `U_eV` and `solvent` must match between the
two sides.

## Fixtures

```bash
iface validate reference-physics --write-fixtures fixtures
iface validate reference-physics fixtures/config.yaml --out fixtures-results
```

Each fixture has a known answer: a short N–N pair whose error the pooled RMSE
hides; a prediction with swapped atom order; a duplicated prediction; a frame
the ledger assigns to training; a model that fits functional A exactly while
functional B reverses two phases; an exact 2×2×2 tiling beside independent
large cells; a surface proton crossing a periodic boundary; a phosphonate
contact inside the hysteresis band; a dry slab face. Committed output:
[`examples/reference-physics/synthetic-results/`](../examples/reference-physics/synthetic-results/).
All of it is stamped `evidence: synthetic`.

## What has run on real data

| System | Real data | Notes |
|---|---|---|
| SiN–TiN A2 | **yes** | 1,200 interface test frames, 40 trajectories, 362,460 atoms; accepted A2.1 committee; all frames share a trajectory with training (interpolation benchmark); no tolerance or second reference configured |
| HfO₂ | **yes**, relaxed geometries only | PBE, PBEsol, r2SCAN statics; zero-shot foundation models; no E(V) scans, no Pbcn |
| FAPbI₃ | no | no large-cell frames with DFT forces exist; needs independently sampled large cells labelled at the small-cell settings |
| NiO/SAM | no | no trajectory with explicit water and no matched AIMD/model MD pair exists |

Campaign results are private and are not stored in this repository.

## Limits

- The stage scores what it is given; it does not choose tolerances.
- `weakest supported motif` is the non-sparse group with the largest RMSE. It
  is a ranking, not a significance test.
- Region and coordination labels depend on the configured cutoffs; only the
  short-contact cutoff gets an automatic sensitivity scan.
- Persistence statements cover the sampled window only.
