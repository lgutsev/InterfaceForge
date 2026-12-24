# Reference-physics decision

> **SYNTHETIC FIXTURE OUTPUT.** Every number below comes from deterministic generated inputs. It demonstrates the checks; it is not campaign evidence.

Run 2026-12-24T19:33:10Z, code `0daaa83decbf`, 2.2 s.

A reference that disagrees with a second protocol is **sensitive**, not wrong. Calling a reference wrong needs independent evidence, which is reported as its own comparison when configured.

## SiN-TiN (synthetic) (motif_forces)

Counts: model_fidelity: {'trajectories': 4, 'frames': 21, 'atoms': 1512}. Exclusions: 4.

| Observable | Model fidelity | Reference sensitivity | Decision | Why |
|---|---|---|---|---|
| `forces:all` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: trajectory_shared_with_training) |
| `forces:species=N` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: trajectory_shared_with_training) |
| `forces:species=Si` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: trajectory_shared_with_training) |
| `forces:species=Ti` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: trajectory_shared_with_training) |
| `forces:region=SiN` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: trajectory_shared_with_training) |
| `forces:region=TiN` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: trajectory_shared_with_training) |
| `forces:region=interface` | fail | untested | **improve_mlip** | the model misses its own DFT level beyond tolerance; reference sensitivity is not established for this observable (caveats: trajectory_shared_with_training) |
| `forces:cn=N:2` | fail | untested | **improve_mlip** | the model misses its own DFT level beyond tolerance; reference sensitivity is not established for this observable (caveats: sparse, trajectory_shared_with_training) |
| `forces:cn=N:4` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: trajectory_shared_with_training) |
| `forces:cn=N:5` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: trajectory_shared_with_training) |
| `forces:cn=N:6` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: trajectory_shared_with_training) |
| `forces:cn=Si:4` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: trajectory_shared_with_training) |
| `forces:cn=Si:5` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: trajectory_shared_with_training) |
| `forces:cn=Si:6` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: sparse, trajectory_shared_with_training) |
| `forces:cn=Ti:4` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: trajectory_shared_with_training) |
| `forces:cn=Ti:5` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: trajectory_shared_with_training) |
| `forces:cn=Ti:6` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: sparse, trajectory_shared_with_training) |
| `forces:short_NN=yes` | fail | untested | **improve_mlip** | the model misses its own DFT level beyond tolerance; reference sensitivity is not established for this observable (caveats: trajectory_shared_with_training) |
| `forces:short_NN=no` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: trajectory_shared_with_training) |
| `coordination_persistence` | untested | untested | **collect_missing_evidence** | no verdict is supported: model fidelity is not established |

Missing evidence:

- fidelity: force_error_max: no tolerance configured, measurement only
- fidelity: force_error_p95: no tolerance configured, measurement only
- fidelity: needs time-ordered model MD started from the same configurations; only reference trajectories were supplied
- sensitivity: no comparison configured
- sensitivity: no second functional, volume protocol or independent measurement supplied for these geometries

**Weakest supported motif:** `short_NN=yes`: component RMSE 247.2 meV/Ang, 95% trajectory interval 234-268, 4.89 x the pooled 50.6 meV/Ang (42 atoms, 21 frames, 4 trajectories; sparse groups are not eligible).

**Smallest next calculation:** Label the frames carrying `short_NN=yes` (see worst_frames.csv) with a second functional or protocol on the same geometries. That single comparison separates model error from reference sensitivity for the weakest motif.

## HfO2 (synthetic) (phase_ordering)

Counts: entries: 71. Exclusions: 1.

| Observable | Model fidelity | Reference sensitivity | Decision | Why |
|---|---|---|---|---|
| `phase_energy:polar_orthorhombic` | pass | sensitive | **check_dft_reference** | the model reproduces its DFT level, and that level disagrees with the second protocol. This establishes sensitivity, not which reference is right; no independent evidence is configured to decide between them |
| `phase_energy:Pbcn` | pass | sensitive | **check_dft_reference** | the model reproduces its DFT level, and that level disagrees with the second protocol. This establishes sensitivity, not which reference is right; no independent evidence is configured to decide between them |
| `phase_energy:tetragonal` | pass | sensitive | **check_dft_reference** | the model reproduces its DFT level, and that level disagrees with the second protocol. This establishes sensitivity, not which reference is right; no independent evidence is configured to decide between them |
| `phase_ordering` | pass | sensitive | **check_dft_reference** | the model reproduces its DFT level, and that level disagrees with the second protocol. This establishes sensitivity, not which reference is right; no independent evidence is configured to decide between them (caveats: unresolved_near_tie) |

Missing evidence:

- fidelity: discordant_phase_pairs: no tolerance configured, measurement only
- independent evidence to discriminate between the two references
- sensitivity: phase missing for XC_B (dft) at relaxed

**Smallest next calculation:** Supply the missing comparator for `phase_energy:tetragonal`: phase missing for XC_B (dft) at relaxed.

- Static verdict only: energies at fixed or relaxed geometries. Finite-temperature phase selection (phonon, anharmonic or configurational free energy) is outside it.

## FAPbI3 (synthetic) (size_transfer)

Counts: small: {'frames': 12, 'atoms_per_cell': [12], 'trajectories': 3}; large: {'frames': 9, 'atoms_per_cell': [96], 'trajectories': 3}. Exclusions: 1.

| Observable | Model fidelity | Reference sensitivity | Decision | Why |
|---|---|---|---|---|
| `size_transfer:C` | fail | untested | **improve_mlip** | the model misses its own DFT level beyond tolerance; reference sensitivity is not established for this observable |
| `size_transfer:H` | fail | untested | **improve_mlip** | the model misses its own DFT level beyond tolerance; reference sensitivity is not established for this observable |
| `size_transfer:I` | fail | untested | **improve_mlip** | the model misses its own DFT level beyond tolerance; reference sensitivity is not established for this observable |
| `size_transfer:N` | fail | untested | **improve_mlip** | the model misses its own DFT level beyond tolerance; reference sensitivity is not established for this observable |
| `size_transfer:Pb` | fail | untested | **improve_mlip** | the model misses its own DFT level beyond tolerance; reference sensitivity is not established for this observable |
| `size_transfer:all` | fail | untested | **improve_mlip** | the model misses its own DFT level beyond tolerance; reference sensitivity is not established for this observable |

Missing evidence:

- fidelity: large_minus_small: no tolerance configured, measurement only
- sensitivity: no second DFT protocol supplied for the size classes

**Smallest next calculation:** Supply the missing comparator for `size_transfer:C`: no second DFT protocol supplied for the size classes.

- No split ledger configured: every frame is flagged split_unknown.
- Fixed checkpoint: synthetic-checkpoint (sha256 0000000000000000000000000000000000000000000000000000000000000000).

## NiO/SAM (synthetic) (interface_water)

Counts: trajectory_pairs: 1. Exclusions: 0.

| Observable | Model fidelity | Reference sensitivity | Decision | Why |
|---|---|---|---|---|
| `water_orientation:top` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: sparse) |
| `oh_occupancy:top` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: sparse) |
| `water_orientation:bottom` | untested | untested | **collect_missing_evidence** | no verdict is supported: model fidelity is not established (caveats: sparse) |
| `oh_occupancy:bottom` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: sparse) |
| `phosphonate_binding` | pass | untested | **collect_missing_evidence** | no verdict is supported: reference sensitivity is not established (caveats: sparse) |

Missing evidence:

- fidelity: no first-layer water on the bottom face of the reference trajectory pair_0; a dry slab cannot supply a water statistic
- sensitivity: no trajectory under a second functional, U value or independent measurement

**Smallest next calculation:** Supply the missing comparator for `water_orientation:bottom`: no first-layer water on the bottom face of the reference trajectory pair_0; a dry slab cannot supply a water statistic.

- Water assignment: each H belongs to its nearest O (minimum image) within 1.25 A and changes owner only when another O is closer by more than 0.2 A (hysteresis); a water is a non-lattice, non-phosphonate O holding exactly two H. First layer: O between 1.5 and 3.5 A outside the outermost metal plane of each face. Lattice-OH band: 1.5 A. Faces are scored separately against their own outward normal.

## Figures

![pooled_vs_motif_SiN_TiN__synthetic.png](pooled_vs_motif_SiN_TiN__synthetic.png)
![phase_ordering_HfO2__synthetic.png](phase_ordering_HfO2__synthetic.png)
