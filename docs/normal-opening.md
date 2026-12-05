# Normal-opening analysis

`iface validate normal-opening` turns the points of a constrained
interface-opening path into energy per area, traction, a peak tensile traction
and an opening at failure, per backend and committee member.

It only reads points. Building the structures, running VASP or an MLIP, and
choosing models belong to the campaign that owns the path. The campaign calls
this command (or imports `interfaceforge.normal_opening`) and keeps no analysis
code of its own.

```bash
iface validate normal-opening MANIFEST.json OUTPUT_DIR
python -m interfaceforge.normal_opening MANIFEST.json OUTPUT_DIR   # stdlib + numpy (+ matplotlib)
```

```python
from interfaceforge.normal_opening import analyze_normal_opening, write_reports

payload = analyze_normal_opening("MANIFEST.json")
write_reports(payload, "OUTPUT_DIR")
```

A runnable synthetic case is in
[`examples/normal-opening`](../examples/normal-opening/README.md).

## Definitions

For each curve, keyed by `(path_id, backend, member_id, geometry_source)`:

```
g(d) = [E(d) − E(0)] / (n · A)        T(d) = dg/dd
```

- `d` is `opening_per_plane_a`, the imposed opening per active plane in Å.
- `E(0)` is the curve's own accepted point at `d = 0`. Every curve needs one.
- `n` is `n_active_planes`. `A` is the cross section of one plane,
  `|u × v|` for the two in-plane lattice vectors of the `d = 0` cell
  (`area_axis` names the out-of-plane lattice vector, default `c`). A tilted
  out-of-plane vector does not change `A`.
- eV/Å² × 16.02176634 = J/m²; eV/Å³ × 160.2176634 = GPa. Tables carry both.
- Positive `T` resists opening.

`n > 1` is normalized only when every row declares `planes_equivalent: true`
(equivalent planes, equal openings). A path with `false` gets status
`inequivalent_planes`, one with no declaration `plane_equivalence_not_declared`;
neither is normalized, and its raw energies are passed through for separate
treatment.

## Input

### Manifest

```json
{
  "schema": "interfaceforge.normal_opening.manifest/1",
  "description": "free text",
  "points": "points.jsonl",
  "points_sha256": "<sha256 of the points file>",
  "interfaceforge_revision": "<git commit of InterfaceForge, or null>",
  "reference_backend": "dft",
  "area_axis": "c",
  "require_fmax": true,
  "tolerances": {"failure_traction_fraction": 0.05}
}
```

A wrong `points_sha256` stops the run. A missing or different
`interfaceforge_revision` is recorded as a run flag
(`code_revision_not_pinned`, `code_revision_differs_from_pin`);
`--strict-revision` turns it into an error and also requires a clean checkout.
A bare `.jsonl` file is accepted in place of a manifest, with defaults and the
flag `no_manifest_defaults_used`.

Tolerances and criteria (all optional, defaults shown; every value used is
echoed in the output with whether it came from the manifest):

| key | default | meaning |
|---|---|---|
| `zero_opening_a` | 1e-6 | `|d|` below this is the zero-opening reference; also used to match openings |
| `area_rel` | 1e-4 | relative agreement of the cell area with `reference_area_a2`, and along the path |
| `cell_abs_a` | 1e-6 | largest cell-component change still treated as a fixed cell |
| `fmax_free_ev_a` | 0.02 | largest free-atom force for an `own_path` point labelled converged |
| `achieved_opening_a` | 1e-3 | `grip_displacement_a` against `n · d` (flag only) |
| `plateau_points` | 3 | accepted points at the largest gaps used for the plateau test |
| `plateau_energy_j_m2` | 0.02 | they must agree in `g` within this |
| `plateau_min_span_a` | 0.5 | and span at least this much opening |
| `abrupt_energy_drop_j_m2` | 0.02 | a drop in `g` larger than this, right after an interval in which `g` rose, is abrupt |
| `local_jump_ratio`, `local_jump_min_a` | 3, 0.1 | measured local opening rises by more than ratio × Δd and more than the minimum |
| `failure_traction_fraction` | 0.05 | failure when `T` falls to this fraction of the resolved peak |
| `force_slope_abs_gpa`, `force_slope_rel` | 0.1, 0.05 | grip-force check passes when `|ΔT| ≤ max(abs, rel·|T|)` |

Set `failure_traction_fraction` in the manifest before any DFT result is read;
the output records `traction_fraction_source` as `manifest` or `default`.

### Point rows

JSONL, one object per **planned** point. A point that never ran still gets a
row (`"convergence": "missing"`, `"energy_ev": null`) so that it is a gap and
not silently absent.

```json
{"path_id": "ideal_Ti_term_normal", "backend": "dft", "member_id": "vasp_pbe_520",
 "geometry_source": "own_path", "point_id": "p03", "reference_point_id": null, "start_from": "p02",
 "opening_per_plane_a": 0.60, "n_active_planes": 1, "planes_equivalent": null,
 "grip_displacement_a": 0.60, "measured_local_opening_a": 0.41,
 "cell_a": [[9.02, 0, 0], [-4.51, 7.81, 0], [0.3, 0.2, 42.6]], "area_axis": "c", "reference_area_a2": null,
 "energy_ev": -2511.48213, "convergence": "converged", "fmax_free_ev_a": 0.017, "ionic_steps": 41,
 "stress_kbar": [1.2, 0.9, -38.4, 0.0, 0.1, -0.2],
 "grips": [{"id": "TiN", "displacement_a": [0, 0, 0.60], "force_ev_a": [0.01, -0.02, -3.92],
            "force_moment_ev": [[0, 0, 0], [0, 0, 0], [0.1, -0.2, -118.4]]},
           {"id": "Si3N4", "displacement_a": [0, 0, 0], "force_ev_a": [-0.01, 0.02, 3.92],
            "force_moment_ev": [[0, 0, 0], [0, 0, 0], [-0.1, 0.2, 21.7]]}],
 "composition": {"Si": 54, "N": 108, "Ti": 36}, "boundary_id": "grips_fixed_xyz_c_plus_d",
 "settings_id": "sha256:...", "configuration_tag": null, "failure_site": null,
 "structure_ref": "packages/SDxxx/ideal_Ti/p03/CONTCAR"}
```

(The numbers in this row are illustrative.)

| field | required | meaning |
|---|---|---|
| `path_id`, `backend`, `point_id` | yes | `backend` groups a committee (`dft`, `mace`, …) |
| `member_id` | no (`single`) | committee member |
| `geometry_source` | no (`own_path`) | `own_path`: the member's own relaxed path. `reference_geometry`: the member evaluated on the reference backend's geometry of `reference_point_id` |
| `reference_point_id` | for `reference_geometry` | the reference backend's `point_id`; the row is a gap unless that point is accepted and has the same opening |
| `start_from` | no | `point_id` the relaxation started from, or `d0`; passed through |
| `opening_per_plane_a` | yes | imposed opening per active plane, Å; the path coordinate |
| `n_active_planes` | yes | positive integer, constant along the path |
| `planes_equivalent` | when `n > 1` | see above |
| `grip_displacement_a` | no | change in normal separation of the grips relative to `d = 0`, Å |
| `measured_local_opening_a` | no | opening measured at one active plane from the structure, Å |
| `cell_a` or `reference_area_a2` | one at `d = 0` | cell rows are lattice vectors in Å; give the cell on every point when it changes |
| `area_axis` | no | `a`, `b` or `c`; overrides the manifest |
| `energy_ev` | when converged | total energy, eV; never modified |
| `convergence` | yes | `converged`, `unconverged`, `failed` or `missing` |
| `fmax_free_ev_a` | `own_path`, converged | largest force on a non-grip atom; `0.0` when there are none |
| `ionic_steps` | no | passed through |
| `stress_kbar` | no | `[XX, YY, ZZ, XY, YZ, ZX]` as on the OUTCAR `in kB` line |
| `grips` | no | per rigid grip: `id`, `displacement_a`, `force_ev_a`, optional `force_moment_ev` |
| `composition`, `boundary_id`, `settings_id` | no | compared with the `d = 0` row; a differing point becomes a gap |
| `configuration_tag` | no | campaign's label of the bonded configuration; a change between adjacent points is an abrupt change |
| `failure_site` | no | passed through to the failure record |
| `structure_ref` | no | passed through to every table |

`grip_displacement_a` and `measured_local_opening_a` are separate fields and
neither replaces `d`.

Any other field on a row (for example `protocol`) is carried untouched into
each point's `extra` object in the JSON and into an `extra.<name>` column of the
points table. Unknown fields never enter the curve key: two protocols of one
path need two `path_id` values.

## What counts as a gap

A row is accepted only if it is labelled `converged`, has an energy, matches the
`d = 0` row in any declared `composition` / `boundary_id` / `settings_id`, and:

- `own_path`: `fmax_free_ev_a` is present and within tolerance. The label is not
  taken on trust; an overridden label is flagged `convergence_label_overridden`.
  `require_fmax: false` in the manifest accepts rows without the field.
- `reference_geometry`: the named reference point exists, is accepted and has
  the same opening. `fmax` is not required for these single points.

Everything else is a gap, with the reason in `gap_reason`. Gap rows stay in the
table with their raw energy. If the `d = 0` row is not accepted the curve has
status `zero_reference_not_accepted` and nothing is normalized.

## Differentiation

Tractions use the actual openings, never an assumed uniform spacing.

- A **smooth segment** is a run of accepted points with no gap and no abrupt
  change between neighbours.
- Inside a segment of three or more points, node tractions come from
  second-order three-point stencils on the nonuniform grid
  (`numpy.gradient(g, d, edge_order=2)`): `central3` inside, `forward3` /
  `backward3` at the two ends. A two-point segment gets the two-point slope
  (`forward2` / `backward2`); a single point gets none. The stencil is recorded
  per point.
- End-point values are one-sided and less accurate than interior ones. On the
  synthetic example the `d = 0` value is 0.45 GPa where the exact traction is
  zero.
- Each pair of adjacent accepted points also gets a **secant** traction
  `Δg/Δd` at the interval midpoint. It involves no stencil choice.

## Peak, abrupt changes, failure, work of separation

**Peak.** The peak tensile traction is the largest node traction, and it is
resolved only when that node is interior to its smooth segment, so that an
accepted point on each side brackets it. The bracket is reported. Otherwise
`peak_traction_gpa` is null, the reason is one of `maximum_at_path_end`,
`maximum_at_path_start`, `maximum_adjacent_to_gap`,
`maximum_adjacent_to_abrupt_change`, `no_tensile_traction`, `no_traction`, and
`largest_sampled_traction_gpa` gives the largest value seen. That value is not
a bound on the peak: an end-point stencil can overshoot it.

The reported peak is a sampled node, not a fit. Its accuracy is set by the
spacing of the bracket. A three-point stencil averages the slopes on either
side of a node, so where the traction falls sharply just past the peak the node
value sits below the steepest interval. `largest_secant_traction_gpa` and its
interval are reported next to the peak for that reason; on the first real
committee rows the node peak was 2 to 3% below it.

**Abrupt configuration change.** Between adjacent accepted points, any of: `g`
drops by more than `abrupt_energy_drop_j_m2` directly after an interval in which
it rose (a fall on the compressive side of a pre-loaded path is not abrupt);
`configuration_tag` changes; the measured local opening jumps. Each is listed with its opening interval and
reasons, and no stencil crosses it.

**Opening at failure** is an interval, chosen in this order:

1. the first abrupt change at or beyond the largest sampled traction
   (`criterion: abrupt_change`);
2. otherwise, with a resolved peak, the first node beyond it where
   `T ≤ failure_traction_fraction · T_peak`, bracketed by the node before
   (`criterion: traction_below_fraction_of_peak`).

It is unresolved unless at least one accepted point lies on each side of the
maximum. The record carries `d` and `measured_local_opening_a` of both
bracketing points and the passed-through `failure_site`. Which bonds broke is
the campaign's structure audit, not this tool.

**Work of separation** is reported only when the last `plateau_points` accepted
points agree within `plateau_energy_j_m2` over at least `plateau_min_span_a`.
Otherwise `work_of_separation_j_m2` is null. `energy_at_largest_gap_j_m2` and
`largest_completed_opening_a` are always given.

**Pre-loaded reference and `d*`.** If the `d = 0` structure carries a normal
load, `T(0)` is not zero and `g` measured from `E(0)` is not a work of
separation. `zero_traction` therefore reports `traction_at_zero_opening_gpa`
and, when it can be bracketed, the zero-traction opening `d_star_a`: the zero
of the linear interpolant of the node tractions between two adjacent points of
one smooth segment with `T ≤ 0` below and `T > 0` above. Only the first such
crossing counts, and only if no point at a smaller opening is in tension, so a
sign change of noise on the separated plateau is never taken for `d*`. `g(d*)` is the cubic Hermite interpolant
through those two points using their node tractions. The work of separation is
then given twice, as `work_of_separation_j_m2` (from `E(0)`) and
`work_of_separation_from_d_star_j_m2` (from `E(d*)`), with
`relative_to: d_star_and_d0`. Without an accepted point on each side of the
crossing, `relative_to` is `d0_only` and the `d*` fields are null. That is also
the normal outcome for a path that starts at a relaxed `d = 0`. Bracketing `d*`
on a pre-loaded path needs points at negative `d`, and its accuracy is set by the
width of that bracket (0.007 Å off on a 0.1 Å bracket in the synthetic example).
`d*` comes from the energy derivative, not from the grip forces. Where the
grip-force check ran, `d_star_from_t_gen_a` gives the same crossing in the
force-derived traction as a diagnostic: that traction exists at interval
midpoints, and the value is the linear interpolation between two consecutive
checked intervals.

## Grip forces

`grips[].force_ev_a` is the raw summed force on the grip's atoms as the code
prints it, `F = −dE/dR` in eV/Å. A grip pulled away from a bonded plane feels a
force pointing back toward the plane.

The virtual-work relation for a step of the actual grip and cell motion is

```
dE = V · Σ_ab S_ab ε_ab  −  Σ_g F_g · du_g  +  Σ_ab ε_ab M_ab
```

with `ε = (C⁻¹ dC)ᵀ` for cell rows `C`, `S = (1/V) dE/dε`, `du_g` the Cartesian
displacement of grip `g`, and `M_ab = Σ F_a r_b` over all grip atoms
(`force_moment_ev`: rows are force components, columns are position components,
positions taken from the same structure as the forces, each grip's atoms not
split across the cell boundary). It holds when every atom outside the grips is
relaxed.

- **Fixed cell**: only the middle term remains.
- **Variable cell** (for example `c → c + d` with grips frozen in Cartesian
  coordinates): all three terms are needed. VASP's stress is the strain
  derivative at fixed fractional coordinates, so the third term accounts for
  the grip atoms not following the cell. For `c` lengthened along `z` with `a`,
  `b` in the plane this is
  `dE/dd = A·S_zz − F_z(moving grip) + (1/c_z) Σ_i F_iz z_i`.
- `stress_kbar` is read as `S = −stress`: a positive printed value is
  compressive. For an ASE calculator,
  `stress_kbar = −1602.176634 · stress(eV/Å³)`, reordered from ASE's
  `(xx, yy, zz, yz, xz, xy)`. Confirm the sign once on a real OUTCAR: a cell
  under tension along `z` should print a negative `ZZ`.

**At the points.** Where a smooth segment of an `own_path` curve carries grips
and cells (and, for a changing cell, stress and force moments), every point
also gets `force_traction_gpa`: the relation above evaluated with that point's
own forces and the rate of change of the cell and grip displacements with `d`.
The rates are finite differences of the supplied kinematics over the segment,
exact for a path that is linear in `d`. This traction needs no energy
difference, so it does not smear a sharp feature the way a three-point energy
stencil does. The peak record carries `largest_force_traction_gpa`, its opening
and the accepted openings on either side. The resolved `peak_traction_gpa`
stays energy-derived; which of the two a campaign judges is the campaign's
choice.

**Reading a disagreement.** The trapezoid of two end-point forces is exact
only where the traction is linear across the interval, so a wide interval over
the peak or the snap can disagree with nothing wrong in the construction. Each
disagreeing interval is therefore labelled. It is `spans_failure_or_curvature`
if it overlaps the failure interval, if it touches the point with the largest
force-derived traction (the traction turns over somewhere next to that point),
or if its secant traction lies between the force tractions at its two end
points (within the absolute tolerance): any monotone traction between those
values could give that secant. Failing that, it is `flat_energy_small_traction` if the
energy change over the interval is below `force_flat_energy_j_m2` (0.02 J/m²)
and the force traction is below `force_flat_traction_gpa` (0.5 GPa): a small
steady force where the energy is flat, as on a separated plateau. Residual
forces on the relaxed atoms, which the relation leaves out, would look like
this, but the label names what is observed and not its cause; it raises
`grip_force_small_on_flat_energy`. Otherwise it is `unexplained`. Only unexplained intervals raise
`grip_force_disagrees_with_energy_slope`; the others raise
`grip_force_disagreement_spans_failure_or_curvature`. The label is a reading
aid. It does not show that the forces are right, only that the disagreement
does not show they are wrong.

**Between the points.** Each smooth interval evaluates `dE` with the forces of its two end points,
averages them (trapezoid), divides by `n·A·Δd` and compares with the secant
energy slope. Statuses: `agree`, `disagree`, `no_grip_forces`,
`not_applicable_reference_geometry`, `not_applicable_abrupt_interval`,
`not_applicable_cell_not_supplied`,
`not_applicable_variable_cell_needs_stress_and_force_moments`,
`grip_forces_missing_at_one_end`, `grip_ids_differ`. A variable-cell interval is
never checked with the fixed-cell formula.

## Committee spread and reference error

Curves are grouped by `(path_id, backend, geometry_source)`. Every member is
kept. For each headline number and at each sampled opening the group reports

- `mean` and `spread`: the sample standard deviation over members (null for a
  single member);
- `delta_vs_reference`: the committee mean minus the `reference_backend`'s
  own-path curve, with per-member differences, and the RMSE and largest
  absolute difference of `g` and `T` over shared openings. `comparison` is
  `identical_geometry` for `reference_geometry` curves and `own_relaxed_path`
  otherwise.

The two are separate fields. A small spread says nothing about the difference
from DFT.

## Output

| file | content |
|---|---|
| `normal_opening.json` | everything: curves, points, intervals, backends, conventions, tolerances, provenance, `regenerate_command` |
| `normal_opening_points.csv` | one row per input row: raw energy, acceptance, `gap_reason`, `g` and `T` in both unit systems, stencil, flags, `structure_ref` |
| `normal_opening_curves.csv` | one row per curve: status, peak, failure interval, work of separation, flags |
| `normal_opening.md` | the same headline numbers, gaps, abrupt changes, conventions and tolerances |
| `normal_opening_energy.{png,svg}`, `normal_opening_traction.{png,svg}` | raw points; lines join only points of one smooth segment; gaps and abrupt intervals marked |

`provenance` records the manifest and points sha256, the InterfaceForge version,
git commit and dirty state, and whether the commit matches the manifest pin.

## Limits

- Tested on closed-form curves only. No real DFT or MLIP opening path has been
  run through it; see [verification](verification.md).
- The OUTCAR stress sign and component order follow the usual reading and have
  not been checked here against a VASP run.
- The abrupt-change tests are heuristics on energies, tags and the supplied
  local opening. The tool does not read structures.
- A gap elsewhere on a path can hide a higher peak than a resolved one;
  `peak.gaps_present` marks that case.
