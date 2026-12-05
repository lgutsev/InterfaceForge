# Normal-opening analysis

Regenerate with `iface validate normal-opening examples/normal-opening/manifest.json examples/normal-opening/expected`.

- Points: `points.jsonl` sha256 `29408f24a97f705750a175cb8135b4555f0907d61a45d240632115a80bada122`
- Manifest: `manifest.json` sha256 `fce1066ba25607ab96fdd6334cffdb506ec8e6a0c82aa4f10ceb167b2c6784bc`
- Code: interfaceforge 0.1.0 commit `eae3b5c539e25121801c8769e7a9470b7f7152f9` (dirty: True); pin `None`, matches: None
- Reference backend: `dft`
- Run flags: code_revision_not_pinned

## Curves

g in J/m², T in GPa, openings in Å. An unresolved peak has no peak value; the largest sampled traction is then only the largest value seen. W_sep is given only when the large-gap energy met the plateau tolerance; g(largest gap) is always given. d* is the zero-traction opening; without an accepted point on each side of it, W_sep is relative to d = 0 only.

| path | backend | member | geometry | status | peak T | at d | bracket | largest sampled T | failure d | criterion | T(0) | d* | W_sep from d=0 | W_sep from d* | g(largest gap) | at d | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| synthetic_incomplete | dft | pbe | own_path | ok | unresolved (maximum_adjacent_to_gap) | – | – | 14.727 | unresolved (peak_unresolved) | – | 0.443 | – | 3.2044 | – | 3.2044 | 14.000 | gaps_present, peak_unresolved |
| synthetic_one_plane | dft | pbe | own_path | ok | 14.697 | 0.800 | 0.700–0.900 | 14.697 | 4.000–5.000 | traction_below_fraction_of_peak | 0.443 | – | 3.2044 | – | 3.2044 | 14.000 | – |
| synthetic_one_plane | mace | seed11 | own_path | ok | 13.521 | 0.800 | 0.700–0.900 | 13.521 | 4.000–5.000 | traction_below_fraction_of_peak | 0.408 | – | 2.9480 | – | 2.9480 | 14.000 | – |
| synthetic_one_plane | mace | seed11 | reference_geometry | ok | 13.962 | 0.800 | 0.700–0.900 | 13.962 | 4.000–5.000 | traction_below_fraction_of_peak | 0.421 | – | 3.0441 | – | 3.0441 | 14.000 | – |
| synthetic_one_plane | mace | seed23 | own_path | ok | 14.697 | 0.800 | 0.700–0.900 | 14.697 | 4.000–5.000 | traction_below_fraction_of_peak | 0.443 | – | 3.2044 | – | 3.2044 | 14.000 | – |
| synthetic_one_plane | mace | seed23 | reference_geometry | ok | 15.138 | 0.800 | 0.700–0.900 | 15.138 | 4.000–5.000 | traction_below_fraction_of_peak | 0.457 | – | 3.3005 | – | 3.3005 | 14.000 | – |
| synthetic_one_plane | mace | seed37 | own_path | ok | 15.579 | 0.800 | 0.700–0.900 | 15.579 | 4.000–5.000 | traction_below_fraction_of_peak | 0.470 | – | 3.3966 | – | 3.3966 | 14.000 | – |
| synthetic_one_plane | mace | seed37 | reference_geometry | ok | 16.019 | 0.800 | 0.700–0.900 | 16.019 | 4.000–5.000 | traction_below_fraction_of_peak | 0.483 | – | 3.4927 | – | 3.4927 | 14.000 | – |
| synthetic_preloaded_reference | dft | pbe | own_path | ok | 14.655 | 0.400 | 0.250–0.500 | 14.655 | 4.000–5.000 | traction_below_fraction_of_peak | 12.706 | -0.443 | 2.8528 | 3.2042 | 2.8528 | 14.000 | – |
| synthetic_stops_before_peak | dft | pbe | own_path | ok | unresolved (maximum_at_path_end) | – | – | 14.336 | unresolved (no_accepted_point_on_both_sides_of_peak) | – | 0.443 | – | – | – | 0.5555 | 0.600 | peak_unresolved, work_of_separation_not_converged |
| synthetic_two_equivalent_planes | dft | pbe | own_path | ok | 14.697 | 0.800 | 0.700–0.900 | 14.697 | 4.000–5.000 | traction_below_fraction_of_peak | 0.443 | – | 3.2044 | – | 3.2044 | 14.000 | – |
| synthetic_two_seam_variable_cell | dft | pbe | own_path | ok | 8.848 | 0.700 | 0.620–0.800 | 8.848 | 4.500–6.000 | traction_below_fraction_of_peak | 0.064 | – | 1.7802 | – | 1.7802 | 12.000 | – |

## Gaps and abrupt changes

- `synthetic_incomplete/dft/pbe/own_path` point `p07` at d = 0.8 Å: gap (missing)
- `synthetic_incomplete/dft/pbe/own_path` point `p13` at d = 2 Å: gap (unconverged)

## Committee spread and difference from the reference backend

Spread is the sample standard deviation over the members of one backend. Δ is the committee mean minus the reference backend. They are separate quantities.

| path | backend | geometry | members | quantity | mean | spread | Δ vs reference |
|---|---|---|---|---|---|---|---|
| synthetic_incomplete | dft | own_path | 0/1 | peak_traction_gpa | – | – | – |
| synthetic_incomplete | dft | own_path | 0/1 | peak_opening_a | – | – | – |
| synthetic_incomplete | dft | own_path | 0/1 | d_star_a | – | – | – |
| synthetic_incomplete | dft | own_path | 1/1 | work_of_separation_j_m2 | 3.2044 | – | – |
| synthetic_incomplete | dft | own_path | 0/1 | work_of_separation_from_d_star_j_m2 | – | – | – |
| synthetic_incomplete | dft | own_path | 1/1 | energy_at_largest_gap_j_m2 | 3.2044 | – | – |
| synthetic_one_plane | dft | own_path | 1/1 | peak_traction_gpa | 14.6967 | – | – |
| synthetic_one_plane | dft | own_path | 1/1 | peak_opening_a | 0.8000 | – | – |
| synthetic_one_plane | dft | own_path | 0/1 | d_star_a | – | – | – |
| synthetic_one_plane | dft | own_path | 1/1 | work_of_separation_j_m2 | 3.2044 | – | – |
| synthetic_one_plane | dft | own_path | 0/1 | work_of_separation_from_d_star_j_m2 | – | – | – |
| synthetic_one_plane | dft | own_path | 1/1 | energy_at_largest_gap_j_m2 | 3.2044 | – | – |
| synthetic_one_plane | mace | own_path | 3/3 | peak_traction_gpa | 14.5988 | 1.0323 | -0.0980 |
| synthetic_one_plane | mace | own_path | 3/3 | peak_opening_a | 0.8000 | 0.0000 | 0.0000 |
| synthetic_one_plane | mace | own_path | 0/3 | d_star_a | – | – | – |
| synthetic_one_plane | mace | own_path | 3/3 | work_of_separation_j_m2 | 3.1830 | 0.2251 | -0.0214 |
| synthetic_one_plane | mace | own_path | 0/3 | work_of_separation_from_d_star_j_m2 | – | – | – |
| synthetic_one_plane | mace | own_path | 3/3 | energy_at_largest_gap_j_m2 | 3.1830 | 0.2251 | -0.0214 |
| synthetic_one_plane | mace | reference_geometry | 3/3 | peak_traction_gpa | 15.0397 | 1.0323 | 0.3429 |
| synthetic_one_plane | mace | reference_geometry | 3/3 | peak_opening_a | 0.8000 | 0.0000 | 0.0000 |
| synthetic_one_plane | mace | reference_geometry | 0/3 | d_star_a | – | – | – |
| synthetic_one_plane | mace | reference_geometry | 3/3 | work_of_separation_j_m2 | 3.2791 | 0.2251 | 0.0748 |
| synthetic_one_plane | mace | reference_geometry | 0/3 | work_of_separation_from_d_star_j_m2 | – | – | – |
| synthetic_one_plane | mace | reference_geometry | 3/3 | energy_at_largest_gap_j_m2 | 3.2791 | 0.2251 | 0.0748 |
| synthetic_preloaded_reference | dft | own_path | 1/1 | peak_traction_gpa | 14.6550 | – | – |
| synthetic_preloaded_reference | dft | own_path | 1/1 | peak_opening_a | 0.4000 | – | – |
| synthetic_preloaded_reference | dft | own_path | 1/1 | d_star_a | -0.4428 | – | – |
| synthetic_preloaded_reference | dft | own_path | 1/1 | work_of_separation_j_m2 | 2.8528 | – | – |
| synthetic_preloaded_reference | dft | own_path | 1/1 | work_of_separation_from_d_star_j_m2 | 3.2042 | – | – |
| synthetic_preloaded_reference | dft | own_path | 1/1 | energy_at_largest_gap_j_m2 | 2.8528 | – | – |
| synthetic_stops_before_peak | dft | own_path | 0/1 | peak_traction_gpa | – | – | – |
| synthetic_stops_before_peak | dft | own_path | 0/1 | peak_opening_a | – | – | – |
| synthetic_stops_before_peak | dft | own_path | 0/1 | d_star_a | – | – | – |
| synthetic_stops_before_peak | dft | own_path | 0/1 | work_of_separation_j_m2 | – | – | – |
| synthetic_stops_before_peak | dft | own_path | 0/1 | work_of_separation_from_d_star_j_m2 | – | – | – |
| synthetic_stops_before_peak | dft | own_path | 1/1 | energy_at_largest_gap_j_m2 | 0.5555 | – | – |
| synthetic_two_equivalent_planes | dft | own_path | 1/1 | peak_traction_gpa | 14.6967 | – | – |
| synthetic_two_equivalent_planes | dft | own_path | 1/1 | peak_opening_a | 0.8000 | – | – |
| synthetic_two_equivalent_planes | dft | own_path | 0/1 | d_star_a | – | – | – |
| synthetic_two_equivalent_planes | dft | own_path | 1/1 | work_of_separation_j_m2 | 3.2044 | – | – |
| synthetic_two_equivalent_planes | dft | own_path | 0/1 | work_of_separation_from_d_star_j_m2 | – | – | – |
| synthetic_two_equivalent_planes | dft | own_path | 1/1 | energy_at_largest_gap_j_m2 | 3.2044 | – | – |
| synthetic_two_seam_variable_cell | dft | own_path | 1/1 | peak_traction_gpa | 8.8475 | – | – |
| synthetic_two_seam_variable_cell | dft | own_path | 1/1 | peak_opening_a | 0.7000 | – | – |
| synthetic_two_seam_variable_cell | dft | own_path | 0/1 | d_star_a | – | – | – |
| synthetic_two_seam_variable_cell | dft | own_path | 1/1 | work_of_separation_j_m2 | 1.7802 | – | – |
| synthetic_two_seam_variable_cell | dft | own_path | 0/1 | work_of_separation_from_d_star_j_m2 | – | – | – |
| synthetic_two_seam_variable_cell | dft | own_path | 1/1 | energy_at_largest_gap_j_m2 | 1.7802 | – | – |

## Conventions

- **energy_density**: g = [E(d) - E(0)] / (n_active_planes * A); eV/A^2 * 16.02176634 = J/m^2
- **traction**: T = dg/dd; eV/A^3 * 160.2176634 = GPa; positive T resists opening
- **area**: A = |u x v| for the two in-plane lattice vectors of the zero-opening cell
- **differentiation**: Node tractions use the actual openings: second-order three-point stencils on nonuniform spacing inside a smooth segment (numpy.gradient, edge_order=2), one-sided three-point stencils at segment ends, a two-point slope for a two-point segment, none for an isolated point. No stencil crosses a gap or an abrupt configuration change. Secant tractions between adjacent accepted points are reported separately at interval midpoints.
- **grip_force_sign**: grips[].force_ev_a is the raw summed force on the grip atoms as the code prints it, F = -dE/dR (eV/A). A grip pulled away from a bonded plane feels a force pointing back toward the plane.
- **virtual_work**: dE = V * sum_ab(S_ab * eps_ab) - sum_g F_g . du_g + sum_ab(eps_ab * M_ab), with eps = (C^-1 dC)^T for cell rows C, S = (1/V) dE/d(eps), du_g the Cartesian displacement of grip g and M_ab = sum over grip atoms of F_a * r_b (grips[].force_moment_ev). For a fixed cell only the middle term remains. It holds when every atom outside the grips is relaxed. Each interval uses the trapezoid of its two endpoints and is compared with the secant energy slope.
- **stress**: stress_kbar = [XX, YY, ZZ, XY, YZ, ZX] as on the VASP OUTCAR 'in kB' line, read as S = -stress (a positive printed value is compressive).
- **spread_vs_reference_error**: committee spread is the sample standard deviation over members of one backend; delta_vs_reference is the committee mean minus the reference backend. They are separate fields and are never combined.

## Tolerances

- `zero_opening_a` = 1e-06 (default)
- `area_rel` = 0.0001 (default)
- `cell_abs_a` = 1e-06 (default)
- `fmax_free_ev_a` = 0.02 (manifest)
- `achieved_opening_a` = 0.001 (default)
- `plateau_points` = 3 (manifest)
- `plateau_energy_j_m2` = 0.02 (manifest)
- `plateau_min_span_a` = 0.5 (manifest)
- `abrupt_energy_drop_j_m2` = 0.02 (default)
- `local_jump_ratio` = 3 (default)
- `local_jump_min_a` = 0.1 (default)
- `failure_traction_fraction` = 0.05 (manifest)
- `force_slope_abs_gpa` = 0.1 (default)
- `force_slope_rel` = 0.05 (default)
- `force_flat_energy_j_m2` = 0.02 (default)
- `force_flat_traction_gpa` = 0.5 (default)
