# Normal-opening example

Synthetic closed-form curves that exercise
[`iface validate normal-opening`](../../docs/normal-opening.md). Nothing here is
DFT or MLIP output; the `dft` and `mace` backend names only drive the reference
and committee logic.

```bash
python examples/normal-opening/make_example.py      # rewrites points.jsonl and manifest.json
iface validate normal-opening examples/normal-opening/manifest.json examples/normal-opening/expected
```

| path | what it shows |
|---|---|
| `synthetic_one_plane` | `g = W[1 − (1 + d/λ)e^(−d/λ)]`, W = 0.2 eV/Å², λ = 0.8 Å, on a nonuniform grid and a tilted cell. Exact peak 14.735 GPa at 0.8 Å, exact W = 3.2044 J/m². One `dft` curve, three `mace` members on their own path and on the reference geometry. |
| `synthetic_two_equivalent_planes` | the same curve with two equivalent planes; identical normalized result |
| `synthetic_incomplete` | one missing and one unconverged point; the peak falls in the gap and is unresolved |
| `synthetic_stops_before_peak` | ends at 0.6 Å; peak and work of separation unresolved, energy at the largest gap returned |
| `synthetic_two_seam_variable_cell` | two Morse seams in a periodic cell, one opens while `c → c + d`; grip forces, force moments and stress reproduce the energy slope |
| `synthetic_preloaded_reference` | the `d = 0` structure sits 0.45 Å beyond the zero-traction opening, so T(0) ≈ 12.7 GPa (exact 12.84); `d*` is found at −0.443 Å (exact −0.45) and the work of separation is given from both `d*` and `d = 0` |

`expected/` holds the tables and report written by the command above; the plots
it also writes there are not tracked. The `provenance` block records the commit
and checkout state the tables were generated from.
