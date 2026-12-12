# MACE-Field finite-field report

Model-only unless a DFT reference was supplied. A backend match is not physical validation.

| gate | state | note |
|---|---|---|
| gpu_vs_torch | not_run | no second-backend run of the same checkpoint and head |
| hfo2_response | not_run | DFT labels pending (dry-run plan only) |
| switching_readiness | not_run | needs DFT phase ordering and a held-out reversal path |

## bto_control-fp64-cpu-2026-12-12

model bto_control head Default (mace-field-legacy-v1.0, float64); pending: no DFT labels; results are model-only

## mh0_dielectric-fp64-cpu-2026-12-12

model mh0_dielectric head mp-dielectric (mace-field-torch, float64); pending: no DFT labels; results are model-only

## mh0_ferroelectric-fp64-cpu-2026-12-12

model mh0_ferroelectric head mp-ferroelectric (mace-field-torch, float64); pending: no DFT labels; results are model-only

## mh0_pt_head-fp64-cpu-2026-12-12

model mh0_pt_head head pt_head (mace-field-torch, float64); pending: no DFT labels; results are model-only

