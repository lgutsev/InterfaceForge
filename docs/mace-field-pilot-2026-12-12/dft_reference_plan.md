# DFT reference plan (dry run; nothing submitted)

Protocol: PBE (GGA = PE); matches OMat/MP PBE training data of MH-0; ENCUT 600 eV; EFIELD_PEAD (PEAD finite homogeneous field, insulators only) with LCALCPOL Berry phase; never the slab dipole-correction EFIELD/LDIPOL.

| priority | frame | kind | field (V/Å) | purpose | labels available | labels missing |
|---|---|---|---|---|---|---|
| 0 | HfO2_Pca21__d7 | field | +0.0000, +0.0010, +0.0000 | sign probe: verify EFIELD_PEAD sign/units and energy definition | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 1 | HfO2_Pca21__d7 | field | +0.0000, +0.0010, +0.0000 | minimal budget: displaced frame, ±smallest field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 1 | HfO2_Pca21__d7 | field | +0.0000, -0.0010, +0.0000 | minimal budget: displaced frame, ±smallest field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 1 | HfO2_Pca21__d7 | field | 0 | minimal budget: displaced frame, ±smallest field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 1 | HfO2_Pca21__d7 | field | 0 | noise floor: tighter EDIFF repeat of zero-field frame | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 2 | HfO2_Pca21__d7__inv | field | +0.0000, +0.0010, +0.0000 | reversed domain of displaced frame | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 2 | HfO2_Pca21__d7__inv | field | +0.0000, -0.0010, +0.0000 | reversed domain of displaced frame | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 2 | HfO2_Pca21__d7__inv | field | 0 | reversed domain of displaced frame | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 3 | HfO2_P21c__d7 | field | +0.0000, +0.0010, +0.0000 | minimal budget: displaced frame, ±smallest field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 3 | HfO2_P21c__d7 | field | +0.0000, -0.0010, +0.0000 | minimal budget: displaced frame, ±smallest field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 3 | HfO2_P21c__d7 | field | 0 | minimal budget: displaced frame, ±smallest field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 3 | HfO2_P21c__d7 | field | 0 | noise floor: tighter EDIFF repeat of zero-field frame | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 3 | HfO2_P21c | dfpt | 0 | zero-field DFPT Born charges | none | Born effective charges; epsilon_inf; forces |
| 3 | HfO2_P42nmc__d7 | field | +0.0000, +0.0000, +0.0010 | minimal budget: displaced frame, ±smallest field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 3 | HfO2_P42nmc__d7 | field | +0.0000, +0.0000, -0.0010 | minimal budget: displaced frame, ±smallest field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 3 | HfO2_P42nmc__d7 | field | 0 | minimal budget: displaced frame, ±smallest field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 3 | HfO2_P42nmc__d7 | field | 0 | noise floor: tighter EDIFF repeat of zero-field frame | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 3 | HfO2_P42nmc | dfpt | 0 | zero-field DFPT Born charges | none | Born effective charges; epsilon_inf; forces |
| 3 | HfO2_Pca21 | dfpt | 0 | zero-field DFPT Born charges | none | Born effective charges; epsilon_inf; forces |
| 4 | HfO2_P21c__d7 | field | +0.0000, +0.0030, +0.0000 | linearity: larger field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 4 | HfO2_P21c__d7 | field | +0.0000, -0.0030, +0.0000 | linearity: larger field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 4 | HfO2_P42nmc__d7 | field | +0.0000, +0.0000, +0.0030 | linearity: larger field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 4 | HfO2_P42nmc__d7 | field | +0.0000, +0.0000, -0.0030 | linearity: larger field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 4 | HfO2_Pca21__d7 | field | +0.0000, +0.0030, +0.0000 | linearity: larger field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 4 | HfO2_Pca21__d7 | field | +0.0000, -0.0030, +0.0000 | linearity: larger field | none | energy (electric enthalpy, definition to verify); forces; stress; Berry-phase polarization (ionic+electronic, quantum); band gap |
| 5 | HfO2_P21c | relax | 0 | phase ordering: consistent zero-field relaxation | none | relaxed cell; energy per formula unit; polarization |
| 5 | HfO2_P42nmc | relax | 0 | phase ordering: consistent zero-field relaxation | none | relaxed cell; energy per formula unit; polarization |
| 5 | HfO2_Pca21 | relax | 0 | phase ordering: consistent zero-field relaxation | none | relaxed cell; energy per formula unit; polarization |

Total jobs: 28 ({'dfpt': 3, 'field': 22, 'relax': 3}).

Each 'field' job is one ISYM=0 SCF (12-atom HfO2, KSPACING 0.25 => ~6x6x6 k-points). Time one zero-field job on the target machine and multiply; EFIELD_PEAD SCFs typically need more electronic steps than zero field. DFPT and relaxation are separate costs.
