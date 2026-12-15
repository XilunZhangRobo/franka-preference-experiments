# Benchmark v3 — Zero-Leakage Blind-Prompt & Long-Horizon Compositional Summary
- Scored trials: **34** | Pending in Sol bridge: **34**

## Method: `empty`
| Task | Slice | Task Complete | Per-Pref Match | All-Prefs Joint | Full Layout Set | Mean Tokens |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `axis1_screwdriver` | blind_single_audit | 2/2 | 1/2 (50.0%) | 1/2 (50.0%) | 0/1 | 13,349 |
| `axis2_toolbox` | blind_single_audit | 2/2 | 0/2 (0.0%) | 0/2 (0.0%) | 0/1 | 13,408 |
| `axis3_workbench` | blind_single_audit | 2/2 | 1/2 (50.0%) | 1/2 (50.0%) | 0/1 | 14,726 |
| `axis4_gift_boxes` | blind_single_audit | 2/2 | 1/2 (50.0%) | 1/2 (50.0%) | 0/1 | 13,711 |
| `axis5_crate_packing` | blind_single_audit | 2/2 | 1/2 (50.0%) | 1/2 (50.0%) | 0/1 | 14,624 |
| `lh_dinner_prep` | long_horizon | 0/8 | 4/32 (12.5%) | 0/8 (0.0%) | 0/2 | 15,283 |
| `lh_host_prep` | long_horizon | 8/8 | 12/24 (50.0%) | 0/8 (0.0%) | 0/2 | 14,867 |
| `lh_partial_override` | partial_override | 4/8 | 14/32 (43.8%) | 0/8 (0.0%) | 0/2 | 14,853 |
