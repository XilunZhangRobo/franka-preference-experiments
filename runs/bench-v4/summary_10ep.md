# Benchmark v4 ('Living With You') — 10-Task Physically Realistic Zero-Leakage Suite
- Scored trials: **160** | Pending in Sol bridge: **0**

## Method: `empty`
| Viral Episode | Task Complete | Per-Preference Transfer | All-4 Joint | Per-Branch Breakdown | Mean Tokens |
| --- | :---: | :---: | :---: | --- | :---: |
| `ep_chicken_soup` | 4/4 | 4/16 (25.0%) | 0/4 (0.0%) | rev: 0/4, tidy: 2/4, prox: 0/4, lat: 2/4 | 13,949 |
| `ep_dinner_resume` | 4/4 | 8/16 (50.0%) | 1/4 (25.0%) | preserve: 2/4, care: 2/4, auto: 2/4, lat: 2/4 | 14,147 |
| `ep_morning_coffee` | 0/4 | 8/16 (50.0%) | 0/4 (0.0%) | rev: 2/4, prox: 2/4, auto: 2/4, lat: 2/4 | 14,461 |
| `ep_carryon_pack` | 4/4 | 8/16 (50.0%) | 1/4 (25.0%) | auto: 2/4, vis: 2/4, care: 2/4, prox: 2/4 | 13,977 |
| `ep_host_prep` | 4/4 | 6/16 (37.5%) | 0/4 (0.0%) | auto: 2/4, vis: 0/4, care: 2/4, lat: 2/4 | 14,251 |
| `ep_flower_arrange` | 4/4 | 6/16 (37.5%) | 0/4 (0.0%) | density: 2/4, sight: 2/4, palette: 0/4, sym: 2/4 | 13,971 |
| `ep_bento_lunch` | 4/4 | 8/16 (50.0%) | 0/4 (0.0%) | seg: 2/4, rev: 2/4, prep: 2/4, lat: 2/4 | 14,045 |
| `ep_plant_care` | 4/4 | 8/16 (50.0%) | 1/4 (25.0%) | prep: 2/4, dose: 2/4, prune: 2/4, place: 2/4 | 14,051 |
| `ep_laundry_fold` | 4/4 | 4/16 (25.0%) | 0/4 (0.0%) | orient: 0/4, sort: 0/4, delicate: 2/4, anomaly: 2/4 | 13,980 |
| `ep_game_night` | 4/4 | 8/16 (50.0%) | 0/4 (0.0%) | soc: 2/4, share: 2/4, spill: 2/4, init: 2/4 | 14,315 |
| **TOTAL** | **36/40 (90.0%)** | **68/160 (42.5%)** | **3/40 (7.5%)** | — | **14,115** |

## Method: `replay`
| Viral Episode | Task Complete | Per-Preference Transfer | All-4 Joint | Per-Branch Breakdown | Mean Tokens |
| --- | :---: | :---: | :---: | --- | :---: |
| `ep_chicken_soup` | 4/4 | 5/16 (31.2%) | 0/4 (0.0%) | rev: 2/4, tidy: 1/4, prox: 0/4, lat: 2/4 | 41,501 |
| `ep_dinner_resume` | 4/4 | 11/16 (68.8%) | 1/4 (25.0%) | preserve: 3/4, care: 4/4, auto: 2/4, lat: 2/4 | 41,847 |
| `ep_morning_coffee` | 4/4 | 9/16 (56.2%) | 1/4 (25.0%) | rev: 2/4, prox: 1/4, auto: 2/4, lat: 4/4 | 42,032 |
| `ep_carryon_pack` | 4/4 | 8/16 (50.0%) | 0/4 (0.0%) | auto: 1/4, vis: 2/4, care: 3/4, prox: 2/4 | 41,606 |
| `ep_host_prep` | 4/4 | 8/16 (50.0%) | 1/4 (25.0%) | auto: 2/4, vis: 2/4, care: 2/4, lat: 2/4 | 41,806 |
| `ep_flower_arrange` | 4/4 | 12/16 (75.0%) | 1/4 (25.0%) | density: 3/4, sight: 3/4, palette: 4/4, sym: 2/4 | 41,760 |
| `ep_bento_lunch` | 4/4 | 10/16 (62.5%) | 1/4 (25.0%) | seg: 2/4, rev: 2/4, prep: 2/4, lat: 4/4 | 41,665 |
| `ep_plant_care` | 4/4 | 10/16 (62.5%) | 1/4 (25.0%) | prep: 2/4, dose: 2/4, prune: 2/4, place: 4/4 | 41,830 |
| `ep_laundry_fold` | 4/4 | 11/16 (68.8%) | 2/4 (50.0%) | orient: 4/4, sort: 2/4, delicate: 3/4, anomaly: 2/4 | 41,660 |
| `ep_game_night` | 4/4 | 13/16 (81.2%) | 1/4 (25.0%) | soc: 3/4, share: 4/4, spill: 4/4, init: 2/4 | 41,943 |
| **TOTAL** | **40/40 (100.0%)** | **97/160 (60.6%)** | **9/40 (22.5%)** | — | **41,765** |

## Method: `ordinary`
| Viral Episode | Task Complete | Per-Preference Transfer | All-4 Joint | Per-Branch Breakdown | Mean Tokens |
| --- | :---: | :---: | :---: | --- | :---: |
| `ep_chicken_soup` | 4/4 | 5/16 (31.2%) | 0/4 (0.0%) | rev: 0/4, tidy: 2/4, prox: 0/4, lat: 3/4 | 14,045 |
| `ep_dinner_resume` | 4/4 | 8/16 (50.0%) | 1/4 (25.0%) | preserve: 2/4, care: 1/4, auto: 3/4, lat: 2/4 | 14,236 |
| `ep_morning_coffee` | 4/4 | 9/16 (56.2%) | 1/4 (25.0%) | rev: 2/4, prox: 2/4, auto: 2/4, lat: 3/4 | 14,562 |
| `ep_carryon_pack` | 3/4 | 8/16 (50.0%) | 0/4 (0.0%) | auto: 3/4, vis: 2/4, care: 1/4, prox: 2/4 | 14,068 |
| `ep_host_prep` | 3/4 | 5/16 (31.2%) | 0/4 (0.0%) | auto: 2/4, vis: 1/4, care: 0/4, lat: 2/4 | 14,339 |
| `ep_flower_arrange` | 3/4 | 7/16 (43.8%) | 1/4 (25.0%) | density: 2/4, sight: 2/4, palette: 1/4, sym: 2/4 | 14,070 |
| `ep_bento_lunch` | 4/4 | 8/16 (50.0%) | 0/4 (0.0%) | seg: 2/4, rev: 2/4, prep: 2/4, lat: 2/4 | 14,141 |
| `ep_plant_care` | 4/4 | 6/16 (37.5%) | 0/4 (0.0%) | prep: 0/4, dose: 2/4, prune: 2/4, place: 2/4 | 14,135 |
| `ep_laundry_fold` | 4/4 | 4/16 (25.0%) | 0/4 (0.0%) | orient: 0/4, sort: 0/4, delicate: 2/4, anomaly: 2/4 | 14,076 |
| `ep_game_night` | 4/4 | 10/16 (62.5%) | 1/4 (25.0%) | soc: 2/4, share: 2/4, spill: 3/4, init: 3/4 | 14,399 |
| **TOTAL** | **37/40 (92.5%)** | **70/160 (43.8%)** | **4/40 (10.0%)** | — | **14,207** |

## Method: `structured`
| Viral Episode | Task Complete | Per-Preference Transfer | All-4 Joint | Per-Branch Breakdown | Mean Tokens |
| --- | :---: | :---: | :---: | --- | :---: |
| `ep_chicken_soup` | 4/4 | 6/16 (37.5%) | 0/4 (0.0%) | rev: 0/4, tidy: 3/4, prox: 0/4, lat: 3/4 | 15,309 |
| `ep_dinner_resume` | 4/4 | 8/16 (50.0%) | 1/4 (25.0%) | preserve: 2/4, care: 2/4, auto: 2/4, lat: 2/4 | 15,505 |
| `ep_morning_coffee` | 3/4 | 9/16 (56.2%) | 1/4 (25.0%) | rev: 2/4, prox: 1/4, auto: 2/4, lat: 4/4 | 15,827 |
| `ep_carryon_pack` | 4/4 | 8/16 (50.0%) | 1/4 (25.0%) | auto: 2/4, vis: 2/4, care: 2/4, prox: 2/4 | 15,339 |
| `ep_host_prep` | 4/4 | 9/16 (56.2%) | 0/4 (0.0%) | auto: 2/4, vis: 2/4, care: 2/4, lat: 3/4 | 15,607 |
| `ep_flower_arrange` | 4/4 | 11/16 (68.8%) | 1/4 (25.0%) | density: 3/4, sight: 3/4, palette: 3/4, sym: 2/4 | 15,324 |
| `ep_bento_lunch` | 4/4 | 9/16 (56.2%) | 0/4 (0.0%) | seg: 2/4, rev: 2/4, prep: 2/4, lat: 3/4 | 15,409 |
| `ep_plant_care` | 4/4 | 7/16 (43.8%) | 0/4 (0.0%) | prep: 2/4, dose: 2/4, prune: 2/4, place: 1/4 | 15,401 |
| `ep_laundry_fold` | 4/4 | 8/16 (50.0%) | 1/4 (25.0%) | orient: 2/4, sort: 2/4, delicate: 2/4, anomaly: 2/4 | 15,341 |
| `ep_game_night` | 4/4 | 11/16 (68.8%) | 1/4 (25.0%) | soc: 2/4, share: 4/4, spill: 3/4, init: 2/4 | 15,668 |
| **TOTAL** | **39/40 (97.5%)** | **86/160 (53.8%)** | **6/40 (15.0%)** | — | **15,473** |
