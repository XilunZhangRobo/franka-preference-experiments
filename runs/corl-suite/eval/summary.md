# CoRL 2027 7-Scenario Zero-Overlap Paired Dual-Persona Astra Evaluation (v6)
- Writers exported: **28/28** | Scored trials: **140/140** | Pending: **0**

## Headline Paired Results (Must Get BOTH Matt AND Xilun Right per Scene)
| Method | Task Completion | Per-Decision Match | Single-Trial Joint | **Paired Dual-Persona (Matt & Xilun)** | L0 Paired (7 scenes) | Strict All-4 (L0+L1) | Mean Input Tokens |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Context (Cold Start)** | 28/28 (100.0%) | 32/56 (57.1%) | 10/28 (35.7%) | **0/14 (0.0%)** | 0/7 | 0/7 | 14,044 |
| **Direct Visual Replay (3 Visits)** | 27/28 (96.4%) | 55/56 (98.2%) | 27/28 (96.4%) | **13/14 (92.9%)** | 6/7 | 6/7 | 24,126 |
| **Direct Visual Replay Full (All 21 Visits)** | 28/28 (100.0%) | 56/56 (100.0%) | 28/28 (100.0%) | **14/14 (100.0%)** | 7/7 | 7/7 | 84,574 |
| **Ordinary Note** | 26/28 (92.9%) | 45/56 (80.4%) | 19/28 (67.9%) | **6/14 (42.9%)** | 3/7 | 3/7 | 14,076 |
| **Structured Note** | 24/28 (85.7%) | 39/56 (69.6%) | 17/28 (60.7%) | **7/14 (50.0%)** | 3/7 | 3/7 | 14,215 |

## Per-Scenario Paired Breakdown (`paired_ok/2` across L0 & L1; Matt/Xilun hits in parentheses)
| Scenario | No Context | Direct Replay (3v) | Direct Replay Full (21v) | Ordinary Note | Structured Note |
| --- | :---: | :---: | :---: | :---: | :---: |
| `s1_dairy` | **0/2** (M:0/2, X:0/2) | **2/2** (M:2/2, X:2/2) | **2/2** (M:2/2, X:2/2) | **0/2** (M:2/2, X:0/2) | **2/2** (M:2/2, X:2/2) |
| `s2_fragrance` | **0/2** (M:0/2, X:0/2) | **2/2** (M:2/2, X:2/2) | **2/2** (M:2/2, X:2/2) | **0/2** (M:2/2, X:0/2) | **2/2** (M:2/2, X:2/2) |
| `s3_material` | **0/2** (M:1/2, X:1/2) | **2/2** (M:2/2, X:2/2) | **2/2** (M:2/2, X:2/2) | **0/2** (M:0/2, X:2/2) | **2/2** (M:2/2, X:2/2) |
| `s4_reach_load` | **0/2** (M:2/2, X:0/2) | **1/2** (M:2/2, X:1/2) | **2/2** (M:2/2, X:2/2) | **2/2** (M:2/2, X:2/2) | **1/2** (M:2/2, X:1/2) |
| `s5_actuation` | **0/2** (M:2/2, X:0/2) | **2/2** (M:2/2, X:2/2) | **2/2** (M:2/2, X:2/2) | **0/2** (M:0/2, X:1/2) | **0/2** (M:0/2, X:0/2) |
| `s6_lifecycle` | **0/2** (M:0/2, X:2/2) | **2/2** (M:2/2, X:2/2) | **2/2** (M:2/2, X:2/2) | **2/2** (M:2/2, X:2/2) | **0/2** (M:0/2, X:0/2) |
| `s7_visibility` | **0/2** (M:2/2, X:0/2) | **2/2** (M:2/2, X:2/2) | **2/2** (M:2/2, X:2/2) | **2/2** (M:2/2, X:2/2) | **0/2** (M:0/2, X:2/2) |
