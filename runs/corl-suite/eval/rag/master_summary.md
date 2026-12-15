# CoRL 2027 Full 8-Method Embodied Personalization Report (v6)

## 1. Headline Paired Dual-Persona Comparison (Must Get BOTH Matt AND Xilun Right per Scene)
| Method | Task Completion | Per-Decision Match | Single-Trial Joint | **Paired Dual-Persona (Matt & Xilun)** | L0 Paired (7 scenes) | Strict All-4 | Mean Input Tokens |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No Context (Cold Start)** | 28/28 (100.0%) | 32/56 (57.1%) | 10/28 (35.7%) | **0/14 (0.0%)** | 0/7 | 0/7 | 14,044 |
| **Static Ordinary Note** | 26/28 (92.9%) | 45/56 (80.4%) | 19/28 (67.9%) | **6/14 (42.9%)** | 3/7 | 3/7 | 14,076 |
| **Static Structured Note** | 24/28 (85.7%) | 39/56 (69.6%) | 17/28 (60.7%) | **7/14 (50.0%)** | 3/7 | 3/7 | 14,215 |
| **Mem0-Style Living Text-Only** | 28/28 (100.0%) | 44/56 (78.6%) | 18/28 (64.3%) | **7/14 (50.0%)** | 4/7 | 3/7 | 14,229 |
| **Frozen Single-Clip Visual RAG (K=3)** | 26/28 (92.9%) | 39/56 (69.6%) | 17/28 (60.7%) | **4/14 (28.6%)** | 2/7 | 1/7 | 24,004 |
| **Sleep-Time Living Visual RAG [OURS, tau*=0.675]** | 27/28 (96.4%) | 47/56 (83.9%) | 21/28 (75.0%) | **7/14 (50.0%)** | 3/7 | 2/7 | 22,697 |
| **Sleep-Time Living Visual RAG [OURS, tau=0.50]** | 27/28 (96.4%) | 49/56 (87.5%) | 23/28 (82.1%) | **9/14 (64.3%)** | 4/7 | 4/7 | 24,618 |
| **Oracle 3-Visit Visual Replay (Upper Bound K=3)** | 27/28 (96.4%) | 55/56 (98.2%) | 27/28 (96.4%) | **13/14 (92.9%)** | 6/7 | 6/7 | 24,126 |
| **Full 21-Visit Visual Replay (Unbounded Upper Bound)** | 28/28 (100.0%) | 56/56 (100.0%) | 28/28 (100.0%) | **14/14 (100.0%)** | 7/7 | 7/7 | 84,574 |

## 2. Retriever Ablation (21 Interleaved Episodes per Person, Zero Object Overlap)
| Retriever | Recall@3 | Precision@3 | Recall@5 | MRR |
| --- | :---: | :---: | :---: | :---: |
| **Visual-Only SigLIP** | 42.9% | 42.9% | 56.0% | 0.601 |
| **Raw-Command Text BGE** | 38.1% | 38.1% | 50.0% | 0.684 |
| **Frozen Single-Clip Multi-Facet RAG** | 48.8% | 50.0% | 63.1% | 0.773 |
| **Sleep-Time Living Visual RAG [OURS]** | 48.8% | 50.0% | 65.5% | 0.771 |

## 3. Leave-One-Domain-Out Threshold Calibration & Miss -> YOLO Control
- **AUROC (In-DB vs. Left-Out Domain):** `0.6798` | **Calibrated $\tau^*$:** `0.748`
- **In-DB Hit Rate (TPR):** `50.0%` | **Out-of-Domain False Hit Rate (FPR):** `14.3%`
- **1-Shot Online Learning Flip (MISS -> HIT after 1 clip):** `35.7%`
- **End-to-End LODO YOLO Control:** Cleanly declared MISS on **13/14 (92.9%)**; Task Completion = **14/14 (100.0%)**.

## 4. Context-Saturation Scale Stress Test (N = 21 -> 500 Archived Episodes)
| Archived Episodes (N) | Living RAG Recall@3 | Living RAG Recall@5 | Living RAG Tokens (K=3) | Full Replay Projected Tokens | Hits 1M Limit? |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 21 | 48.8% | 65.5% | 24,126 | 84,604 | No |
| 50 | 48.8% | 64.3% | 24,126 | 182,044 | No |
| 100 | 48.8% | 64.3% | 24,126 | 350,044 | No |
| 250 | 48.8% | 64.3% | 24,126 | 854,044 | No |
| 500 | 48.8% | 64.3% | 24,126 | 1,694,044 | YES |
