# Franka Preference Experiments · Living Episodic Visual Memory

Learning unspoken user preferences from **silent physical human-robot interactions** (zero spoken explanations), consolidating them into a scalable visual memory database, and transferring them **zero-shot to brand-new objects** on a Franka Panda robot.

> **New agent picking this up on the Franka hardware machine? Start by reading [`AGENT_HANDOFF.md`](AGENT_HANDOFF.md).**

---

## Live Visual Reports (GitHub Pages)

- **Main Evaluation Report (Plain-English Walkthroughs, Videos & 9-Method Results):**
  https://xilunzhangrobo.github.io/franka-preference-experiments/corl-suite/eval-v7/
- **Matt vs. Xilun Side-by-Side Retrieval Diagnosis (`S2` Bedside Fragrance):**
  https://xilunzhangrobo.github.io/franka-preference-experiments/corl-suite/eval-v7/matt-vs-xilun.html
- **Full 7-Task Cycles PBR Environment & Teaching Video Showcase (`v6`, 56 videos):**
  https://xilunzhangrobo.github.io/franka-preference-experiments/corl-suite/v6/

---

## Quick Start on a New Machine

```bash
git clone -b corl-experiments-2026-12 --single-branch https://github.com/XilunZhangRobo/franka-preference-experiments.git
cd franka-preference-experiments
uv sync
```

Verify the saved memory & retrieval pipeline works immediately (uses the cached 15 MB `.npy` embeddings in `runs/corl-suite/eval/rag/embed_cache/`, so this runs even without a GPU):

```bash
PYTHONPATH=. uv run python tools/build_corl_eval_v7_report.py
PYTHONPATH=. uv run python tools/build_matt_vs_xilun_s2.py
```

If you want to recompute dense embeddings locally on GPU (`BAAI/bge-large-en-v1.5` + `google/siglip-so400m-patch14-384`), see `tools/embed_corl_memory.py`.

---

## Key Simulation Results (CoRL 7-Task Zero-Overlap Benchmark)

Each user (**Matt** vs. **Xilun**) has **21 past interaction videos** (3 teaching clips per domain × 7 domains) with **zero object overlap** between teaching clips and the test scene. A method only scores a **Paired Pass** when it gets **both Matt and Xilun** completely right on the same scene (14 pairs = 7 tasks × 2 mirrored layouts):

| Method | Task Complete | Single-Person Match | Paired (Both Matt & Xilun) | Avg Input Tokens |
|---|---:|---:|---:|---:|
| No History (Cold Start) | 28/28 (100.0%) | 11/28 (39.3%) | **0/14 (0.0%)** | 14,044 |
| Static Search (Tag Once, Never Update, K=3) | 26/28 (92.9%) | 17/28 (60.7%) | **4/14 (28.6%)** | 24,004 |
| Static Ordinary Note (Text Only) | 26/28 (92.9%) | 19/28 (67.9%) | **6/14 (42.9%)** | 14,076 |
| Static Structured Note (Text Only) | 24/28 (85.7%) | 18/28 (64.3%) | **7/14 (50.0%)** | 14,215 |
| Back-End Updated Text Only (No Videos) | 28/28 (100.0%) | 20/28 (71.4%) | **7/14 (50.0%)** | 14,229 |
| Our Method · Strict Cutoff (`0.675`) | 27/28 (96.4%) | 19/28 (67.9%) | **7/14 (50.0%)** | 22,697 |
| **Our Method · Recall-First Cutoff (`0.50`)** | **27/28 (96.4%)** | **23/28 (82.1%)** | **9/14 (64.3%)** | **24,618** |
| Oracle 3-Clip Visual Replay (Upper Bound) | 27/28 (96.4%) | 26/28 (92.9%) | **13/14 (92.9%)** | 24,126 |
| Full 21-Clip Visual Replay (All History) | 28/28 (100.0%) | 28/28 (100.0%) | **14/14 (100.0%)** | 84,574 |

- **Matt alone:** `14/14 (100.0%)` with Our Method (`0.50` cutoff).
- **Deleted-memory best-guess test:** When all 3 clips for a domain are deleted from memory, the relevance gate cleanly returns `"No match — 0 videos"` on **13/14 (92.9%)** and completes **14/14 (100.0%)** tasks cleanly.
- **Scaling:** Full visual replay hits the 1M-token context wall around ~295 stored clips (`1.69M` tokens at 500 clips), while our retrieval stays flat at **~24.6k tokens**.

---

## Repository Map

| Path | What lives here |
|---|---|
| `AGENT_HANDOFF.md` | **Starter guide for the next agent** (hardware plan, direction-neutral indexing fix, code entry points, working rules) |
| `visual_prefs/v4/episodic_memory.py` | **Core hardware-ready memory engine** — clip indexing, scene query decomposition, back-end memory consolidation, vector search, two-stage relevance gating |
| `tools/embed_corl_memory.py` | Local GPU/CPU dual-vector embedder (`BGE-large` text + `SigLIP-SO400M` image) with disk caching |
| `tools/bench_episodic_rag.py` | Full 5-stage evaluation orchestrator (indexing → back-end updates → retrieval → gating → Astra rollouts → scoring) |
| `tools/bench_corl_suite.py` | Zero-leakage paired dual-persona evaluation harness & baseline runners |
| `tools/build_corl_eval_v7_report.py` | Plain-English visual report builder (`runs/corl-suite/eval-v7/index.html`) |
| `tools/build_matt_vs_xilun_s2.py` | Side-by-side Matt vs. Xilun diagnostic page builder (`runs/corl-suite/eval-v7/matt-vs-xilun.html`) |
| `visual_prefs/v4/corl_suite.py` & `cycles_studio.py` | 7-task MuJoCo simulation environments & photorealistic Blender Cycles PBR renderer |
| `docs/corl_personalization_blueprint.md` | Original CoRL 7-task benchmark design & persona taxonomy |
| `runs/corl-suite/eval/` | All saved JSON results, living memory snapshots (`t=7, 14, 21`), `two_stage_gate.json`, `master_report.json`, trial traces, and cached embeddings |
| `runs/corl-suite/eval-v7/` | Rendered HTML reports + 15 Cycles PBR Astra rollout videos |

---

## Branch Layout

- `corl-experiments-2026-12` (this branch): Full code, tools, docs, tests, cached embeddings, and structured experiment results (`runs/`).
- `main`: GitHub Pages static showcase & evaluation HTML/video bundles (`corl-suite/v6/`, `corl-suite/eval-v7/`, etc.).
- `mujoco`: Earlier simulator baseline branch prior to the CoRL 7-task & Living Episodic Visual RAG suite.
