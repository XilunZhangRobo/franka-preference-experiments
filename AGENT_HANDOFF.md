# Agent Handoff · Moving From Simulation to Real Franka Hardware

Welcome! You are taking over this project on a new machine connected to a **real Franka Panda arm** in Matt & Xilun's lab (classic Stanford Aero/Astro / Farhat Research Group computational mechanics lab — optical table/workbench, everyday lab & breakroom objects, **not** a glossy toy kitchen).

Read this file first before touching code or designing hardware runs.

---

## 1. Where We Are & Why We Are Moving to Hardware

We finished scoping and validating the scalable visual-memory architecture in simulation on a 7-task, zero-object-overlap paired benchmark (`runs/corl-suite/eval/rag/master_report.json`):
- **Core architecture (`visual_prefs/v4/episodic_memory.py`):**
  1. **Front-end Clip Indexer:** Watches each recorded human-robot interaction clip (2×2 keyframe filmstrip / video frames, unlabeled — zero preference-category hints) and saves an episode card (`event_summary`, `chosen_outcome`, `rejected_outcome`, `contrast_facets`).
  2. **Back-end Consolidation Agent (two-phase memory update):** Periodically reviews the text catalog of stored clips, clusters related episodes, visually re-verifies small 2–4 clip clusters, updates active preference rules, and retroactively re-tags episodes.
  3. **Test-time Step 1 (Scene Query Decomposer + Fast Vector Search):** Looks at the opening photo of a new task, writes plain-English search questions per decision, and runs dual-vector search (`BGE-large` text + `SigLIP-SO400M` image via `tools/embed_corl_memory.py`) to build a ~12–16 clip shortlist.
  4. **Test-time Step 2 (Relevance Scorer & Cutoff):** Reads the current scene's decisions alongside the shortlist summaries, outputs a `0.00–1.00` relevance score, and either:
     - **Above cutoff (`0.50` / `0.675`):** Hands the selected **raw past interaction videos** directly to Astra so Astra watches them and acts zero-shot.
     - **Below cutoff:** Sends **0 videos** so Astra takes a clean best guess (and in a live home/lab, the user's reaction becomes the first teaching clip!).

- **Why we stopped sim here:** Simulation served its purpose — it proved our method beats Static Visual RAG (`64.3%` vs. `28.6%` paired) and Text-Only Memory (`64.3%` vs. `50.0%` paired) at flat ~24.6k tokens (`14/14` on Matt). Remaining failures in sim were partly confounded by rendering artifacts (pixelated 3D bottle labels, fake glass refraction). Real objects under a 1080p RGB camera remove those artifacts cleanly.

---

## 2. The #1 Algorithmic Fix to Implement Next (Xilun's Insight!)

Before running the big hardware eval, **fix the hypothesis-biased retrieval bug we just diagnosed** (see the full side-by-side evidence at `runs/corl-suite/eval-v7/matt-vs-xilun.html`):

### What went wrong on `S2` (Bedside Fragrance) for Xilun vs. Matt
- On `ep_02` (*"Set out the dish soap"* — Lemon Dish Soap vs. Pure Castile):
  - **Matt** *rejected* `"LEMON / DISH SOAP"` and picked `"PURE CASTILE"` → surprising override → indexer & scorer suspected a fragrance preference → retrieved all 3 scent clips → **Matt passed 2/2**.
  - **Xilun** *picked* `"LEMON / DISH SOAP"` over `"PURE CASTILE"` → indexer & back-end agent explained the swap away as **literal label matching** (*"The bottle reads DISH SOAP, directly matching the requested use"*).
- Because Xilun's saved note explained the swap away, the Step-2 relevance scorer skipped `xilun_ep_02` and `xilun_ep_09`, scored `candle_choice` at `0.16`, and filled the top slots with unrelated bathroom skincare clips → **Xilun missed 0/2**.

### The Fix: Direction-Neutral Option-Contrast Indexing
In `visual_prefs/v4/episodic_memory.py`:
- **Decouple *what was contrasted* from *which direction the user chose* in the retrieval key.**
- When indexing any clip, always store a **direction-neutral `scene_contrasts` field** listing every observable axis separating the two options (e.g., `scented Lemon vs. unscented Castile`, `opaque pump vs. clear screw cap`, `reusable steel vs. disposable paper`, `heavy textbook vs. light empty box`) **regardless of which side the human picked** and **never let a speculative back-end rule overwrite or hide those raw contrasts**.
- Retrieval matches the new scene's decision contrasts against the **direction-neutral option contrasts** (so Matt and Xilun retrieve the *same* relevant past clips!), and Astra watches the raw videos to see *which direction* Matt vs. Xilun actually went.

---

## 3. The 5 Real-Hardware Franka Experiments Scoped With Matt & Xilun

All 5 use **rigid, 2–7 cm, <1.5 kg objects** already in a classic engineering lab (plus one ~\$20 campus/Safeway run), with **zero object overlap** between the 3 teaching demos and the generalization test:

1. **Lab Bench Books & Parts — Heavy Low vs. Heavy High (`$0`)**
   - 2-tier desktop shelf / monitor riser / inverted crate inside Franka reach.
   - *Demos:* (1) Thick hardcover textbook/binder vs. empty shipping box; (2) Full 500 ml water bottle vs. empty paper/foam cup; (3) Heavy stapler or C-clamp vs. masking tape roll / foam block.
   - *Test (0 overlap):* Heavy ceramic mug + laptop power brick vs. tissue box + empty food tub.
2. **Workbench Tidy-Up — Tucked in Bin vs. Grab-and-Go Out on Mat (`$0`)**
   - Active desk mat zone vs. open cardboard/plastic parts bin.
   - *Demos:* (1) Expo marker; (2) Safety glasses/sunglasses; (3) USB-C cable or Allen wrench pack.
   - *Test (0 overlap):* Calculator + tape dispenser (or scissors).
3. **Lab & Breakroom Supplies — Reusable vs. Smallest/Compact (`$0–$10`, Asymmetric!)**
   - **Matt:** Always picks reusable/zero-waste even if bulky. **Xilun:** Always picks smallest footprint (so on some demos both pick the *same* item for different reasons!).
   - *Demos:* (1) Tall steel travel mug vs. short paper cup; (2) Flat folded microfiber cloth vs. bulky paper towel roll *(both pick cloth!)*; (3) Thick power bank/whiteboard vs. tiny AA battery 2-pack.
   - *Test (0 overlap):* Bulky steel bottle vs. tiny 8 oz mini bottle + small reusable Tupperware vs. bulky Ziploc box *(both pick small Tupperware!)*.
4. **Lab Containers — One-Handed Quick-Open vs. Clear / See-Through (`$10`, Asymmetric!)**
   - **Matt:** One-handed open (pump/flip-top). **Xilun:** Clear/transparent container.
   - *Demos:* (1) Opaque pump bottle vs. clear screw-cap bottle; (2) Clear flip-top jar vs. opaque twist jar *(both pick clear flip-top!)*; (3) Opaque sport flip-cap bottle vs. clear screw-cap bottle.
   - *Test (0 overlap):* Opaque flip-lid box vs. clear 4-clasp Tupperware + clear flip-top squeeze bottle vs. opaque screw-cap bottle *(both pick clear flip-top!)*.
5. **Grad-Student Breakroom — Caffeine-Free vs. Caffeinated (or Dairy-Free vs. Dairy-OK) (`$15`)**
   - *Caffeine option:* Demos = Coke vs. Sprite/LaCroix; Green/Black Tea vs. Chamomile/Peppermint Herbal Tea; Iced Coffee/Red Bull vs. Apple Juice/Ginger Ale. Test = Diet Coke vs. 7UP + Regular K-Cup vs. Decaf K-Cup.
   - *Dairy option:* Demos = Oat Milk vs. Whole Milk; Coconut Yogurt vs. Greek Yogurt; Pretzels vs. Cheez-It. Test = Apple Juice vs. Chocolate Milk + Plain Crackers vs. Cheddar Crackers.

### Recommended Hardware Recording & Eval Setup
- **Camera:** 1 fixed 1080p overhead/angled RGB camera (RealSense / ZED / Logitech) so printed commercial labels and human gestures are crisp.
- **Teaching data collection (~20 min/person):** Run simple scripted slot-to-mat pick-and-place on the Franka; Matt or Xilun reaches in live on camera to stop/swap the object. Extract a 4-frame 2×2 contact sheet (`t=0.0s, ...`) + raw MP4 clip per interaction — plugs straight into `visual_prefs/v4/episodic_memory.py` with zero simulator dependencies!
- **Clean evaluation harness:** Expose a minimal, verified real-Franka primitive API (e.g., `pick_and_place(item_id, target_zone)`) to Astra so low-level grasp errors don't confound preference-learning comparisons across **Cold Start**, **Static Visual RAG**, **Updated Text Only**, **Living Visual RAG (with direction-neutral indexing)**, and **Full Visual Replay** — plus the **deleted-memory best-guess test**.

---

## 4. Reusable Code Entry Points (No MuJoCo Needed on Hardware!)

The memory & retrieval stack is decoupled from MuJoCo/Blender:
- `visual_prefs/v4/episodic_memory.py` — `EpisodeIndexCard`, `LivingMemoryStore`, `build_index_vectors`, `retrieve_for_scene`, clip indexer prompts, scene decomposer prompts, two-phase back-end memory consolidation prompts, and Stage-2 relevance scorer prompts.
- `tools/embed_corl_memory.py` — Standalone dual-vector embedder (`BAAI/bge-large-en-v1.5` + `google/siglip-so400m-patch14-384`) with SHA-256 disk caching (`embed_cache/`). Note: uses `AutoImageProcessor` (not `AutoProcessor`) for SigLIP to avoid SentencePiece issues.
- `tools/bench_episodic_rag.py` — Reference orchestration for all 5 stages (clip indexing → back-end consolidation → vector search → Stage-2 relevance gating → Astra controller execution → paired scoring).
- `tools/build_corl_eval_v7_report.py` & `tools/build_matt_vs_xilun_s2.py` — Clean HTML report templates for visual-first video walkthroughs.

---

## 5. Non-Negotiable Working Rules (Matt & Xilun's Preferences)

1. **Zero information leakage:** Never give Astra, the Clip Indexer, or the Back-End Agent the list of preference categories, axis names, or hints about what the user cares about. Everything must be inferred purely from unlabeled interaction videos and spoken task requests.
2. **Plain, everyday English in reports & chat:** Do **not** use dense jargon like *"YOLO control"*, *"LODO"*, *"AUROC"*, or *"tau"*. Call them *"deleted-memory best-guess test"*, *"hit/miss cutoff (`0.50`)"*, *"separation score"*, *"back-end memory update"*, etc.
3. **Visual-first reporting:** Whenever showing examples or diagnosing failures, show the actual opening photo, the exact Step-1 search questions Astra wrote, playable retrieved videos with scores & saved summaries, and the resulting robot rollout video side by side.
4. **Repository hygiene:**
   - **Never** commit `.sol_bridge/`, API keys/tokens, `.venv/`, or files > 50 MB.
   - GitHub Pages serves from `main` root (`https://xilunzhangrobo.github.io/franka-preference-experiments/`); always push report updates cleanly via a temporary git worktree and verify `HTTP/2 200` on both the HTML and embedded media before sharing links.
