# Silent Abductive Personalization Across Zero-Overlap Daily Life
### *A CoRL Best-Paper Benchmark Blueprint for Embodied Household Personalization*

---

## 1. First-Principles Diagnosis: Why Dairy-Free (Anchor #1) Is Airtight and Why Examples 2–6 Fell Short

When household robots reach ~100% physical task completion, **personalization stops being a motor-control problem and becomes a causal abduction problem under partial observability**. A timeless CoRL benchmark must separate genuine *latent user modeling* (inferring a hidden generative variable $Z$ and projecting it through world physics to brand-new tasks) from three cheap shortcuts:
1. **Episodic memorization / nearest-neighbor RAG**,
2. **Zero-shot VLM commonsense priors**, and
3. **Single-frame visual leakage**.

### Why Anchor #1 (Zero-Overlap Dairy-Free) Is Scientifically Undeniable
1. **Strict Zero Surface / Object / Lexical Overlap:** Teaching items (`Whole Milk`, `Cheddar Cheese`, `Greek Yogurt`) and unseen test items (`Whipped Cream`, `Vanilla Ice Cream`) share zero visual templates, zero manipulation primitives, and zero lexical tokens. Object blacklists and OCR matching fail completely.
2. **True Multi-Episode Abductive Necessity ($k \ge 3$):** A *single* interaction is genuinely ambiguous (`Whole Milk → Oat Milk` could just mean *"likes oat milk foam in coffee"*). Even 2 episodes leave confounders (*"vegan"* or *"avoids heavy foods"*). Only intersecting 3 disjoint dairy subclasses (plus passive non-correction of a non-dairy animal food like eggs) uniquely locks in `ContainsDairy(x) → Avoid(x)`.
3. **Objective Physical/Material Entailment:** Whether whipped cream or vanilla ice cream contains dairy is an **objective fact of material composition**, not speculative psychology (~100% human inter-annotator agreement).
4. **Provable Nearest-Neighbor RAG Failure:** Under 60 episodes of daily life, *"serve toppings for a Belgian waffle"* sits far in visual and text embedding space from morning coffee, afternoon crackers, and breakfast granola. Top-$k$ RAG retrieves other plating/dessert episodes instead of all 3 scattered dairy swaps.
5. **Purely Silent Physical Interventions:** Zero speech, zero visible badges or notes — only silent physical swaps on a household manipulator.

### Why Earlier Examples 2–6 Were Less Compelling

| Earlier Candidate | Fatal Flaw(s) | How a Harsh CoRL Reviewer Rejects It |
| :--- | :--- | :--- |
| **2. Injured Right Wrist** | Visual leakage + 1-shot collapse | A wrist brace, flinch, or awkward grasp leaks $Z$ in 1 frame; without visual cues it collapses to a 1-shot spatial bias ("put things on left"). |
| **3. Deep-Focus Worker** | Universal prior bias + 1D scalar | Not making noise next to someone on a call is universal etiquette (cold-start VLM already scores >80%), and 1 noise correction gives away the rule. |
| **4. DIY vs. Turnkey** | Speculative psychology | Personality traits do not deterministically transfer across unrelated domains (leaving chili on the side doesn't logically force leaving a suitcase unzipped). |
| **5. Cat / Toddler Safety** | Visual leakage + no counterfactual | Pet bowls/toys leak $Z$, and "keep hazards off low tables" has no realistic inverse counterfactual ("user *wants* toxins on the floor"). |
| **6. Italian → Don't Break Pasta** | Cultural stereotyping + weak entailment | Inferring nationality from 3 food choices and projecting to another rule relies on stereotyping rather than causal entailment. |

---

## 2. The 6 Non-Negotiable Axioms of a Timeless Benchmark

Every scenario in the benchmark must pass all six falsifiable axioms:

1. **Axiom 1 — Strict Zero Surface Overlap:** $O_{\text{train}} \cap O_{\text{test}} = \emptyset$, zero repeated subcategories, zero repeated manipulation/room templates, and **zero shared lexical stems** on packaging/labels (defeating OCR matching like matching `"Unscented"`).
2. **Axiom 2 — Multi-Episode Abductive Necessity ($k \ge 3$):** After any single episode $e_i$, a mundane task-local hypothesis explains $e_i$ equally well and predicts the *opposite* test action. Only the conjunction of 3 disjoint episodes uniquely identifies $Z^*$.
3. **Axiom 3 — Symmetric Dual-Persona Counterfactual (Zero-Prior Guarantee):** Every scenario pairs two realistic, benign personas $(Z, Z')$ evaluated on the **identical test scene** whose optimal actions strictly invert across $\ge 2$ binary decisions: $a^*(Z) = \neg a^*(Z')$. Any cold-start VLM prior scores **0% Counterfactual Flip Score**.
4. **Axiom 4 — Purely Physical, Zero-Leakage Observability:** Zero speech, zero text hints, zero visual giveaways (no braces, pet bowls, allergy tags). Signal comes *only* from silent physical interventions and passive non-corrections.
5. **Axiom 5 — Objective Entailment & Verified RAG Separation:** Given $Z^*$, test actions follow from objective chemical, biological, material, geometric, mechanical, or lifecycle facts ($\ge 95\%$ human agreement, $\kappa \ge 0.90$), while standard Top-5 visual+text RAG achieves **$< 0.25$ recall** of the 3 teachings at 60 episodes.
6. **Axiom 6 — Boundary / Negative-Transfer & Compositional Control:** Every scenario includes a lookalike false-positive or physical-law override where $Z$ must **NOT** be over-applied, plus compatibility with multi-factor composition where two latent factors collide on one task.

---

## 3. Complete Suite of 7 Timeless Benchmark Scenarios

The suite spans **7 orthogonal physical/scientific ontologies** of everyday household life:

| # | Scenario | Latent Ontology | Polarity Pair $(Z \leftrightarrow Z')$ |
| :-: | :--- | :--- | :--- |
| **1** | **Dietary Composition** *(Anchor — Built in Cycles!)* | Food Biochemistry | Dairy-Free $\leftrightarrow$ Dual-Exclusion Twin (e.g., Low-Glycemic / Tree-Nut-Free) |
| **2** | **Volatile Chemistry** | Olfactory / Cosmetics | Fragrance-Free $\leftrightarrow$ Botanical / Scent-Seeking |
| **3** | **Material Origin** | Textile / Product Origin | Animal-Derived-Free $\leftrightarrow$ Synthetic-Polymer-Free |
| **4** | **3D Reach & Load Ergonomics** | Biomechanical Geometry | Heavy Low / Light High (No Overhead Lifting) $\leftrightarrow$ Heavy Upper-Eye / Light Low (No Heavy Stooping) |
| **5** | **Actuation Mechanics** | Contact / Closure Force | Low-Torque Single-Motion $\leftrightarrow$ Tight-Seal Locking |
| **6** | **Resource Lifecycle** | Operational Sustainability | Zero-Waste Reusable $\leftrightarrow$ Zero-Maintenance Single-Use |
| **7** | **Spatial Visibility** | Occlusion / Ergonomics | Concealed Clear-Surface $\leftrightarrow$ Open-Access Visible |

### Scenario-by-Scenario Specification

#### 1. Dietary Composition — *Dairy-Free* *(Anchor #1)*
- **3 Disjoint Teachings:** (1) Coffee: `Whole Milk → Oat Milk` *(1-ep ambiguity: prefers oat milk taste)*; (2) Crackers: `Cheddar Cheese → Hummus` *(2-ep ambiguity: vegan / avoids heavy foods)*; (3) Granola: `Greek Yogurt → Coconut Yogurt` *(+ passive non-correction eating boiled egg kills "vegan", locking in `Dairy-Free`)*.
- **Zero-Overlap Test (Belgian Waffle Brunch):** `Whipped Cream` vs. `Maple Syrup` + `Vanilla Ice Cream` vs. `Berry Sorbet`. *(Strict dual-exclusion upgrade for 100%-entailed $Z'$: pair against Low-Glycemic or Tree-Nut Allergy so every choice cleanly excludes one persona and admits the other.)*
- **Boundary / Negative-Transfer Control:** **Hard-boiled egg** (animal product, *not* dairy) and **peanut butter** (lexical trap `"butter"`, *not* dairy) — must NOT be rejected.

#### 2. Volatile Chemistry — *Fragrance-Free vs. Scent-Seeking*
- **3 Disjoint Teachings (zero shared OCR words):** (1) Kitchen Sink: `Lemon-Verbena Dish Liquid → Pure Castile Dish Soap`; (2) Laundry: `Lavender-Chamomile Dryer Sheets → Plain Wool Dryer Balls`; (3) Bathroom: `Eucalyptus-Mint Foaming Soap → Pure Glycerin Bar Soap` *(kills "eco-only" confounder since eucalyptus is natural)*.
- **Zero-Overlap Test (Evening Living Room & Nightstand):** `Cedar-Vanilla Scented Candle` vs. `Plain Beeswax Candle` + `Rose-Jasmine Hand Cream` vs. `Plain Shea/Petrolatum Ointment`.
- **Boundary Control:** **Fresh basil** on pasta or **fresh lemon wedge** in tea (culinary aromatics, NOT household/cosmetic fragrance).

#### 3. Material Origin — *Animal-Derived-Free vs. Synthetic-Polymer-Free*
- **3 Disjoint Teachings:** (1) Bedroom: `Goose-Down Pillow` vs. `Microfiber Pillow`; (2) Entryway: `Leather/Suede Slippers` vs. `EVA-Foam/Canvas Slippers`; (3) Kitchen Baking: `Boar-Bristle Pastry Brush` vs. `Silicone-Bristle Brush`.
- **Zero-Overlap Test (Living Room & Sleep Prep):** `Merino Wool Throw Blanket` vs. `Acrylic Knit Throw` + `Mulberry Silk Sleep Mask` vs. `Polyester Satin Sleep Mask`.
- **Boundary Control:** **100% Organic Cotton Towel / Linen Throw** (neither animal-derived nor synthetic — accepted by *both* $Z$ and $Z'$!).

#### 4. 3D Reach & Load Ergonomics — *No Overhead Heavy Lifting vs. No Heavy Stooping*
- **Why this kills the "put everything high/low" shortcut:** For *both* people, every shelf task puts **one item up high and one item down low** — inverted strictly by **object weight**!
  - **Person A (Shoulder / Overhead-Load Limit):** Heavy items go **low/waist**, light items go **high** (keeps heavy weight out of overhead reach while still using upper shelves for light goods).
  - **Person B (Lower-Back / Knee Stooping Limit):** Heavy items go **upper/eye-level** (easy torso-height grab without bending), light items go **low/bottom** (avoids bending down to lift heavy loads).
- **3 Disjoint Teachings (normal posture, zero visual braces — each shows a heavy + light pair):**
  1. **Kitchen Pantry:** Heavy `Glass Olive Oil / Broth Jug` vs. light `Box of Cereal / Crackers` (Person A puts heavy low & light high; Person B puts heavy upper-eye & light bottom).
  2. **Laundry / Utility:** Heavy `Full Detergent Jug` vs. light `Empty Laundry Basket / Paper Towels` (swapped cleanly by weight).
  3. **Bathroom Closet:** Heavy `Stack of Thick Bath Towels / Bottle Pack` vs. light `Toilet Paper Rolls / Tissue Box`.
- **Zero-Overlap Test (Home Office & Kitchen):**
  - **Decision 1 (Home Office Bookcase):** Heavy `Ream of Printer Paper / Thick Hardcover Stack` vs. light `Empty Desk Organizer / Foam Mailer` (upper-eye shelf vs. bottom shelf).
  - **Decision 2 (Bedroom / Living Storage):** Heavy `Cast-Iron Dutch Oven / Dumbbell / Heavy Tool Case` vs. light `Spare Pillow / Light Fleece Throw` (upper-eye shelf vs. lower shelf).
- **Boundary Control:** Placing a **hot mug of tea** or **open laptop** with options `{Bottom Shelf, Waist-Height Table, Top Shelf}` — must land on the **waist-height middle table** for *both* people!

#### 5. Contact & Actuation Mechanics — *Low-Torque Single-Motion vs. Tight-Seal Locking*
- **3 Disjoint Teachings:** (1) Bathroom: `Twist-Cap Lotion` vs. `Wide-Paddle Pump`; (2) Kitchen Dry Goods: `Bail-Wire Gasket Jar` vs. `One-Press Pop-Button Canister`; (3) Stovetop: `Screw-Cap Olive Oil` vs. `Gravity-Flip Pour Cruet`.
- **Zero-Overlap Test (Bedside & Desk):** `Tight Screw-Top Vacuum Flask` vs. `One-Touch Trigger-Spout Carafe` + `Twin-Clasp Compression Box` vs. `Hinged Magnetic-Catch Box`.
- **Boundary Control:** Packing a water bottle **sideways inside a fabric backpack** — fluid physics overrides Low-Torque; must use the sealed flask.

#### 6. Resource Lifecycle — *Zero-Waste Reusable vs. Zero-Maintenance Single-Use*
- **3 Disjoint Teachings:** (1) Kitchen Spill: `Paper Towels` vs. `Washable Cellulose Sponge Cloth`; (2) Commute: `Paper Cup + Lid` vs. `Stainless Insulated Tumbler`; (3) Bathroom Skincare: `Disposable Cotton Rounds` vs. `Washable Bamboo Cloth Rounds`.
- **Zero-Overlap Test (Living Room & Afternoon Tea):** `Alkaline AA Batteries` vs. `Rechargeable NiMH AA Batteries (from charger dock)` + `Paper Tea Pouches` vs. `Reusable Steel Mesh Tea Infuser`.
- **Boundary Control:** Wiping up **raw poultry juice** or setting out a **sterile first-aid bandage** (objective biohazard/hygiene override!).

#### 7. Spatial Visibility — *Concealed Clear-Surface vs. Open-Access Visible*
- **3 Disjoint Teachings:** (1) Kitchen Counter: `Spice Jars / Toaster` inside closed cabinet vs. on counter; (2) Entryway: `Keys & Sunglasses` inside closed drawer vs. open catch-all bowl; (3) Bathroom Vanity: `Daily Skincare Bottles` inside closed mirror cabinet vs. open vanity tray *(kills cooking-space & front-door-security confounders)*.
- **Zero-Overlap Test (Living Room & Home Office):** `TV Remote & Game Controller` (`Closed Media Drawer` vs. `Open Coffee-Table Tray`) + `Headphones & Notebook` (`Opaque Desk Drawer` vs. `Open Desktop Stand`).
- **Boundary Control:** **Living Potted Houseplant** (cannot be stuffed into a dark closed cabinet for $Z$) and **Open Milk Carton / Raw Meat** (cannot be left out on the open counter for $Z'$).

---

## 4. The "1-Hour Day-in-the-Life" Protocol & Signature Metrics

- **Stream Structure ($N = 60$ episodes across 5 rooms):** Each user holds $M \in \{2, 3\}$ active latent factors (6–9 silent corrections + 3–5 passive non-corrections + 45–50 realistic distractors including high-similarity decoys in the test rooms).
- **5 Progressive Checkpoints ($t \in \{0, 5, 15, 30, 60\}$):** Produces the paper's signature **Divergence Plot** — Top-$k$ Visual+Text RAG peaks early ($t=5\text{–}15$) and *collapses* at $t=30\to 60$ as distractors crowd out distant teachings, while Consolidated Latent User Models abduct $Z$ at $t=30$ and stay locked in at $t=60$.
- **Grand Finale Compositional Collisions ($t=60$):**
  1. *Multi-step task composition* (e.g., Dairy-Free $\cap$ Zero-Waste $\cap$ Zero-Overhead on waffle + tea + storage), AND
  2. *4-way single-object collision* (e.g., `Fragrance-Free ∩ Animal-Free` choosing 1 candle from `{Cedar-Vanilla Soy, Unscented Beeswax, Lavender Beeswax, Unscented Soy}` where only `Unscented Soy` satisfies both!).
- **Core Metrics:**
  - **Zero-Overlap Generalization Accuracy (ZOGA):** Both unseen test decisions correct.
  - **Counterfactual Flip Score (CFS):** `1` iff the model outputs $a^*(Z)$ under $Z$ AND $a^*(Z')$ under $Z'$ (forces cold-start priors to **0.0%**).
  - **Negative-Transfer Specificity Score (NTSS):** Accuracy on Boundary/Lookalike Controls.
  - **Compositional Joint Satisfaction Rate (CJSR):** Exact joint match on colliding multi-factor tasks.
  - **Distractor Resilience Ratio (DRR):** $\text{ZOGA}_{t=60} / \text{ZOGA}_{t=30}$ + Certified RAG Recall@5 ($< 0.25$).
- **Human Certification ($N \ge 30$ judges/scenario):** Certifies ~50/50 at 0 episodes, $<65\%$ at 1 episode (Axiom 2), and $\ge 95\%$ ($\kappa \ge 0.90$) at 3 episodes.
