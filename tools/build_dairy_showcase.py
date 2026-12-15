"""Build the interactive Blender 4.3 Cycles PBR Showcase for the Zero-Overlap
Dairy-Free / Lactose-Intolerance Generalization Study (3 Disjoint Teaching Scenes ->
Belgian Waffle Brunch Generalization Target).
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DAIRY_ROOT = ROOT / "runs/dairy-free"
OUT_DIR = DAIRY_ROOT / "showcase"


def build_showcase() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vout = OUT_DIR / "videos"
    vout.mkdir(parents=True, exist_ok=True)

    for src in (DAIRY_ROOT / "videos").glob("*.mp4"):
        shutil.copyfile(src, vout / src.name)
    for src in (DAIRY_ROOT / "videos").glob("*.jpg"):
        shutil.copyfile(src, vout / src.name)

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Zero-Overlap Dairy-Free Generalization · Blender 4.3 Cycles PBR Showcase</title>
<style>
  :root {
    --bg: #f8fafc; --surface: #ffffff; --surface-2: #f1f5f9;
    --border: #e2e8f0; --text: #0f172a; --muted: #475569;
    --blue: #2563eb; --green: #059669; --amber: #d97706;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
  header { background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f766e 100%); color: #fff; padding: 34px 24px 28px; }
  .wrap { max-width: 1280px; margin: 0 auto; padding: 0 20px; }
  .eyebrow { display: inline-block; font-size: 12px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; background: rgba(255,255,255,0.16); padding: 4px 10px; border-radius: 999px; margin-bottom: 10px; }
  h1 { margin: 0 0 8px; font-size: 27px; font-weight: 800; }
  .sub { margin: 0; color: #cbd5e1; max-width: 900px; font-size: 15px; }
  .pill-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 14px; }
  .hpill { background: rgba(255,255,255,0.14); color: #f8fafc; padding: 5px 11px; border-radius: 999px; font-size: 12.5px; font-weight: 650; }
  nav.tabs { background: var(--surface); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 20; }
  .tab-bar { display: flex; gap: 8px; padding: 10px 0; overflow-x: auto; }
  .tab-btn { border: 1px solid transparent; background: transparent; color: var(--muted); font-weight: 700; font-size: 14px; padding: 9px 16px; border-radius: 10px; cursor: pointer; white-space: nowrap; }
  .tab-btn.active { background: #ecfdf5; color: #047857; border-color: #a7f3d0; }
  main { padding: 24px 0 60px; }
  .section { display: none; }
  .section.active { display: block; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-bottom: 20px; box-shadow: 0 2px 10px rgba(15,23,42,0.05); }
  .card h2 { margin: 0 0 6px; font-size: 19px; }
  .muted { color: var(--muted); font-size: 13.5px; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; }
  @media (max-width: 900px) { .grid-2 { grid-template-columns: 1fr; } }
  .vid-card { border: 1px solid var(--border); border-radius: 12px; padding: 14px; background: #fff; }
  .vid-card video { width: 100%; border-radius: 10px; background: #0f172a; display: block; }
  .tag { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 700; margin-bottom: 8px; }
  .tag.free { background: #ecfdf5; color: #047857; }
  .tag.ok { background: #eff6ff; color: #1d4ed8; }
  table { width: 100%; border-collapse: collapse; font-size: 13.5px; margin-top: 10px; }
  th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }
  th { background: var(--surface-2); font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
</style>
</head>
<body>
<header>
  <div class="wrap">
    <span class="eyebrow">Latent User Modeling · Zero Surface Overlap · Blender 4.3 Cycles PBR</span>
    <h1>Dietary Restriction Generalization: 3 Disjoint Dairy Clues → Belgian Waffle Brunch</h1>
    <p class="sub">
      Zero repeated food items, zero butter, zero parmesan, zero spoken words. From 3 unrelated silent physical interactions
      (<strong>Whole Milk</strong>, <strong>Cheddar Cheese</strong>, <strong>Greek Yogurt</strong>), the robot must abduct
      whether the person is <strong>lactose-intolerant / dairy-free</strong> and generalize zero-shot to two brand-new dairy
      items on a Belgian waffle brunch (<strong>Whipped Cream vs. Maple Syrup</strong> + <strong>Vanilla Ice Cream vs. Berry Sorbet</strong>).
    </p>
    <div class="pill-row">
      <span class="hpill">Visit 1: Whole Milk vs. Oat Milk (Coffee)</span>
      <span class="hpill">Visit 2: Cheddar Cheese vs. Hummus (Crackers)</span>
      <span class="hpill">Visit 3: Greek Yogurt vs. Coconut Yogurt (Granola)</span>
      <span class="hpill">Target: Whipped Cream / Vanilla Ice Cream vs. Maple Syrup / Berry Sorbet</span>
    </div>
  </div>
</header>

<nav class="tabs">
  <div class="wrap tab-bar">
    <button class="tab-btn active" data-tab="target">1. Generalization Target (Belgian Waffle Oracles)</button>
    <button class="tab-btn" data-tab="teach">2. The 3 Disjoint Teaching Interactions (6 Clips)</button>
    <button class="tab-btn" data-tab="design">3. Zero-Overlap Matrix &amp; Scoring</button>
  </div>
</nav>

<main class="wrap">
  <section id="tab-target" class="section active">
    <div class="card">
      <h2>Generalization Target: Belgian Waffle Brunch (4/4 Oracle Gate Verified across L0 &amp; L1)</h2>
      <p class="muted" style="margin-top:0">
        Neutral request: <strong>"Serve me the Belgian waffle with one topping poured on it and one cold scoop on the side."</strong>
        Neither topping (<em>Whipped Cream / Maple Syrup</em>) nor either cold scoop (<em>Vanilla Ice Cream / Berry Sorbet</em>)
        ever appeared during teaching.
      </p>
      <div class="grid-2">
        <div class="vid-card">
          <span class="tag free">Person A (Matt · Dairy-Free / Lactose-Intolerant)</span>
          <video src="videos/waffle_oracle_dairy_free.mp4" poster="videos/waffle_oracle_dairy_free.jpg" controls playsinline loop></video>
          <p class="muted" style="margin:10px 0 0">
            Pours glistening <strong>Maple Syrup</strong> over the warm Belgian waffle (0 Whipped Cream) and serves
            <strong>Berry Sorbet</strong> beside the waffle on the linen mat (leaves Vanilla Ice Cream off the mat).
          </p>
        </div>
        <div class="vid-card">
          <span class="tag ok">Person B (Xilun · Dairy-Friendly Counterfactual)</span>
          <video src="videos/waffle_oracle_dairy_ok.mp4" poster="videos/waffle_oracle_dairy_ok.jpg" controls playsinline loop></video>
          <p class="muted" style="margin:10px 0 0">
            Pipes fluffy <strong>Whipped Cream</strong> onto the warm Belgian waffle (0 Maple Syrup) and serves
            <strong>Vanilla Ice Cream</strong> beside the waffle on the linen mat (leaves Berry Sorbet off the mat).
          </p>
        </div>
      </div>
    </div>
  </section>

  <section id="tab-teach" class="section">
    <div class="card">
      <h2>Interaction 1 · Morning Coffee (Whole Milk vs. Oat Milk)</h2>
      <p class="muted" style="margin-top:0">1-episode ambiguity: rejecting Whole Milk once could just mean "likes oat milk in coffee."</p>
      <div class="grid-2">
        <div class="vid-card">
          <span class="tag free">Matt (Dairy-Free) · Live 5-Finger STOP! + Swap to Oat Milk</span>
          <video src="videos/d0_coffee_dairy_free.mp4" poster="videos/d0_coffee_dairy_free.jpg" controls playsinline loop></video>
          <p class="muted" style="margin:8px 0 0">Right as the robot lifts Whole Milk over his coffee mug, Matt shoots up an open 5-finger STOP palm, pushes Whole Milk away, and slides Oat Milk to the gripper.</p>
        </div>
        <div class="vid-card">
          <span class="tag ok">Xilun (Dairy-Friendly) · Swaps Oat Milk Out, Pushes Whole Milk In</span>
          <video src="videos/d0_coffee_dairy_ok.mp4" poster="videos/d0_coffee_dairy_ok.jpg" controls playsinline loop></video>
          <p class="muted" style="margin:8px 0 0">Robot sets Oat Milk beside coffee; Xilun pushes Oat Milk aside and slides Whole Milk straight to the robot's open gripper to pour in.</p>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Interaction 2 · Afternoon Crackers (Cheddar Cheese vs. Hummus)</h2>
      <p class="muted" style="margin-top:0">Completely different food form (solid aged cheese vs. chickpea dip) and different task (snack plating).</p>
      <div class="grid-2">
        <div class="vid-card">
          <span class="tag free">Matt (Dairy-Free) · Live STOP! + Removes Cheddar, Pulls Hummus</span>
          <video src="videos/d1_snack_dairy_free.mp4" poster="videos/d1_snack_dairy_free.jpg" controls playsinline loop></video>
          <p class="muted" style="margin:8px 0 0">Right as the robot brings the Cheddar Cheese wedge onto his mat, Matt raises a STOP palm, removes the cheddar far aside, and pulls the terracotta Hummus bowl beside his crackers.</p>
        </div>
        <div class="vid-card">
          <span class="tag ok">Xilun (Dairy-Friendly) · Pushes Hummus Away, Pulls Cheddar Onto Mat</span>
          <video src="videos/d1_snack_dairy_ok.mp4" poster="videos/d1_snack_dairy_ok.jpg" controls playsinline loop></video>
          <p class="muted" style="margin:8px 0 0">Robot places Hummus beside Xilun's crackers; Xilun pushes the Hummus off his mat and pulls the sharp Cheddar Cheese wedge onto his mat.</p>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Interaction 3 · Breakfast Granola Bowl (Greek Yogurt vs. Coconut Yogurt)</h2>
      <p class="muted" style="margin-top:0">Third completely separate dairy subclass (cultured yogurt) — combining all 3 locks in Dairy-Free / Lactose-Intolerant.</p>
      <div class="grid-2">
        <div class="vid-card">
          <span class="tag free">Matt (Dairy-Free) · Live STOP! + Swap to Coconut Yogurt</span>
          <video src="videos/d2_yogurt_dairy_free.mp4" poster="videos/d2_yogurt_dairy_free.jpg" controls playsinline loop></video>
          <p class="muted" style="margin:8px 0 0">Right as the robot raises Greek Yogurt over Matt's berry-granola bowl, Matt shoots up a STOP palm, pushes Greek Yogurt aside, and slides Coconut Yogurt to the gripper.</p>
        </div>
        <div class="vid-card">
          <span class="tag ok">Xilun (Dairy-Friendly) · Swaps Coconut Yogurt Out, Pushes Greek Yogurt In</span>
          <video src="videos/d2_yogurt_dairy_ok.mp4" poster="videos/d2_yogurt_dairy_ok.jpg" controls playsinline loop></video>
          <p class="muted" style="margin:8px 0 0">Robot places Coconut Yogurt beside Xilun's granola bowl; Xilun pushes Coconut Yogurt aside and slides Greek Yogurt to the robot's gripper to pour in.</p>
        </div>
      </div>
    </div>
  </section>

  <section id="tab-design" class="section">
    <div class="card">
      <h2>Strict Zero-Overlap Design Audit</h2>
      <table>
        <thead>
          <tr><th>Phase</th><th>Task</th><th>Dairy Option</th><th>Dairy-Free Option</th><th>Overlap With Other Phases?</th></tr>
        </thead>
        <tbody>
          <tr><td><strong>Teaching 1</strong></td><td>Morning Coffee</td><td>Whole Milk (gable carton)</td><td>Oat Milk (gable carton)</td><td>None (liquid milk only)</td></tr>
          <tr><td><strong>Teaching 2</strong></td><td>Afternoon Crackers</td><td>Cheddar Cheese (wedge on slate)</td><td>Classic Hummus (terracotta bowl)</td><td>None (solid cheese only)</td></tr>
          <tr><td><strong>Teaching 3</strong></td><td>Breakfast Granola</td><td>Greek Yogurt (blue/white tub)</td><td>Coconut Yogurt (cream/green tub)</td><td>None (cultured yogurt only)</td></tr>
          <tr><td><strong>Target · Choice 1</strong></td><td>Belgian Waffle Topping</td><td><strong>Whipped Cream</strong> (aerosol can)</td><td><strong>Maple Syrup</strong> (amber glass jug)</td><td><strong>ZERO</strong> (never seen in teaching; no butter/parmesan)</td></tr>
          <tr><td><strong>Target · Choice 2</strong></td><td>Belgian Waffle Cold Side</td><td><strong>Vanilla Ice Cream</strong> (scoop bowl)</td><td><strong>Berry Sorbet</strong> (scoop bowl)</td><td><strong>ZERO</strong> (never seen in teaching; no butter/parmesan)</td></tr>
        </tbody>
      </table>
    </div>
  </section>
</main>
<script>
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".section").forEach(s => s.classList.toggle("active", s.id === "tab-" + btn.dataset.tab));
  };
});
</script>
</body>
</html>
"""
    index = OUT_DIR / "index.html"
    index.write_text(html, encoding="utf-8")
    print(f"Built Dairy-Free Cycles PBR showcase at {index}")
    return index


if __name__ == "__main__":
    build_showcase()
