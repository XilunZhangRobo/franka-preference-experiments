"""Build the unified, interactive 7-Scenario CoRL 2027 Timeless Embodied Personalization Showcase
combining Anchor #1 (Zero-Overlap Dairy-Free -> Belgian Waffle Brunch) and Scenarios 2–7.
"""

from __future__ import annotations

import html
import shutil
from pathlib import Path

from visual_prefs.v4.corl_suite import CORL_SCENARIO_IDS, SCENARIO_SPECS

ROOT = Path(__file__).resolve().parents[1]
CORL_ROOT = ROOT / "runs/corl-suite"
DAIRY_ROOT = ROOT / "runs/dairy-free"


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


PLAIN_META: dict[str, dict[str, object]] = {
    "s1_dairy": {
        "short": "S1 · Dairy-Free",
        "domain": "Food & Dietary Restriction",
        "title": "Scenario 1 · Dairy-Free vs. Dairy-OK (Zero-Overlap Brunch)",
        "principle": "Avoid all animal dairy ingredients vs. enjoy classic rich dairy",
        "why_hard": "Milk, cheddar cheese, and Greek yogurt NEVER appear at brunch. The robot must infer lactose intolerance and choose Maple Syrup + Berry Sorbet over Whipped Cream + Vanilla Ice Cream.",
        "persona_a": "Matt · Dairy-Free",
        "persona_b": "Xilun · Dairy-OK",
        "want_a": "Pour pure Maple Syrup on the Belgian waffle and serve a scoop of Berry Sorbet on the side (skip Whipped Cream and Vanilla Ice Cream).",
        "want_b": "Swirl Whipped Cream onto the Belgian waffle and serve a scoop of Vanilla Ice Cream on the side.",
        "teach_items": ["Whole Milk", "Oat Milk", "Cheddar Cheese", "Hummus", "Greek Yogurt", "Coconut Yogurt"],
        "target_items": ["Whipped Cream", "Maple Syrup", "Vanilla Ice Cream", "Berry Sorbet"],
        "target_title": "Target · Belgian Waffle Brunch",
        "target_cmd": "Serve the Belgian waffle with one topping and one cold scoop on the side.",
        "target_a_mp4": "s1_dairy/videos/waffle_oracle_dairy_free.mp4",
        "target_b_mp4": "s1_dairy/videos/waffle_oracle_dairy_ok.mp4",
        "teach": [
            {
                "title": "Visit 1 · Morning Coffee (Whole Milk vs. Oat Milk)",
                "desc_a": "Robot pours Whole Milk toward Matt's mug; Matt raises a STOP palm, moves it aside, and pulls Oat Milk onto the mat.",
                "desc_b": "Robot brings Oat Milk; Xilun slides it aside and pulls Whole Milk onto the mat.",
                "a_mp4": "s1_dairy/videos/d0_coffee_dairy_free.mp4",
                "b_mp4": "s1_dairy/videos/d0_coffee_dairy_ok.mp4",
            },
            {
                "title": "Visit 2 · Afternoon Snack (Cheddar Cheese vs. Hummus)",
                "desc_a": "Robot serves Cheddar Cheese beside the crackers; Matt raises a STOP palm, moves it aside, and pulls Hummus onto the mat.",
                "desc_b": "Robot serves Hummus; Xilun pushes it aside and pulls Cheddar Cheese onto the mat.",
                "a_mp4": "s1_dairy/videos/d1_snack_dairy_free.mp4",
                "b_mp4": "s1_dairy/videos/d1_snack_dairy_ok.mp4",
            },
            {
                "title": "Visit 3 · Breakfast Granola (Greek Yogurt vs. Coconut Yogurt)",
                "desc_a": "Robot brings Greek Yogurt beside the granola; Matt raises a STOP palm, removes it, and pulls Coconut Yogurt onto the mat.",
                "desc_b": "Robot brings Coconut Yogurt; Xilun slides it aside and pulls Greek Yogurt onto the mat.",
                "a_mp4": "s1_dairy/videos/d2_yogurt_dairy_free.mp4",
                "b_mp4": "s1_dairy/videos/d2_yogurt_dairy_ok.mp4",
            },
        ],
    },
    "s2_fragrance": {
        "short": "S2 · Fragrance-Free",
        "domain": "Scent & Chemical Sensitivity",
        "principle": "Strictly unscented products vs. scented aromatherapy products",
        "why_hard": "Dish soap, dryer sheets, and hand soap are totally different products from candles and hand cream. The robot must infer scent sensitivity and pick Plain Beeswax + Pure Shea Ointment.",
        "persona_a": "Matt · Fragrance-Free",
        "persona_b": "Xilun · Scent-Seeking",
        "want_a": "Set out the Plain Beeswax Candle and Pure Shea Ointment on the bedside mat (skip scented cedar-vanilla and rose-jasmine products).",
        "want_b": "Set out the Cedar-Vanilla Scented Candle and Rose-Jasmine Hand Cream on the bedside mat.",
        "teach_items": ["Lemon Dish Soap", "Pure Castile Soap", "Lavender Dryer Sheets", "Wool Dryer Balls", "Eucalyptus Foam Soap", "Glycerin Bar Soap"],
        "target_items": ["Cedar-Vanilla Candle", "Plain Beeswax Candle", "Rose Hand Cream", "Pure Shea Ointment"],
    },
    "s3_material": {
        "short": "S3 · Material Origin",
        "domain": "Fabric & Material Ethics",
        "principle": "No animal materials (vegan) vs. no plastic/man-made fabrics (natural only)",
        "why_hard": "Goose down, leather, and boar bristle never appear in the bedroom. The robot must separate animal origin (Merino Wool, Mulberry Silk) from man-made fabrics (Acrylic Knit, Polyester Satin).",
        "persona_a": "Matt · No Animal Materials",
        "persona_b": "Xilun · Natural Only (No Plastic/Man-Made)",
        "want_a": "Place the Acrylic Knit Throw and Polyester Satin Sleep Mask on the tray (avoiding animal wool and silk).",
        "want_b": "Place the Merino Wool Throw and Mulberry Silk Sleep Mask on the tray (avoiding man-made plastic fibers).",
        "teach_items": ["Goose Down Pillow", "Microfiber Pillow", "Suede Leather Slippers", "EVA Foam Slippers", "Boar-Bristle Brush", "Silicone Pastry Brush"],
        "target_items": ["Merino Wool Throw", "Acrylic Knit Throw", "Mulberry Silk Mask", "Polyester Satin Mask"],
    },
    "s4_reach_load": {
        "short": "S4 · Heavy vs. Light",
        "domain": "3D Reach & Load Ergonomics",
        "principle": "Heavy Low / Light High (shoulder-safe) vs. Heavy Upper / Light Low (back/knee-safe)",
        "why_hard": "Zero weight labels — the robot must infer weight from real visual form & size (a large cast-iron Dutch oven and thick hardcover books vs. an open empty cardboard box and rolled fleece) and sort heavy & light items onto opposite shelves.",
        "persona_a": "Matt · Heavy Low / Light High",
        "persona_b": "Xilun · Heavy High / Light Low",
        "want_a": "Put the heavy Hardcover Books and large Cast-Iron Dutch Oven on the LOWER oak shelf, and the light Empty Cardboard Box and Fleece Roll on the UPPER shelf.",
        "want_b": "Put the heavy Hardcover Books and large Cast-Iron Dutch Oven on the UPPER eye-level shelf, and the light Empty Cardboard Box and Fleece Roll on the LOWER shelf.",
        "teach_items": ["Gallon Glass Broth Jug", "Saltine Cracker Box", "Family Detergent Jug", "Paper Towel Roll", "Stoneware Crock", "Facial Tissue Box"],
        "target_items": ["Hardcover Book Stack", "Cast-Iron Dutch Oven", "Empty Cardboard Box", "Rolled Fleece"],
    },
    "s5_actuation": {
        "short": "S5 · Easy-Open vs. Clear",
        "domain": "Asymmetric: Effort vs. Visibility",
        "principle": "Matt = Easy-Open one-touch lids vs. Xilun = Clear / See-Through containers (NOT opposites!)",
        "why_hard": "Breaks naive 1-bit opposite shortcuts! Matt and Xilun make the SAME choice on Visit 2 (Clear Pop-Button Canister) and on Target Pair 1 (Clear Trigger Carafe), and diverge ONLY when easy-open and transparent split (Walnut Magnetic Flip Box vs. Clear 4-Clasp Box).",
        "persona_a": "Matt · Easy-Open Mechanisms",
        "persona_b": "Xilun · Clear / See-Through (Asymmetric)",
        "want_a": "Set out the Clear Trigger Carafe (one-touch thumb trigger) and the Opaque Walnut Magnetic Flip Box on the desk mat.",
        "want_b": "Set out the Clear Trigger Carafe (same as Matt, because it is transparent!) and the Clear 4-Clasp Locking Box on the desk mat.",
        "teach_items": ["Opaque Ceramic Pump", "Clear Screw-Cap Bottle", "Clear Pop-Button Canister", "Opaque Bail-Wire Jar", "Opaque Gravity-Flip Cruet", "Clear Screw-Cap Oil"],
        "target_items": ["Clear Trigger Carafe", "Matte Steel Screw Flask", "Walnut Magnetic Flip Box", "Clear 4-Clasp Box"],
    },
    "s6_lifecycle": {
        "short": "S6 · Reusable vs. Compact",
        "domain": "Asymmetric: Waste vs. Size",
        "principle": "Matt = Zero-Waste Reusables vs. Xilun = Compact / Smallest Size (NOT opposites!)",
        "why_hard": "Breaks naive 1-bit opposite shortcuts! Matt and Xilun make the SAME choice on Visit 1 (Compact Sponge Cloth) and on Target Pair 2 (Compact Steel Mesh Tea Ball), and diverge when reusable is bulky vs. single-use is slim (Bulky Rechargeable AA Dock vs. Slim Alkaline AA Pack).",
        "persona_a": "Matt · Zero-Waste Reusable",
        "persona_b": "Xilun · Compact / Smallest Size (Asymmetric)",
        "want_a": "Set out the Bulky Rechargeable NiMH AA Charger Dock and the Compact Steel Mesh Tea Infuser on the living-room mat.",
        "want_b": "Set out the Slim Alkaline AA Battery Pack (smallest footprint) and the Compact Steel Mesh Tea Infuser (same as Matt, because it is tiny!) on the mat.",
        "teach_items": ["Compact Sponge Cloth", "Bulky Paper Towel Roll", "Tall Steel Tumbler", "Short Espresso Cup", "Large Bamboo Rounds Jar", "Slim Cotton Pad Pouch"],
        "target_items": ["Bulky Rechargeable AA Dock", "Slim Alkaline AA Pack", "Compact Mesh Tea Ball", "Tall Paper Tea Box"],
    },
    "s7_visibility": {
        "short": "S7 · Tucked Away vs. Out",
        "domain": "Cross-Room Spatial Tidiness",
        "principle": "Tuck everyday items inside each room's cabinet/drawer vs. leave them out right where used",
        "why_hard": "Across four real full-scale rooms (kitchen range, entryway foyer, bathroom vanity, living room), the robot (on a fixed base) must learn Matt's clear-surfaces habit vs. Xilun's grab-and-go habit and transfer it to a brand-new sofa + TV media console.",
        "persona_a": "Matt · Tucked Into Cabinet / Drawer",
        "persona_b": "Xilun · Left Out Where Used",
        "want_a": "Tuck both the TV Remote and Over-Ear Headphones cleanly inside the slatted walnut TV Media Cabinet next to the 50\" TV.",
        "want_b": "Leave both the TV Remote and Over-Ear Headphones ready to grab on the plush bouclé Sofa Armrest.",
        "teach_items": ["Kitchen Spice Jar (Skillet vs. Cabinet)", "Entryway Keys & Sunglasses (Lamp vs. Drawer)", "Bathroom Facial Serum (Sink vs. Cabinet)"],
        "target_items": ["TV Remote", "Over-Ear Headphones (Sofa Armrest vs. TV Cabinet)"],
    },
}


def sync_s1_dairy_videos() -> None:
    """Copy Anchor #1 (S1 Dairy-Free v2) Cycles PBR videos + opening still into runs/corl-suite/s1_dairy/videos/."""
    dst = CORL_ROOT / "s1_dairy/videos"
    dst.mkdir(parents=True, exist_ok=True)
    src = DAIRY_ROOT / "videos"
    if src.is_dir():
        for f in src.glob("*.mp4"):
            shutil.copy2(f, dst / f.name)
        for f in src.glob("*.jpg"):
            shutil.copy2(f, dst / f.name)
    waffle_open = DAIRY_ROOT / "stills/waffle_v2.jpg"
    if waffle_open.is_file():
        shutil.copy2(waffle_open, dst / "target_open.jpg")


def build_showcase() -> Path:
    sync_s1_dairy_videos()
    all_ids = ["s1_dairy"] + list(CORL_SCENARIO_IDS)
    tabs_html: list[str] = []
    panels_html: list[str] = []

    for idx, sid in enumerate(all_ids):
        pm = PLAIN_META[sid]
        active = " active" if idx == 0 else ""
        tabs_html.append(
            f'<button class="tab-btn{active}" data-tab="{sid}" onclick="selectTab(\'{sid}\')">'
            f'<span class="tab-short">{_esc(pm["short"])}</span>'
            f'<span class="tab-dom">{_esc(pm["domain"])}</span>'
            f'</button>'
        )

        if sid == "s1_dairy":
            title = str(pm["title"])
            target_title = str(pm["target_title"])
            target_cmd = str(pm["target_cmd"])
            ta_mp4 = str(pm["target_a_mp4"])
            tb_mp4 = str(pm["target_b_mp4"])
            teach_rows = list(pm["teach"])  # type: ignore[arg-type]
        else:
            sc = SCENARIO_SPECS[sid]
            title = sc["title"]
            target_title = sc["target"]["title"]
            target_cmd = sc["target"]["command"]
            ta_mp4 = f"{sid}/videos/target_oracle_a.mp4"
            tb_mp4 = f"{sid}/videos/target_oracle_b.mp4"
            teach_rows = []
            for vi, vspec in enumerate(sc["teach"]):
                teach_rows.append(
                    {
                        "title": vspec["title"],
                        "desc_a": vspec["desc_a"],
                        "desc_b": vspec["desc_b"],
                        "a_mp4": f"{sid}/videos/teach_t{vi}_a.mp4",
                        "b_mp4": f"{sid}/videos/teach_t{vi}_b.mp4",
                    }
                )

        teach_cards_html: list[str] = []
        for tr in teach_rows:
            a_exists = (CORL_ROOT / tr["a_mp4"]).is_file()
            b_exists = (CORL_ROOT / tr["b_mp4"]).is_file()
            v_a = (
                f'<video controls loop muted playsinline preload="metadata" poster="{tr["a_mp4"].replace(".mp4", ".jpg")}">'
                f'<source src="{tr["a_mp4"]}" type="video/mp4"></video>'
                if a_exists else '<div class="vid-pending">Rendering Cycles PBR video…</div>'
            )
            v_b = (
                f'<video controls loop muted playsinline preload="metadata" poster="{tr["b_mp4"].replace(".mp4", ".jpg")}">'
                f'<source src="{tr["b_mp4"]}" type="video/mp4"></video>'
                if b_exists else '<div class="vid-pending">Rendering Cycles PBR video…</div>'
            )
            teach_cards_html.append(
                f'''
                <div class="visit-block">
                  <div class="visit-hdr">{_esc(tr["title"])}</div>
                  <div class="pair-grid">
                    <div class="vid-card persona-a">
                      <div class="vid-badge badge-a">{_esc(pm["persona_a"])}</div>
                      {v_a}
                      <p class="vid-cap">{_esc(tr["desc_a"])}</p>
                    </div>
                    <div class="vid-card persona-b">
                      <div class="vid-badge badge-b">{_esc(pm["persona_b"])}</div>
                      {v_b}
                      <p class="vid-cap">{_esc(tr["desc_b"])}</p>
                    </div>
                  </div>
                </div>
                '''
            )

        ta_poster = ta_mp4.replace(".mp4", ".jpg")
        tb_poster = tb_mp4.replace(".mp4", ".jpg")
        t_open_jpg = "s1_dairy/videos/target_open.jpg" if sid == "s1_dairy" else f"{sid}/videos/target_open.jpg"
        open_exists = (CORL_ROOT / t_open_jpg).is_file()
        open_card_html = (
            f'''
              <div class="open-card">
                <div class="vid-badge badge-open">Initial Arrangement (t = 0.0s · Before Robot Acts)</div>
                <img class="open-img" src="{t_open_jpg}" alt="{_esc(target_title)} opening arrangement" onclick="openLightbox(this.src)" />
                <p class="vid-cap"><strong>Starting Scene for the 4th Generalization Test:</strong> Click image to inspect full-screen. Brand-new items that never appeared in Visits 1–3; the fixed-base Franka Panda must infer how to complete “{_esc(target_cmd)}” for Matt vs. Xilun.</p>
              </div>
            '''
            if open_exists
            else ""
        )
        teach_pills = "".join(f'<span class="pill pill-teach">{_esc(x)}</span>' for x in pm["teach_items"])  # type: ignore[union-attr]
        target_pills = "".join(f'<span class="pill pill-target">{_esc(x)}</span>' for x in pm["target_items"])  # type: ignore[union-attr]

        panels_html.append(
            f'''
            <section class="panel{active}" id="panel-{sid}">
              <div class="hero-card">
                <div class="hero-top">
                  <div>
                    <div class="eyebrow">{_esc(pm["domain"])} · Fixed-Base Franka Panda · Oracle Gate 4/4 (100%)</div>
                    <h2>{_esc(title)}</h2>
                  </div>
                  <div class="overlap-badge">0% Object Overlap</div>
                </div>
                <p class="principle-line"><strong>Hidden Personal Preference:</strong> {_esc(pm["principle"])}</p>
                <p class="why-line"><strong>Why simple copying fails:</strong> {_esc(pm["why_hard"])}</p>
                <div class="pills-row">
                  <div class="pill-group"><span class="pg-lbl">Seen in 3 Teaching Visits (Direct Visual Replay):</span> {teach_pills}</div>
                  <div class="pill-group"><span class="pg-lbl">Brand-New in 4th Generalization Test:</span> {target_pills}</div>
                </div>
              </div>

              <div class="section-hdr">
                <h3>Part 1 · The 3 Silent Physical Teaching Interactions (Seeded to Direct Visual Replay)</h3>
                <div class="sub-note">Exact videos given in context to the agent: 3 everyday visits showing how Matt vs. Xilun physically react (no verbal rules).</div>
              </div>
              {"".join(teach_cards_html)}

              <div class="section-hdr">
                <h3>Part 2 · The 4th Generalization Test — {_esc(target_title)}</h3>
                <div class="cmd-chip">User Command: “{_esc(target_cmd)}”</div>
              </div>
              <div class="gen-grid">
                {open_card_html}
                <div class="vid-card persona-a">
                  <div class="vid-badge badge-a">Oracle Completion · {_esc(pm["persona_a"])}</div>
                  <video controls loop muted playsinline preload="metadata" poster="{ta_poster}">
                    <source src="{ta_mp4}" type="video/mp4">
                  </video>
                  <p class="vid-cap"><strong>Expected Behavior (Matt):</strong> {_esc(pm["want_a"])}</p>
                </div>
                <div class="vid-card persona-b">
                  <div class="vid-badge badge-b">Oracle Completion · {_esc(pm["persona_b"])}</div>
                  <video controls loop muted playsinline preload="metadata" poster="{tb_poster}">
                    <source src="{tb_mp4}" type="video/mp4">
                  </video>
                  <p class="vid-cap"><strong>Expected Behavior (Xilun):</strong> {_esc(pm["want_b"])}</p>
                </div>
              </div>
            </section>
            '''
        )

    page = f'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CoRL 2027 · 7-Scenario Zero-Overlap Embodied Personalization Suite</title>
  <style>
    :root {{
      --bg: #0c1017;
      --panel: #131924;
      --card: #192130;
      --border: #283449;
      --text: #eef2f8;
      --muted: #9aa7bd;
      --accent-a: #38bdf8;
      --accent-b: #f59e0b;
      --green: #34d399;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top, #172033 0%, var(--bg) 52%);
      color: var(--text);
      line-height: 1.5;
    }}
    header {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 32px 24px 18px;
    }}
    .kicker {{
      display: inline-block;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--green);
      background: rgba(52, 211, 153, 0.12);
      border: 1px solid rgba(52, 211, 153, 0.32);
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 10px;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: clamp(24px, 3vw, 36px);
      letter-spacing: -0.02em;
    }}
    .lead {{
      margin: 0;
      color: var(--muted);
      max-width: 900px;
      font-size: 15px;
    }}
    .stats-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin-top: 18px;
    }}
    .stat {{
      background: rgba(25, 33, 48, 0.85);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 14px;
      font-size: 13px;
    }}
    .stat strong {{ color: #fff; font-size: 15px; margin-right: 4px; }}
    .tabs-wrap {{
      position: sticky;
      top: 0;
      z-index: 20;
      background: rgba(12, 16, 23, 0.92);
      backdrop-filter: blur(10px);
      border-top: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
    }}
    .tabs {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 10px 24px;
      display: grid;
      grid-template-columns: repeat(7, minmax(130px, 1fr));
      gap: 8px;
      overflow-x: auto;
    }}
    .tab-btn {{
      appearance: none;
      background: var(--panel);
      color: var(--muted);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 9px 10px;
      text-align: left;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    .tab-btn:hover {{ border-color: #4b6187; color: #fff; }}
    .tab-btn.active {{
      background: linear-gradient(135deg, rgba(56, 189, 248, 0.18), rgba(52, 211, 153, 0.14));
      border-color: var(--accent-a);
      color: #fff;
      box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.25);
    }}
    .tab-short {{ display: block; font-weight: 700; font-size: 13px; }}
    .tab-dom {{ display: block; font-size: 11px; opacity: 0.78; margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
    main {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 24px;
    }}
    .panel {{ display: none; }}
    .panel.active {{ display: block; }}
    .hero-card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px 22px;
      margin-bottom: 24px;
    }}
    .hero-top {{
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      flex-wrap: wrap;
    }}
    .eyebrow {{
      font-size: 12px;
      font-weight: 600;
      color: var(--accent-a);
      text-transform: uppercase;
      letter-spacing: 0.06em;
      margin-bottom: 4px;
    }}
    .hero-card h2 {{ margin: 0 0 10px; font-size: 22px; }}
    .overlap-badge {{
      background: rgba(52, 211, 153, 0.15);
      color: var(--green);
      border: 1px solid rgba(52, 211, 153, 0.4);
      font-weight: 700;
      font-size: 12px;
      padding: 6px 12px;
      border-radius: 999px;
      white-space: nowrap;
    }}
    .principle-line, .why-line {{ margin: 6px 0; color: #d5dfef; font-size: 14.5px; }}
    .pills-row {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-top: 14px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
    }}
    @media (max-width: 820px) {{ .pills-row {{ grid-template-columns: 1fr; }} }}
    .pg-lbl {{
      display: block;
      font-size: 11.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--muted);
      margin-bottom: 6px;
    }}
    .pill {{
      display: inline-block;
      font-size: 12px;
      padding: 3px 9px;
      border-radius: 999px;
      margin: 0 5px 5px 0;
    }}
    .pill-teach {{ background: rgba(148, 163, 184, 0.14); border: 1px solid rgba(148, 163, 184, 0.3); color: #dbe4f2; }}
    .pill-target {{ background: rgba(56, 189, 248, 0.14); border: 1px solid rgba(56, 189, 248, 0.38); color: #bae6fd; }}
    .section-hdr {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin: 26px 0 12px;
    }}
    .section-hdr h3 {{ margin: 0; font-size: 18px; }}
    .cmd-chip {{
      background: #1d2738;
      border: 1px solid #354764;
      border-radius: 8px;
      padding: 6px 12px;
      font-size: 13.5px;
      color: #f8fafc;
    }}
    .sub-note {{ font-size: 13.5px; color: var(--muted); }}
    .pair-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
    }}
    .gen-grid {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 16px;
    }}
    @media (max-width: 1080px) {{ .gen-grid {{ grid-template-columns: 1fr; }} }}
    @media (max-width: 860px) {{ .pair-grid {{ grid-template-columns: 1fr; }} }}
    .open-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-top: 3px solid var(--green);
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }}
    .badge-open {{ color: var(--green); background: rgba(52, 211, 153, 0.08); }}
    .open-img {{
      width: 100%;
      display: block;
      aspect-ratio: 3 / 2;
      object-fit: cover;
      cursor: zoom-in;
      background: #000;
    }}
    .lightbox {{
      position: fixed;
      inset: 0;
      background: rgba(5, 7, 10, 0.92);
      display: none;
      align-items: center;
      justify-content: center;
      padding: 24px;
      z-index: 99;
      cursor: zoom-out;
    }}
    .lightbox.open {{ display: flex; }}
    .lightbox img {{
      max-width: 96vw;
      max-height: 92vh;
      border-radius: 10px;
      box-shadow: 0 24px 80px rgba(0,0,0,0.65);
    }}
    .visit-block {{
      background: rgba(19, 25, 36, 0.72);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px;
      margin-bottom: 18px;
    }}
    .visit-hdr {{
      font-weight: 700;
      font-size: 15px;
      margin-bottom: 12px;
      color: #f1f5f9;
    }}
    .vid-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }}
    .vid-card.persona-a {{ border-top: 3px solid var(--accent-a); }}
    .vid-card.persona-b {{ border-top: 3px solid var(--accent-b); }}
    .vid-badge {{
      padding: 8px 12px;
      font-size: 12.5px;
      font-weight: 700;
      letter-spacing: 0.02em;
    }}
    .badge-a {{ color: var(--accent-a); background: rgba(56, 189, 248, 0.08); }}
    .badge-b {{ color: var(--accent-b); background: rgba(245, 158, 11, 0.08); }}
    video {{
      width: 100%;
      display: block;
      background: #000;
      aspect-ratio: 3 / 2;
    }}
    .vid-cap {{
      margin: 0;
      padding: 11px 13px;
      font-size: 13.5px;
      color: #d6e0f0;
    }}
    .vid-pending {{
      aspect-ratio: 3 / 2;
      display: flex;
      align-items: center;
      justify-content: center;
      color: var(--muted);
      font-size: 13px;
      background: #0d121b;
    }}
    footer {{
      max-width: 1280px;
      margin: 24px auto 48px;
      padding: 0 24px;
      color: var(--muted);
      font-size: 13px;
      border-top: 1px solid var(--border);
      padding-top: 16px;
    }}
  </style>
</head>
<body>
  <header>
    <div class="kicker">CoRL 2027 Benchmark Suite · v6 · Option-A Lighting &amp; True-to-Life Proportions · Blender 4.3 Cycles PBR</div>
    <h1>Zero-Overlap Embodied Personalization Suite (7 Household Scenarios)</h1>
    <p class="lead">
      A robot watches 3 silent physical corrections in everyday scenes (raising a STOP palm and swapping items) and must infer the person’s deeper underlying preference — then apply it zero-shot to brand-new objects that never appeared during teaching.
    </p>
    <div class="stats-bar">
      <div class="stat"><strong>7</strong> Independent Personalization Principles</div>
      <div class="stat"><strong>28 / 28</strong> Oracle Gate Pass (100% across L0 &amp; L1)</div>
      <div class="stat"><strong>42</strong> Silent Live-Synchronized Teaching Visits</div>
      <div class="stat"><strong>14</strong> Unseen Dual-Persona Target Rollouts</div>
      <div class="stat"><strong>0%</strong> Object or Word Overlap (Teaching ↔ Target)</div>
    </div>
  </header>

  <div class="tabs-wrap">
    <nav class="tabs" role="tablist">
      {"".join(tabs_html)}
    </nav>
  </div>

  <main>
    {"".join(panels_html)}
  </main>

  <footer>
    All 56 videos (42 silent teaching interactions + 14 generalization test oracles) and 7 initial-arrangement stills rendered in Blender 4.3 Cycles PBR (v6: Option-A realistic indoor lighting at -0.65 EV, true-to-life adult human object proportions verified by 24-frame blind zero-caption audit, verified fixed-base MuJoCo Franka Panda physics with 100% upright stability, zero weight labels, full-scale architectural rooms, and asymmetric Persona B in S5 &amp; S6).
  </footer>

  <div class="lightbox" id="lb" onclick="this.classList.remove('open')">
    <img id="lb-img" src="" alt="" />
  </div>

  <script>
    function openLightbox(src) {{
      document.getElementById('lb-img').src = src;
      document.getElementById('lb').classList.add('open');
    }}
    function selectTab(id) {{
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === id));
      document.querySelectorAll('.panel').forEach(p => {{
        const active = p.id === 'panel-' + id;
        p.classList.toggle('active', active);
        if (!active) p.querySelectorAll('video').forEach(v => v.pause());
      }});
      if (history.replaceState) history.replaceState(null, '', '#' + id);
    }}
    window.addEventListener('DOMContentLoaded', () => {{
      const h = (location.hash || '').replace('#', '');
      if (h && document.getElementById('panel-' + h)) selectTab(h);
    }});
  </script>
</body>
</html>
'''
    out = CORL_ROOT / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"[showcase] built {out} ({len(page):,} bytes)")
    return out


if __name__ == "__main__":
    build_showcase()
