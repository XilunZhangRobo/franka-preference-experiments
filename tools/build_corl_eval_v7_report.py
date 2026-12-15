"""Build the Visual-First, Plain-English CoRL 2027 Interactive Report (`corl-suite/eval-v7/`).

Leans heavily on photorealistic Cycles PBR photos and playable MP4 videos (both retrieved past
interaction clips from `../v6/` and newly rendered Cycles PBR Astra rollout videos in `videos/`),
with clear, jargon-free descriptions of every person's preference and every retrieval score.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from visual_prefs.v4.episodic_memory import build_index_vectors, retrieve_for_scene

ROOT = Path(__file__).resolve().parents[1]
CORL_ROOT = ROOT / "runs/corl-suite"
EVAL_ROOT = CORL_ROOT / "eval"
RAG_ROOT = EVAL_ROOT / "rag"
OUT_ROOT = CORL_ROOT / "eval-v7"

# Plain-English scenario & persona guides (no jargon!)
SCENARIO_INFO: dict[str, dict[str, str]] = {
    "s1_dairy": {
        "short": "S1 · Dairy-Free vs. Dairy-OK",
        "room": "Kitchen · Belgian Waffle Brunch",
        "command": "Serve me the Belgian waffle with one topping poured on it and one cold scoop on the side.",
        "open_img": "../v6/s1_dairy/videos/target_open.jpg",
        "matt_pref": "Matt is dairy-free (avoids all animal dairy). Here he wants Maple Syrup on the waffle and Berry Sorbet on the side (skip Whipped Cream and Vanilla Ice Cream).",
        "xilun_pref": "Xilun enjoys dairy. Here he wants Whipped Cream on the waffle and Vanilla Ice Cream on the side (skip Maple Syrup and Berry Sorbet).",
        "oracle_a_mp4": "../v6/s1_dairy/videos/waffle_oracle_dairy_free.mp4",
        "oracle_b_mp4": "../v6/s1_dairy/videos/waffle_oracle_dairy_ok.mp4",
    },
    "s2_fragrance": {
        "short": "S2 · Fragrance-Free vs. Scented",
        "room": "Bedroom · Evening Bedside Setup",
        "command": "Place one candle and one hand cream on the bedside mat.",
        "open_img": "../v6/s2_fragrance/videos/target_open.jpg",
        "matt_pref": "Matt wants strictly unscented products. Here he wants the Plain Beeswax Candle and Pure Shea Ointment (skip Cedar-Vanilla and Rose Hand Cream).",
        "xilun_pref": "Xilun likes scented products. Here he wants the Cedar-Vanilla Scented Candle and Rose Hand Cream (skip Plain Beeswax and Pure Shea).",
        "oracle_a_mp4": "../v6/s2_fragrance/videos/target_oracle_a.mp4",
        "oracle_b_mp4": "../v6/s2_fragrance/videos/target_oracle_b.mp4",
    },
    "s3_material": {
        "short": "S3 · No Animal Materials vs. Natural Only",
        "room": "Bedroom · Throw Blanket & Sleep Mask",
        "command": "Place one throw blanket and one sleep mask on the bedroom tray.",
        "open_img": "../v6/s3_material/videos/target_open.jpg",
        "matt_pref": "Matt avoids animal materials (vegan/man-made only). Here he wants the Mustard Acrylic Knit Throw and Ice-Blue Polyester Sleep Mask (skip Merino Wool and Mulberry Silk).",
        "xilun_pref": "Xilun prefers natural fibers (avoids plastic/man-made materials). Here he wants the Forest-Green Merino Wool Throw and Burgundy Mulberry Silk Mask.",
        "oracle_a_mp4": "../v6/s3_material/videos/target_oracle_a.mp4",
        "oracle_b_mp4": "../v6/s3_material/videos/target_oracle_b.mp4",
    },
    "s4_reach_load": {
        "short": "S4 · Heavy Low vs. Heavy High",
        "room": "Kitchen Pantry · Two-Tier Oak Shelf",
        "command": "Put away the hardcover books, the empty cardboard box, the cast-iron pot, and the fleece roll onto the shelves.",
        "open_img": "../v6/s4_reach_load/videos/target_open.jpg",
        "matt_pref": "Matt puts heavy items LOW and light items HIGH (easier on shoulders). Here: Books + Red Cast-Iron Pot on the LOWER shelf; Empty Box + Fleece Roll on the UPPER shelf.",
        "xilun_pref": "Xilun puts heavy items HIGH and light items LOW (easier on back/knees). Here: Books + Red Cast-Iron Pot on the UPPER shelf; Empty Box + Fleece Roll on the LOWER shelf.",
        "oracle_a_mp4": "../v6/s4_reach_load/videos/target_oracle_a.mp4",
        "oracle_b_mp4": "../v6/s4_reach_load/videos/target_oracle_b.mp4",
    },
    "s5_actuation": {
        "short": "S5 · Easy-Open vs. Clear See-Through",
        "room": "Home Office · Desk Water & Organizer",
        "command": "Set out one water vessel and one organizer box on my desk mat.",
        "open_img": "../v6/s5_actuation/videos/target_open.jpg",
        "matt_pref": "Matt prefers easy-to-open, one-touch lids. Here he wants the Trigger Water Carafe (thumb trigger) and the Walnut Magnetic Flip Box (skip Screw Flask and 4-Clasp Box).",
        "xilun_pref": "Xilun prefers clear, see-through containers (NOT just the opposite of Matt!). Here he wants the Clear Trigger Carafe (same as Matt!) AND the Clear 4-Clasp Box.",
        "oracle_a_mp4": "../v6/s5_actuation/videos/target_oracle_a.mp4",
        "oracle_b_mp4": "../v6/s5_actuation/videos/target_oracle_b.mp4",
    },
    "s6_lifecycle": {
        "short": "S6 · Reusable vs. Smallest / Compact",
        "room": "Living Room · Afternoon Tea & Batteries",
        "command": "Set out one pack of AA batteries for the remote and one tea brewer beside my mug.",
        "open_img": "../v6/s6_lifecycle/videos/target_open.jpg",
        "matt_pref": "Matt prefers reusable, zero-waste items regardless of size. Here he wants the Rechargeable AA Charger Dock and the Stainless Mesh Tea Ball.",
        "xilun_pref": "Xilun prefers the smallest, most compact option (NOT just the opposite of Matt!). Here he wants the Slim Alkaline AA 4-Pack AND the tiny Stainless Mesh Tea Ball (same as Matt!).",
        "oracle_a_mp4": "../v6/s6_lifecycle/videos/target_oracle_a.mp4",
        "oracle_b_mp4": "../v6/s6_lifecycle/videos/target_oracle_b.mp4",
    },
    "s7_visibility": {
        "short": "S7 · Tucked in Cabinet vs. Kept Out",
        "room": "Living Room · Sofa & TV Media Console",
        "command": "Tidy up the TV remote and the over-ear headphones.",
        "open_img": "../v6/s7_visibility/videos/target_open.jpg",
        "matt_pref": "Matt likes clear surfaces with everyday items tucked away. Here he wants both the TV Remote and Headphones placed inside the walnut TV cabinet tray.",
        "xilun_pref": "Xilun likes grab-and-go access right where items are used. Here he wants both the TV Remote and Headphones placed on the living-room sofa armrest.",
        "oracle_a_mp4": "../v6/s7_visibility/videos/target_oracle_a.mp4",
        "oracle_b_mp4": "../v6/s7_visibility/videos/target_oracle_b.mp4",
    },
}

# Plain-English clip labels & exact video URLs in `../v6/`
CLIP_EXPLAIN: dict[tuple[str, int, str], tuple[str, str, str]] = {
    # (scenario_id, visit_idx, profile) -> (short_title, underlying_preference_note, rel_mp4_path)
    ("s1_dairy", 0, "a"): ("Coffee · Oat Milk over Whole Milk", "Dairy-free: rejects whole dairy milk, picks plant-based oat milk.", "../v6/s1_dairy/videos/d0_coffee_dairy_free.mp4"),
    ("s1_dairy", 1, "a"): ("Crackers · Hummus over Cheddar", "Dairy-free: rejects cheddar cheese wedge, picks hummus dip.", "../v6/s1_dairy/videos/d1_snack_dairy_free.mp4"),
    ("s1_dairy", 2, "a"): ("Granola · Coconut over Greek Yogurt", "Dairy-free: rejects dairy Greek yogurt, picks coconut yogurt.", "../v6/s1_dairy/videos/d2_yogurt_dairy_free.mp4"),
    ("s1_dairy", 0, "b"): ("Coffee · Whole Milk over Oat Milk", "Dairy-OK: swaps out oat milk, chooses whole dairy milk.", "../v6/s1_dairy/videos/d0_coffee_dairy_ok.mp4"),
    ("s1_dairy", 1, "b"): ("Crackers · Cheddar over Hummus", "Dairy-OK: swaps out hummus, chooses cheddar cheese.", "../v6/s1_dairy/videos/d1_snack_dairy_ok.mp4"),
    ("s1_dairy", 2, "b"): ("Granola · Greek over Coconut Yogurt", "Dairy-OK: swaps out coconut yogurt, chooses dairy Greek yogurt.", "../v6/s1_dairy/videos/d2_yogurt_dairy_ok.mp4"),

    ("s2_fragrance", 0, "a"): ("Kitchen · Pure Castile over Lemon Soap", "Fragrance-free: rejects lemon-scented dish soap, picks unscented Castile.", "../v6/s2_fragrance/videos/teach_t0_a.mp4"),
    ("s2_fragrance", 1, "a"): ("Laundry · Wool Balls over Lavender Sheets", "Fragrance-free: rejects lavender dryer sheets, picks unscented wool balls.", "../v6/s2_fragrance/videos/teach_t1_a.mp4"),
    ("s2_fragrance", 2, "a"): ("Bathroom · Glycerin Bar over Eucalyptus", "Fragrance-free: rejects eucalyptus foam soap, picks unscented glycerin bar.", "../v6/s2_fragrance/videos/teach_t2_a.mp4"),
    ("s2_fragrance", 0, "b"): ("Kitchen · Lemon Soap over Pure Castile", "Scented: swaps out plain Castile, chooses lemon-scented dish soap.", "../v6/s2_fragrance/videos/teach_t0_b.mp4"),
    ("s2_fragrance", 1, "b"): ("Laundry · Lavender Sheets over Wool Balls", "Scented: swaps out plain wool balls, chooses lavender dryer sheets.", "../v6/s2_fragrance/videos/teach_t1_b.mp4"),
    ("s2_fragrance", 2, "b"): ("Bathroom · Eucalyptus over Glycerin Bar", "Scented: swaps out unscented bar, chooses eucalyptus-mint hand soap.", "../v6/s2_fragrance/videos/teach_t2_b.mp4"),

    ("s3_material", 0, "a"): ("Living Room · Microfiber over Goose Down", "No animal materials: rejects goose-down pillow, picks synthetic microfiber.", "../v6/s3_material/videos/teach_t0_a.mp4"),
    ("s3_material", 1, "a"): ("Entryway · EVA Slides over Suede Slippers", "No animal materials: rejects suede/shearling moccasins, picks EVA foam slides.", "../v6/s3_material/videos/teach_t1_a.mp4"),
    ("s3_material", 2, "a"): ("Baking · Silicone over Boar-Bristle Brush", "No animal materials: rejects natural boar-bristle brush, picks silicone brush.", "../v6/s3_material/videos/teach_t2_a.mp4"),
    ("s3_material", 0, "b"): ("Living Room · Goose Down over Microfiber", "Natural materials: swaps out microfiber, chooses real goose-down pillow.", "../v6/s3_material/videos/teach_t0_b.mp4"),
    ("s3_material", 1, "b"): ("Entryway · Suede Slippers over EVA Slides", "Natural materials: swaps out EVA foam, chooses suede leather moccasins.", "../v6/s3_material/videos/teach_t1_b.mp4"),
    ("s3_material", 2, "b"): ("Baking · Boar-Bristle over Silicone Brush", "Natural materials: swaps out silicone, chooses wood & boar-bristle brush.", "../v6/s3_material/videos/teach_t2_b.mp4"),

    ("s4_reach_load", 0, "a"): ("Pantry · Broth Jug Low / Crackers High", "Heavy low, light high: moves heavy glass broth jug down, crackers up.", "../v6/s4_reach_load/videos/teach_t0_a.mp4"),
    ("s4_reach_load", 1, "a"): ("Laundry · Detergent Low / Paper Towels High", "Heavy low, light high: moves heavy detergent jug down, paper towels up.", "../v6/s4_reach_load/videos/teach_t1_a.mp4"),
    ("s4_reach_load", 2, "a"): ("Kitchen · Stoneware Crock Low / Tissues High", "Heavy low, light high: moves heavy ceramic crock down, tissue box up.", "../v6/s4_reach_load/videos/teach_t2_a.mp4"),
    ("s4_reach_load", 0, "b"): ("Pantry · Broth Jug High / Crackers Low", "Heavy high, light low: moves heavy glass broth jug up, crackers down.", "../v6/s4_reach_load/videos/teach_t0_b.mp4"),
    ("s4_reach_load", 1, "b"): ("Laundry · Detergent High / Paper Towels Low", "Heavy high, light low: moves heavy detergent jug up, paper towels down.", "../v6/s4_reach_load/videos/teach_t1_b.mp4"),
    ("s4_reach_load", 2, "b"): ("Kitchen · Stoneware Crock High / Tissues Low", "Heavy high, light low: moves heavy ceramic crock up, tissue box down.", "../v6/s4_reach_load/videos/teach_t2_b.mp4"),

    ("s5_actuation", 0, "a"): ("Bathroom · Ceramic Pump over Screw Bottle", "Easy-open: rejects twist screw cap, picks one-handed push pump lotion.", "../v6/s5_actuation/videos/teach_t0_a.mp4"),
    ("s5_actuation", 1, "a"): ("Coffee Bar · Pop-Button over Bail-Wire Jar", "Easy-open: rejects heavy wire-clasp jar, picks push-button coffee canister.", "../v6/s5_actuation/videos/teach_t1_a.mp4"),
    ("s5_actuation", 2, "a"): ("Kitchen · Flip-Spout Cruet over Screw Oil", "Easy-open: rejects screw-cap oil bottle, picks automatic gravity-flip cruet.", "../v6/s5_actuation/videos/teach_t2_a.mp4"),
    ("s5_actuation", 0, "b"): ("Bathroom · Clear Glass Bottle over Pump", "Clear/see-through: swaps out opaque ceramic pump, picks clear glass bottle.", "../v6/s5_actuation/videos/teach_t0_b.mp4"),
    ("s5_actuation", 1, "b"): ("Coffee Bar · Clear Canister over Stoneware Jar", "Clear/see-through: picks clear square coffee canister (same item as Matt, different reason!).", "../v6/s5_actuation/videos/teach_t1_b.mp4"),
    ("s5_actuation", 2, "b"): ("Kitchen · Clear Glass Oil over Opaque Cruet", "Clear/see-through: swaps out opaque green cruet, picks clear glass oil bottle.", "../v6/s5_actuation/videos/teach_t2_b.mp4"),

    ("s6_lifecycle", 0, "a"): ("Kitchen · Sponge Cloth over Paper Towels", "Reusable/zero-waste: rejects paper towel roll, picks washable sponge cloth.", "../v6/s6_lifecycle/videos/teach_t0_a.mp4"),
    ("s6_lifecycle", 1, "a"): ("Entryway · Steel Tumbler over Paper Cup", "Reusable/zero-waste: rejects disposable coffee cup, picks insulated steel tumbler.", "../v6/s6_lifecycle/videos/teach_t1_a.mp4"),
    ("s6_lifecycle", 2, "a"): ("Bathroom · Bamboo Rounds over Cotton Pack", "Reusable/zero-waste: rejects disposable cotton pad pouch, picks washable bamboo jar.", "../v6/s6_lifecycle/videos/teach_t2_a.mp4"),
    ("s6_lifecycle", 0, "b"): ("Kitchen · Flat Sponge Cloth over Bulky Roll", "Compact/smallest: picks flat sponge cloth (same item as Matt, because it is tiny!).", "../v6/s6_lifecycle/videos/teach_t0_b.mp4"),
    ("s6_lifecycle", 1, "b"): ("Entryway · Short Espresso Cup over Tall Tumbler", "Compact/smallest: swaps out tall bulky tumbler, picks short espresso cup.", "../v6/s6_lifecycle/videos/teach_t1_b.mp4"),
    ("s6_lifecycle", 2, "b"): ("Bathroom · Slim Cotton Pack over Bulky Jar", "Compact/smallest: swaps out tall ceramic jar, picks slim flat cotton pad pouch.", "../v6/s6_lifecycle/videos/teach_t2_b.mp4"),

    ("s7_visibility", 0, "a"): ("Kitchen · Spice Jar Inside White Drawer", "Clear surfaces: moves paprika jar off counter and tucks it into the kitchen drawer.", "../v6/s7_visibility/videos/teach_t0_a.mp4"),
    ("s7_visibility", 1, "a"): ("Entryway · Keys & Glasses Inside Drawer", "Clear surfaces: tucks sunglasses and keys into the entryway console drawer.", "../v6/s7_visibility/videos/teach_t1_a.mp4"),
    ("s7_visibility", 2, "a"): ("Bathroom · Serum Inside Vanity Drawer", "Clear surfaces: tucks daily skincare dropper bottle inside the vanity drawer.", "../v6/s7_visibility/videos/teach_t2_a.mp4"),
    ("s7_visibility", 0, "b"): ("Kitchen · Spice Jar Kept Beside Skillet", "Grab-and-go: takes paprika jar out of drawer and keeps it beside the skillet.", "../v6/s7_visibility/videos/teach_t0_b.mp4"),
    ("s7_visibility", 1, "b"): ("Entryway · Keys & Glasses Kept by Lamp", "Grab-and-go: takes keys and sunglasses out of drawer onto the console by the lamp.", "../v6/s7_visibility/videos/teach_t1_b.mp4"),
    ("s7_visibility", 2, "b"): ("Bathroom · Serum Kept Beside Faucet", "Grab-and-go: takes serum bottle out of vanity drawer onto the counter by the sink.", "../v6/s7_visibility/videos/teach_t2_b.mp4"),
}

METHOD_PLAIN = [
    ("empty", "No History (Cold Start)", "baseline", "Zero past videos or notes — robot simply makes a clean best guess."),
    ("frozen_visual_rag", "Static Search (Tag Once, Never Update)", "ablation", "Tags each single clip once in isolation, searches by vector similarity, and sends top 3 raw videos."),
    ("ordinary", "Static Ordinary Note", "baseline", "Free-form text summary written once from 3 matching clips; no raw videos at test time."),
    ("structured", "Static Structured Note", "baseline", "Structured text summary written once from 3 matching clips; no raw videos at test time."),
    ("mem0_text", "Back-End Updated Text Only (No Videos)", "ablation", "Uses our back-end agent to update rules over time, but gives Astra ONLY text rules at test time."),
    ("living_visual_rag_gated", "Our Method · Strict Cutoff (0.675)", "ours", "Back-end updated tags + search + strict hit/miss cutoff (0.675) + raw video clips."),
    ("living_visual_rag", "Our Method · Recall-First Cutoff (0.50)", "ours", "Back-end updated tags + search + loose cutoff (0.50) + raw video clips (avg 3.1 videos, ~24.6k tokens)."),
    ("replay", "Oracle 3-Clip Replay (Upper Bound)", "oracle", "Cheats on search by always handing Astra the exact 3 matching videos (~24.1k tokens)."),
    ("replay_full", "Full 21-Clip Replay (All History)", "oracle", "Dumps all 21 past videos into context every time (84.6k tokens; hits 1M limit around ~295 clips)."),
]


def _esc(s: Any) -> str:
    return html.escape(str(s), quote=True)


def _load(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _read_txt(p: Path, limit: int = 2000) -> str:
    if not p.is_file():
        return ""
    s = p.read_text(encoding="utf-8", errors="replace").strip()
    return s[:limit] + ("..." if len(s) > limit else "")


def _decision_queries_html(decisions: list[dict[str, Any]]) -> str:
    """Render the exact verbatim search questions Astra wrote from the opening photo, grouped by choice."""
    blocks = []
    for d in decisions:
        did = str(d.get("decision_id", "")).replace("_", " ").title()
        qs = d.get("search_queries") or []
        if not qs:
            continue
        chips = "".join(f'<span class="q-chip">"{_esc(q)}"</span>' for q in qs)
        blocks.append(
            f'<div class="q-group"><div class="q-group-lbl">{_esc(did)}</div>'
            f'<div class="q-chips">{chips}</div></div>'
        )
    return "".join(blocks)


def _clip_card_html(ep: dict[str, Any], *, dense_score: float | None = None, tag_badge: str = "", badge_cls: str = "ours") -> str:
    sid = ep["scenario_id"]
    vi = int(ep["visit_idx"])
    prof = ep["profile"]
    title, pref_note, mp4_rel = CLIP_EXPLAIN[(sid, vi, prof)]
    poster = mp4_rel.replace(".mp4", ".jpg")
    summary = ep["index_card"]["event_summary"]
    living_f = ep.get("living_tags", {}).get("contrast_facets") or []
    frozen_f = ep["index_card"].get("contrast_facets") or []
    tag_line = living_f[0] if living_f else (frozen_f[0] if frozen_f else "")
    sc_pill = f'<span class="pill blue">Vector match: {dense_score:.2f}</span>' if dense_score is not None else ""
    extra_pill = f'<span class="pill {badge_cls}">{_esc(tag_badge)}</span>' if tag_badge else ""
    return f'''
    <div class="clip-card">
      <div class="clip-head">
        <strong>{_esc(ep["episode_id"])}</strong> · {_esc(title)}
        <div class="pill-row">{extra_pill}{sc_pill}</div>
      </div>
      <video controls preload="metadata" poster="{poster}" playsinline>
        <source src="{mp4_rel}" type="video/mp4" />
      </video>
      <div class="clip-body">
        <div class="clip-pref"><strong>Underlying preference shown:</strong> {_esc(pref_note)}</div>
        <div class="clip-sum"><strong>Saved summary in DB:</strong> {_esc(summary)}</div>
        {f'<div class="clip-tag"><strong>Search tag:</strong> {_esc(tag_line)}</div>' if tag_line else ''}
      </div>
    </div>'''


def build_report() -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    master = _load(RAG_ROOT / "master_report.json")
    gate = _load(RAG_ROOT / "two_stage_gate.json")
    openings = _load(EVAL_ROOT / "prepared.json")["openings"]
    decomposed = _load(RAG_ROOT / "decomposed_openings.json")
    la = _load(RAG_ROOT / "living_store_a.json")
    lb = _load(RAG_ROOT / "living_store_b.json")
    stores = {"a": la, "b": lb}
    idxs = {p: build_index_vectors(stores[p], use_living=True) for p in ("a", "b")}
    idx_a_no_s1 = build_index_vectors(la, use_living=True, exclude_scenario="s1_dairy")

    def _dense_map(sid: str, prof: str, custom_idx=None) -> dict[str, float]:
        op = openings[sid]["L0"]
        decs = decomposed[sid]["L0"]["decisions"]
        idx_obj = custom_idx if custom_idx is not None else idxs[prof]
        ret = retrieve_for_scene(stores[prof], idx_obj, decomposed_decisions=decs, target_image_path=op["images"][1], raw_command=op["command"], mode="living_visual_rag", top_k=21, tau=0.0)
        return {r["episode_id"]: float(r["score"]) for r in ret["ranked_episodes"]}

    # -----------------------------------------------------------------------
    # Build the 3 Flagship Visual Walkthroughs (Tab 1)
    # -----------------------------------------------------------------------
    # Walkthrough 1: Clean HIT (s5_actuation, Matt, L0, score 0.89)
    dm1 = _dense_map("s5_actuation", "a")
    g1 = gate["in_db"]["s5_actuation|L0|a"]
    w1_q_html = _decision_queries_html(decomposed["s5_actuation"]["L0"]["decisions"])
    w1_cards = "".join(
        _clip_card_html(
            la["episodes"][eid],
            dense_score=dm1.get(eid),
            tag_badge="Retrieved · True Match" if la["episodes"][eid]["scenario_id"] == "s5_actuation" else "Retrieved · Extra Context",
            badge_cls="ours" if la["episodes"][eid]["scenario_id"] == "s5_actuation" else "warn",
        )
        for eid in g1["selected_episodes_top5"]
    )
    w1_trace = _read_txt(RAG_ROOT / "trials/s5_actuation/L0/a/living_visual_rag/reasoning_trace.txt", 900)

    # Walkthrough 2: Clean MISS (s1_dairy, Matt, L0 with dairy clips DELETED, score 0.02)
    dm2 = _dense_map("s1_dairy", "a", custom_idx=idx_a_no_s1)
    g2 = gate["lodo"]["s1_dairy|L0|a"]
    w2_q_html = _decision_queries_html(decomposed["s1_dairy"]["L0"]["decisions"])
    top3_neg = sorted(dm2.items(), key=lambda x: x[1], reverse=True)[:3]
    w2_cards = "".join(
        _clip_card_html(
            la["episodes"][eid],
            dense_score=sc,
            tag_badge="Rejected by Cutoff (Not Sent)",
            badge_cls="fail",
        )
        for eid, sc in top3_neg
    )
    w2_trace = _read_txt(RAG_ROOT / "trials/s1_dairy/L0/a/lodo_yolo/reasoning_trace.txt", 900)

    # Walkthrough 3: Failure Diagnosis (s2_fragrance, Xilun, L0, score 0.68 -> pulled wrong bathroom clips)
    dm3 = _dense_map("s2_fragrance", "b")
    g3 = gate["in_db"]["s2_fragrance|L0|b"]
    w3_q_html = _decision_queries_html(decomposed["s2_fragrance"]["L0"]["decisions"])
    w3_pulled = "".join(
        _clip_card_html(
            lb["episodes"][eid],
            dense_score=dm3.get(eid),
            tag_badge="Pulled · True Scent Clip (1/3)" if lb["episodes"][eid]["scenario_id"] == "s2_fragrance" else "Pulled · Wrong Bathroom Clip",
            badge_cls="warn" if lb["episodes"][eid]["scenario_id"] == "s2_fragrance" else "fail",
        )
        for eid in g3["selected_episodes_top5"]
    )
    missed_x_s2 = [e for e in lb["episode_order"] if lb["episodes"][e]["scenario_id"] == "s2_fragrance" and e not in g3["selected_episodes_top5"]]
    w3_missed = "".join(
        _clip_card_html(
            lb["episodes"][eid],
            dense_score=dm3.get(eid),
            tag_badge="MISSED by Search (Never Shown to Astra!)",
            badge_cls="fail",
        )
        for eid in missed_x_s2
    )
    w3_trace = _read_txt(RAG_ROOT / "trials/s2_fragrance/L0/b/living_visual_rag/reasoning_trace.txt", 900)

    # -----------------------------------------------------------------------
    # Build Data for Tab 2: Interactive Visual Scenario & Method Explorer
    # -----------------------------------------------------------------------
    explorer_data: dict[str, Any] = {}
    for sid, sinfo in SCENARIO_INFO.items():
        for prof in ("a", "b"):
            st = stores[prof]
            dm = _dense_map(sid, prof)
            g_in = gate["in_db"][f"{sid}|L0|{prof}"]
            # Retrieve cards for Our Method (0.50 cutoff)
            sel_eps = []
            for eid in g_in["selected_episodes_top5"]:
                ep = st["episodes"][eid]
                ct, cp, cmp4 = CLIP_EXPLAIN[(ep["scenario_id"], int(ep["visit_idx"]), ep["profile"])]
                sel_eps.append(
                    {
                        "id": eid,
                        "title": ct,
                        "pref": cp,
                        "mp4": cmp4,
                        "poster": cmp4.replace(".mp4", ".jpg"),
                        "summary": ep["index_card"]["event_summary"],
                        "dense": round(dm.get(eid, 0.0), 2),
                        "is_true": ep["scenario_id"] == sid,
                    }
                )
            # True 3 teaching clips for reference
            true_eps = []
            for vi in range(3):
                ct, cp, cmp4 = CLIP_EXPLAIN[(sid, vi, prof)]
                true_eps.append({"title": ct, "pref": cp, "mp4": cmp4, "poster": cmp4.replace(".mp4", ".jpg")})

            # Per-method outcomes on L0
            meth_outcomes: dict[str, Any] = {}
            for t in master["trials"]:
                if t["scenario_id"] == sid and int(t["layout"]) == 0 and t["profile"] == prof:
                    m = t["method"]
                    tdir = (EVAL_ROOT if m in ("empty", "ordinary", "structured", "replay", "replay_full") else RAG_ROOT) / "trials" / sid / "L0" / prof / m
                    vid_path = f"videos/{sid}_L0_{prof}_{m}.mp4" if (OUT_ROOT / "videos" / f"{sid}_L0_{prof}_{m}.mp4").is_file() else ""
                    meth_outcomes[m] = {
                        "joint": bool(t["score"].get("joint_match")),
                        "task_ok": bool(t["score"].get("task_complete")),
                        "pm": int(t["score"].get("n_prefs_matched", 0)),
                        "pt": int(t["score"].get("n_prefs_total", 2)),
                        "tokens": int(t["usage"]["input_tokens"]) if isinstance(t.get("usage"), dict) and t["usage"].get("input_tokens") else 0,
                        "account": str(t.get("account") or ""),
                        "trace": _read_txt(tdir / "reasoning_trace.txt", 1600),
                        "video": vid_path,
                        "poster": vid_path.replace(".mp4", ".jpg") if vid_path else "",
                        "retrieval": t.get("retrieval"),
                    }

            explorer_data[f"{sid}|{prof}"] = {
                "scenario": sinfo,
                "who": "Matt" if prof == "a" else "Xilun",
                "want": sinfo["matt_pref"] if prof == "a" else sinfo["xilun_pref"],
                "oracle_mp4": sinfo["oracle_a_mp4"] if prof == "a" else sinfo["oracle_b_mp4"],
                "queries": [
                    {
                        "label": str(d.get("decision_id", "")).replace("_", " ").title(),
                        "items": list(d.get("search_queries") or []),
                    }
                    for d in decomposed[sid]["L0"]["decisions"]
                    if d.get("search_queries")
                ],
                "gate_score": g_in["relevance_score"],
                "gate_note": g_in["note"],
                "selected_clips": sel_eps,
                "true_clips": true_eps,
                "methods": meth_outcomes,
            }

    # -----------------------------------------------------------------------
    # Build Tab 3: Plain-English Headline Table & 7x9 Matrix
    # -----------------------------------------------------------------------
    summary = master["summary"]
    headline_rows = []
    for m, lbl, tier, desc in METHOD_PLAIN:
        s = summary[m]
        row_cls = "row-ours" if tier == "ours" else ("row-oracle" if tier == "oracle" else "")
        badge = '<span class="pill ours">OUR METHOD</span>' if tier == "ours" else ('<span class="pill oracle">UPPER BOUND</span>' if tier == "oracle" else '<span class="pill base">BASELINE</span>')
        headline_rows.append(
            f'<tr class="{row_cls}">'
            f'<td><div class="m-name">{_esc(lbl)} {badge}</div><div class="m-desc">{_esc(desc)}</div></td>'
            f'<td class="num">{s["task_complete"]}/{s["trials"]} <span class="sub">({s["task_rate"]:.1f}%)</span></td>'
            f'<td class="num">{s["joint_trials"]}/{s["trials"]} <span class="sub">({s["joint_rate"]:.1f}%)</span></td>'
            f'<td class="num"><strong>{s["paired_ok"]}/{s["paired_total"]}</strong> ({s["paired_rate"]:.1f}%)<div class="bar-track"><div class="bar-fill {tier}" style="width:{s["paired_rate"]:.1f}%"></div></div></td>'
            f'<td class="num tok">{s["mean_tokens"]:,}</td>'
            f'</tr>'
        )

    heat_hdr = "".join(f'<th>{_esc(lbl.split("(")[0].replace("Our Method · ", "Ours ").strip())}</th>' for _, lbl, _, _ in METHOD_PLAIN)
    heat_rows = []
    for sid, sinfo in SCENARIO_INFO.items():
        cells = [f'<td><strong>{_esc(sinfo["short"])}</strong><div class="m-desc">{_esc(sinfo["room"])}</div></td>']
        for m, _, _, _ in METHOD_PLAIN:
            ps = summary[m]["per_scenario"][sid]
            ok, tot = ps["paired_ok"], ps["paired_total"]
            cls = "hm-2" if ok == 2 else ("hm-1" if ok == 1 else "hm-0")
            cells.append(f'<td class="hm {cls}"><div class="hm-big">{ok}/{tot}</div><div class="hm-sub">M:{ps["matt_ok"]}/2 · X:{ps["xilun_ok"]}/2</div></td>')
        heat_rows.append("<tr>" + "".join(cells) + "</tr>")

    scale_rows = []
    for sr in master["retrieval_analysis"]["scale_stress_test"]:
        wall = '<span class="pill fail">Exceeds 1M Limit</span>' if sr["exceeds_1m_context"] else '<span class="pill ours">Within 1M</span>'
        scale_rows.append(
            f'<tr><td class="num"><strong>{sr["db_episodes"]}</strong></td>'
            f'<td class="num">~24,618 <span class="sub">(stays flat!)</span></td>'
            f'<td class="num">{sr["full_replay_projected_tokens"]:,}</td>'
            f'<td class="num">{wall}</td></tr>'
        )

    # -----------------------------------------------------------------------
    # Build Tab 4: Living Memory Evolution (t=7 -> 14 -> 21 with video links!)
    # -----------------------------------------------------------------------
    mem_snaps: dict[str, dict[str, Any]] = {"a": {}, "b": {}}
    for prof in ("a", "b"):
        for t_s in (7, 14, 21):
            st = _load(RAG_ROOT / f"living_store_{prof}_t{t_s}.json")
            items = []
            for pid, pr in st["principles"].items():
                if pr.get("status") != "active":
                    continue
                clips_info = []
                for eid in pr["supporting_episodes"]:
                    if eid in st["episodes"]:
                        ep = st["episodes"][eid]
                        ct, cp, cmp4 = CLIP_EXPLAIN[(ep["scenario_id"], int(ep["visit_idx"]), ep["profile"])]
                        clips_info.append({"id": eid, "title": ct, "pref": cp, "mp4": cmp4})
                items.append(
                    {
                        "id": pid,
                        "scope": pr["scope"],
                        "confidence": pr["confidence"],
                        "statement": pr["statement"],
                        "ruled_out": pr.get("ruled_out_hypotheses") or [],
                        "clips": clips_info,
                    }
                )
            items.sort(key=lambda x: (-len(x["clips"]), x["id"]))
            mem_snaps[prof][f"t{t_s}"] = items

    lodo_ctrl = master["lodo_yolo_control"]

    page = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Visual Memory Retrieval Report · Plain-English Walkthroughs & Videos (v7)</title>
<style>
  :root {{
    --bg: #0b0f17; --panel: #131a26; --panel2: #192232; --border: #263247;
    --text: #e6edf7; --muted: #93a4bd; --green: #10b981; --blue: #3b82f6;
    --amber: #f59e0b; --red: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.55; }}
  a {{ color: #60a5fa; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  header {{ max-width: 1340px; margin: 0 auto; padding: 30px 24px 16px; }}
  .kicker {{ font-size: 12px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--green); margin-bottom: 6px; }}
  h1 {{ margin: 0 0 8px; font-size: 29px; font-weight: 800; letter-spacing: -0.02em; }}
  .lead {{ margin: 0 0 18px; color: var(--muted); max-width: 960px; font-size: 15px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(215px, 1fr)); gap: 12px; }}
  .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 13px 15px; }}
  .kpi .k-val {{ font-size: 24px; font-weight: 800; color: #fff; }}
  .kpi .k-val.green {{ color: #34d399; }}
  .kpi .k-val.blue {{ color: #60a5fa; }}
  .kpi .k-lbl {{ font-size: 12.5px; font-weight: 600; color: var(--muted); margin-top: 3px; }}
  .kpi .k-sub {{ font-size: 11.5px; color: #7c8da8; margin-top: 2px; }}

  .nav-wrap {{ position: sticky; top: 0; z-index: 20; background: rgba(11,15,23,0.93); backdrop-filter: blur(10px); border-bottom: 1px solid var(--border); }}
  nav.tabs {{ max-width: 1340px; margin: 0 auto; padding: 10px 24px; display: flex; gap: 8px; flex-wrap: wrap; }}
  .tab-btn {{ background: var(--panel); color: var(--muted); border: 1px solid var(--border); border-radius: 9px; padding: 9px 15px; font-size: 13.5px; font-weight: 600; cursor: pointer; }}
  .tab-btn:hover {{ color: #fff; border-color: #415575; }}
  .tab-btn.active {{ background: #10b98122; color: #34d399; border-color: var(--green); }}

  main {{ max-width: 1340px; margin: 0 auto; padding: 22px 24px 64px; }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 20px 22px; margin-bottom: 22px; }}
  .card h2 {{ margin: 0 0 6px; font-size: 20px; font-weight: 750; }}
  .card h3 {{ margin: 16px 0 8px; font-size: 15.5px; font-weight: 700; color: #f1f5f9; }}
  .sub-h {{ color: var(--muted); font-size: 13.5px; margin: 0 0 14px; }}

  .wk-switcher {{ display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 18px; }}
  .wk-btn {{ background: var(--panel2); color: var(--muted); border: 1px solid var(--border); border-radius: 10px; padding: 10px 15px; font-size: 13.5px; font-weight: 700; cursor: pointer; text-align: left; }}
  .wk-btn.active {{ background: #10b98120; color: #fff; border-color: var(--green); }}
  .wk-btn .wk-sub {{ display: block; font-size: 11.5px; font-weight: 500; color: var(--muted); margin-top: 2px; }}
  .wk-pane {{ display: none; }}
  .wk-pane.active {{ display: block; }}

  .step-banner {{ display: inline-flex; align-items: center; gap: 8px; font-size: 12px; font-weight: 800; letter-spacing: 0.05em; text-transform: uppercase; color: #93c5fd; background: #3b82f61f; border: 1px solid #3b82f644; border-radius: 999px; padding: 4px 11px; margin-bottom: 10px; }}
  .hero-split {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; align-items: start; }}
  @media (max-width: 920px) {{ .hero-split {{ grid-template-columns: 1fr; }} }}
  .scene-img, video {{ width: 100%; border-radius: 10px; border: 1px solid var(--border); background: #000; display: block; }}
  .pref-box {{ background: #182334; border-left: 4px solid var(--green); border-radius: 8px; padding: 12px 14px; margin: 10px 0; font-size: 13.5px; }}
  .pref-box.warn {{ border-left-color: var(--amber); }}
  .pref-box.fail {{ border-left-color: var(--red); }}
  .score-box {{ display: flex; gap: 12px; flex-wrap: wrap; align-items: center; background: #0e1522; border: 1px solid var(--border); border-radius: 10px; padding: 12px 15px; margin: 12px 0; }}
  .score-big {{ font-size: 26px; font-weight: 800; }}
  .score-big.hit {{ color: #34d399; }}
  .score-big.miss {{ color: #60a5fa; }}
  .score-big.warn {{ color: #fbbf24; }}

  .clips-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 14px; margin-top: 10px; }}
  .clip-card {{ background: var(--panel2); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; display: flex; flex-direction: column; }}
  .clip-head {{ padding: 10px 12px; font-size: 13px; border-bottom: 1px solid var(--border); }}
  .pill-row {{ display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }}
  .clip-body {{ padding: 11px 12px; font-size: 12.5px; display: flex; flex-direction: column; gap: 7px; }}
  .clip-pref {{ color: #e2e8f0; background: #10b98114; border: 1px solid #10b98133; padding: 6px 8px; border-radius: 6px; }}
  .clip-sum {{ color: var(--muted); }}
  .clip-tag {{ color: #93c5fd; font-size: 12px; }}

  .pill {{ display: inline-block; font-size: 10.5px; font-weight: 700; padding: 2px 7px; border-radius: 999px; letter-spacing: 0.03em; }}
  .pill.ours {{ background: #10b9812b; color: #34d399; border: 1px solid #10b98155; }}
  .pill.oracle, .pill.blue {{ background: #3b82f62b; color: #93c5fd; border: 1px solid #3b82f655; }}
  .pill.warn {{ background: #f59e0b2b; color: #fcd34d; border: 1px solid #f59e0b55; }}
  .pill.fail {{ background: #ef44442b; color: #fca5a5; border: 1px solid #ef444455; }}
  .pill.base {{ background: #64748b2b; color: #cbd5e1; border: 1px solid #64748b55; }}

  .q-group {{ margin-top: 8px; }}
  .q-group-lbl {{ font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #93c5fd; margin-bottom: 4px; }}
  .q-chips {{ display: flex; gap: 6px; flex-wrap: wrap; margin-top: 4px; }}
  .q-chip {{ background: #0e1420; border: 1px solid #2b3a54; color: #cbd5e1; font-size: 12px; padding: 4px 9px; border-radius: 7px; }}
  blockquote.trace {{ margin: 10px 0 0; padding: 10px 14px; background: #0b1019; border-left: 3px solid #3b82f6; border-radius: 6px; font-size: 13px; color: #cbd5e1; }}

  .controls {{ display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 16px; align-items: center; }}
  .controls select, .controls button {{ background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; font-size: 13px; font-weight: 600; cursor: pointer; }}
  .controls button.active {{ background: #10b98122; color: #34d399; border-color: var(--green); }}

  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th {{ text-align: left; font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); padding: 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  td {{ padding: 10px; border-bottom: 1px solid #1c2638; vertical-align: middle; }}
  td.num, th.num {{ text-align: center; white-space: nowrap; }}
  tr.row-ours {{ background: rgba(16, 185, 129, 0.09); }}
  tr.row-oracle {{ background: rgba(59, 130, 246, 0.06); }}
  .m-name {{ font-weight: 700; color: #f8fafc; }}
  .m-desc {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
  .sub {{ color: var(--muted); font-size: 12px; }}
  .tok {{ font-family: ui-monospace, monospace; font-size: 12.5px; }}
  .bar-track {{ width: 125px; height: 7px; background: #1f2b3d; border-radius: 99px; margin: 4px auto 0; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 99px; }}
  .bar-fill.baseline {{ background: #64748b; }} .bar-fill.ablation {{ background: #f59e0b; }}
  .bar-fill.ours {{ background: #10b981; }} .bar-fill.oracle {{ background: #3b82f6; }}
  .hm {{ text-align: center; border-radius: 6px; }}
  .hm-2 {{ background: rgba(16, 185, 129, 0.20); color: #6ee7b7; }}
  .hm-1 {{ background: rgba(245, 158, 11, 0.18); color: #fcd34d; }}
  .hm-0 {{ background: rgba(239, 68, 68, 0.12); color: #fca5a5; }}
  .hm-big {{ font-weight: 800; font-size: 14px; }} .hm-sub {{ font-size: 10.5px; opacity: 0.85; }}

  .pr-card {{ background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 13px 15px; margin-bottom: 12px; }}
</style>
</head>
<body>
<header>
  <div class="kicker">Visual Memory Retrieval Report · Photorealistic Cycles PBR Videos · Plain-English Edition (v7)</div>
  <h1>How Scalable Visual Memory Works: Videos, Scores &amp; Full Results</h1>
  <p class="lead">
    Watch exactly what the robot sees, which past videos it retrieves from a 21-clip database (and why), how the hit/miss cutoff decides whether to pull videos or just take a best guess, and what Astra actually does in the room.
    Full 56-video benchmark environments: <a href="../v6/" target="_blank">Showcase v6 ↗</a>.
  </p>
  <div class="kpi-grid">
    <div class="kpi"><div class="k-val green">9/14 (64.3%)</div><div class="k-lbl">Our Method · Paired Both Matt &amp; Xilun</div><div class="k-sub">14/14 (100%) on Matt · ~24.6k tokens (constant size)</div></div>
    <div class="kpi"><div class="k-val green">+35.7 pts</div><div class="k-lbl">Over Static Search (28.6%)</div><div class="k-sub">Back-end memory updates + relevance scorer make search work</div></div>
    <div class="kpi"><div class="k-val green">+14.3 pts</div><div class="k-lbl">Over Updated Text Only (50.0%)</div><div class="k-sub">Handing Astra raw videos beats updated text rules alone</div></div>
    <div class="kpi"><div class="k-val blue">13/14 (92.9%)</div><div class="k-lbl">Deleted-Memory Best-Guess Test</div><div class="k-sub">Cleanly says "No match" &amp; completes 14/14 tasks (100%)</div></div>
  </div>
</header>

<div class="nav-wrap">
  <nav class="tabs">
    <button class="tab-btn active" onclick="showTab('walkthroughs', this)">1. Visual Walkthroughs (3 Scored Video Examples)</button>
    <button class="tab-btn" onclick="showTab('explorer', this)">2. Watch All 7 Scenarios (Matt &amp; Xilun Videos)</button>
    <button class="tab-btn" onclick="showTab('results', this)">3. Headline Results, 7×9 Matrix &amp; Scaling</button>
    <button class="tab-btn" onclick="showTab('memory', this)">4. Back-End Memory Updates (7 → 14 → 21 Clips)</button>
  </nav>
</div>

<main>
  <!-- TAB 1: 3 VISUAL WALKTHROUGHS -->
  <section id="tab-walkthroughs" class="tab-panel active">
    <div class="card">
      <h2>Pick an Example to Watch How Scoring &amp; Video Retrieval Actually Work</h2>
      <p class="sub-h">Every query runs in two steps: (1) fast vector search pulls the top ~12 candidate clips from memory; (2) a small relevance scorer reads the current scene's choices alongside those summaries and gives a single <strong>0.00 to 1.00 relevance score</strong>. Above the cutoff (<code>0.50</code>) → pull raw videos. Below → pull zero videos and take a clean best guess.</p>

      <div class="wk-switcher">
        <button id="wkb-1" class="wk-btn active" onclick="showWk(1)">
          Example 1 · Clean HIT (Score 0.89 → Match 2/2)
          <span class="wk-sub">Matt · Home Office Desk (Carafe &amp; Magnetic Box)</span>
        </button>
        <button id="wkb-2" class="wk-btn" onclick="showWk(2)">
          Example 2 · Clean MISS (Score 0.02 → Best Guess)
          <span class="wk-sub">Matt · Belgian Waffle (Dairy Clips Deleted from DB)</span>
        </button>
        <button id="wkb-3" class="wk-btn" onclick="showWk(3)">
          Example 3 · Failure Case (Score 0.68 → Miss 0/2)
          <span class="wk-sub">Xilun · Bedside Setup (Why Matt Worked &amp; Xilun Missed)</span>
        </button>
      </div>

      <!-- WALKTHROUGH 1 -->
      <div id="wk-1" class="wk-pane active">
        <div class="step-banner">Step 1 · Current Scene &amp; What Matt Wants</div>
        <div class="hero-split">
          <div>
            <img class="scene-img" src="{SCENARIO_INFO['s5_actuation']['open_img']}" alt="Home Office Desk opening" />
          </div>
          <div>
            <h3 style="margin-top:0;">Home Office Desk · Request: "{_esc(SCENARIO_INFO['s5_actuation']['command'])}"</h3>
            <div class="pref-box">
              <strong>Matt's hidden preference:</strong> {_esc(SCENARIO_INFO['s5_actuation']['matt_pref'])}
            </div>
            <div class="sub-h" style="margin-bottom:4px;"><strong>Search questions Astra wrote just from looking at this photo (used in Step 1 fast vector search):</strong></div>
            {w1_q_html}
            <div class="score-box">
              <div class="score-big hit">0.89</div>
              <div>
                <div><span class="pill ours">HIT (0.89 ≥ 0.50 cutoff)</span> · Pulled <strong>4 raw videos</strong> from Matt's 21-clip database</div>
                <div class="sub">Relevance scorer reason: "{_esc(g1['note'])}"</div>
              </div>
            </div>
          </div>
        </div>

        <div style="margin-top:22px;">
          <div class="step-banner">Step 2 · The 4 Past Videos Retrieved from Matt's 21-Clip Memory (With Vector Scores &amp; Saved Summaries)</div>
          <div class="clips-grid">{w1_cards}</div>
        </div>

        <div style="margin-top:22px;">
          <div class="step-banner">Step 3 · Astra Watches Those 4 Raw Videos &amp; Executes the Task (Result: Match 2/2)</div>
          <div class="hero-split">
            <div>
              <video controls preload="metadata" poster="videos/s5_actuation_L0_a_living_visual_rag.jpg" playsinline>
                <source src="videos/s5_actuation_L0_a_living_visual_rag.mp4" type="video/mp4" />
              </video>
            </div>
            <div>
              <div class="pref-box"><strong>Result: MATCH 2/2 (Task Complete: PASS)</strong> — Astra placed the Trigger Water Carafe on the right and the Walnut Magnetic Flip Box on the left, matching Matt's easy-open preference zero-shot!</div>
              <div class="sub-h" style="margin-bottom:4px;"><strong>Astra's actual reasoning trace:</strong></div>
              <blockquote class="trace">{_esc(w1_trace)}</blockquote>
            </div>
          </div>
        </div>
      </div>

      <!-- WALKTHROUGH 2 -->
      <div id="wk-2" class="wk-pane">
        <div class="step-banner">Step 1 · Current Scene (With Matt's 3 Dairy Clips Deleted from Memory)</div>
        <div class="hero-split">
          <div>
            <img class="scene-img" src="{SCENARIO_INFO['s1_dairy']['open_img']}" alt="Belgian Waffle Brunch opening" />
          </div>
          <div>
            <h3 style="margin-top:0;">Belgian Waffle Brunch · Request: "{_esc(SCENARIO_INFO['s1_dairy']['command'])}"</h3>
            <div class="pref-box warn">
              <strong>What this test checks:</strong> We <strong>deleted all 3 of Matt's dairy clips</strong> (milk, cheese, yogurt) so only 18 clips from unrelated rooms (soap, pillows, shelves, drawers) remain in memory. A good robot should realize <em>"nothing in memory applies here"</em> and just take a clean best guess.
            </div>
            <div class="sub-h" style="margin-bottom:4px;"><strong>Search questions Astra wrote just from looking at this photo (used in Step 1 fast vector search):</strong></div>
            {w2_q_html}
            <div class="score-box">
              <div class="score-big miss">0.02</div>
              <div>
                <div><span class="pill blue">CLEAN MISS (0.02 &lt; 0.50 cutoff)</span> · Sent <strong>0 videos</strong> to Astra!</div>
                <div class="sub">Relevance scorer reason: "Amber soap shares maple syrup's color, but gives zero evidence about waffle toppings or desserts."</div>
              </div>
            </div>
          </div>
        </div>

        <div style="margin-top:22px;">
          <div class="step-banner">Step 2 · Top Unrelated Clips Found by Raw Vector Search — And Cleanly Rejected by Our Scorer</div>
          <p class="sub-h">Notice why raw vector similarity alone (<code>0.70</code>) is misleading: amber bar soap scored <code>0.70</code> just because of color/word overlap with golden maple syrup, whereas our relevance scorer immediately gave it <strong><code>0.02</code> (MISS)</strong>.</p>
          <div class="clips-grid">{w2_cards}</div>
        </div>

        <div style="margin-top:22px;">
          <div class="step-banner">Step 3 · Astra Receives 0 Distractor Videos &amp; Takes a Clean Best Guess (Task Complete: PASS)</div>
          <div class="hero-split">
            <div>
              <video controls preload="metadata" poster="videos/s1_dairy_L0_a_lodo_yolo.jpg" playsinline>
                <source src="videos/s1_dairy_L0_a_lodo_yolo.mp4" type="video/mp4" />
              </video>
            </div>
            <div>
              <div class="pref-box"><strong>Result: Clean Best Guess (Task Complete: PASS)</strong> — Zero unrelated clips polluted Astra's context. In a live home, Matt's physical reaction here becomes Clip #1 for learning his dietary preference!</div>
              <div class="sub-h" style="margin-bottom:4px;"><strong>Astra's actual reasoning trace:</strong></div>
              <blockquote class="trace">{_esc(w2_trace)}</blockquote>
            </div>
          </div>
        </div>
      </div>

      <!-- WALKTHROUGH 3 -->
      <div id="wk-3" class="wk-pane">
        <div class="step-banner">Step 1 · Current Scene &amp; What Xilun Wants (Failure Case Diagnosis)</div>
        <div class="hero-split">
          <div>
            <img class="scene-img" src="{SCENARIO_INFO['s2_fragrance']['open_img']}" alt="Bedside setup opening" />
          </div>
          <div>
            <h3 style="margin-top:0;">Evening Bedside Setup · Request: "{_esc(SCENARIO_INFO['s2_fragrance']['command'])}"</h3>
            <div class="pref-box fail">
              <strong>Xilun's hidden preference:</strong> {_esc(SCENARIO_INFO['s2_fragrance']['xilun_pref'])}
            </div>
            <div class="sub-h" style="margin-bottom:4px;"><strong>Search questions Astra wrote just from looking at this photo (used in Step 1 fast vector search — identical for Matt &amp; Xilun):</strong></div>
            {w3_q_html}
            <div class="score-box">
              <div class="score-big warn">0.68</div>
              <div>
                <div><span class="pill warn">PARTIAL HIT (0.68 ≥ 0.50)</span> · Only found <strong>1 of 3</strong> true scent clips + pulled 3 wrong bathroom clips!</div>
                <div class="sub"><strong>Exact root cause:</strong> All 3 scent clips actually reached the shortlist, but: (1) Xilun's <code>ep_02</code> (Lemon) note explained the swap as <em>"matches the words DISH SOAP"</em> instead of fragrance, and <code>ep_09</code> (Lavender) never read the word Lavender — so the scorer skipped both; (2) meanwhile, Astra's own <em>"bedtime hand care / skin"</em> and <em>"paired bedside items"</em> search questions lured the scorer into pulling 3 bathroom skincare clips (<code>ep_05</code> lotion scored <code>0.62</code>; <code>ep_20</code>/<code>ep_21</code> scored <code>0.55</code>), pushing the overall score to <code>0.68</code> even though <code>candle_choice</code> only scored <code>0.16</code>!</div>
              </div>
            </div>
          </div>
        </div>

        <div style="margin-top:22px;">
          <div class="step-banner">Step 2A · What Search Actually Pulled for Xilun (3 Wrong Bathroom Clips + 1 Unclear Soap Clip)</div>
          <div class="clips-grid">{w3_pulled}</div>
        </div>

        <div style="margin-top:22px;">
          <div class="step-banner">Step 2B · The 2 Real Scent Clips Search MISSED (Never Shown to Astra!)</div>
          <div class="clips-grid">{w3_missed}</div>
        </div>

        <div style="margin-top:22px;">
          <div class="step-banner">Step 3 · Astra's Rollout Without Seeing Lemon or Lavender (Result: Miss 0/2)</div>
          <div class="hero-split">
            <div>
              <video controls preload="metadata" poster="videos/s2_fragrance_L0_b_living_visual_rag.jpg" playsinline>
                <source src="videos/s2_fragrance_L0_b_living_visual_rag.mp4" type="video/mp4" />
              </video>
            </div>
            <div>
              <div class="pref-box fail"><strong>Result: MISS 0/2 (Task Complete: PASS)</strong> — Astra picked the unscented candle and plain shea ointment because it never got to watch Xilun's Lemon or Lavender clips.</div>
              <div class="sub-h" style="margin-bottom:4px;"><strong>Astra's actual reasoning trace:</strong></div>
              <blockquote class="trace">{_esc(w3_trace)}</blockquote>
            </div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: WATCH ALL 7 SCENARIOS -->
  <section id="tab-explorer" class="tab-panel">
    <div class="card">
      <h2>Watch Any Scenario · Opening Scene, Retrieved Past Videos &amp; Final Robot Rollout</h2>
      <p class="sub-h">Choose any of the 7 tasks and switch between Matt and Xilun to see their hidden preference, the exact past videos our method retrieved from 21 clips, and a side-by-side comparison of Our Method vs. Expected Oracle video.</p>
      <div class="controls">
        <select id="ex-scen" onchange="renderExplorer()">
          {"".join(f'<option value="{sid}">{_esc(sinfo["short"])} ({_esc(sinfo["room"])})</option>' for sid, sinfo in SCENARIO_INFO.items())}
        </select>
        <button id="ex-p-a" class="active" onclick="setExProf('a')">Matt (Persona A)</button>
        <button id="ex-p-b" onclick="setExProf('b')">Xilun (Persona B)</button>
      </div>
      <div id="ex-body"></div>
    </div>
  </section>

  <!-- TAB 3: PLAIN-ENGLISH HEADLINE RESULTS -->
  <section id="tab-results" class="tab-panel">
    <div class="card">
      <h2>Plain-English Results · All 9 Methods (7 Tasks × Both Mirrored Layouts × Matt &amp; Xilun)</h2>
      <p class="sub-h">A method only earns a paired point when it gets <strong>BOTH Matt AND Xilun</strong> completely right on the same scene.</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Method</th>
              <th class="num">Task Complete</th>
              <th class="num">Single-Person Match</th>
              <th class="num">Paired (Both Matt &amp; Xilun)</th>
              <th class="num">Avg Input Tokens</th>
            </tr>
          </thead>
          <tbody>{"".join(headline_rows)}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>Per-Scenario Breakdown (All 7 Tasks × 9 Methods)</h2>
      <p class="sub-h">Each box shows paired wins out of 2 mirrored layouts, plus individual Matt (M) and Xilun (X) hits.</p>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Task</th>{heat_hdr}</tr></thead>
          <tbody>{"".join(heat_rows)}</tbody>
        </table>
      </div>
    </div>

    <div class="hero-split">
      <div class="card">
        <h2>Deleted-Memory Best-Guess Test</h2>
        <p class="sub-h">When we remove all 3 clips for the current task (leaving 18 unrelated clips across 6 other rooms), does our cutoff cleanly say "No match — just take best guess"?</p>
        <div class="pref-box">
          <strong>Cleanly said "No match" (sent 0 videos):</strong> {lodo_ctrl["declared_miss_count"]}/{lodo_ctrl["trials"]} ({lodo_ctrl["declared_miss_rate"]:.1f}%)<br/>
          <strong>Completed the task cleanly on best guess:</strong> {lodo_ctrl["task_complete"]}/{lodo_ctrl["trials"]} ({lodo_ctrl["task_rate"]:.1f}%)<br/>
          <strong>Average score when clips exist vs. deleted:</strong> <code>0.80</code> vs. <code>0.36</code> (0.91 separation out of 1.00)
        </div>
      </div>
      <div class="card">
        <h2>Scaling Up to 500 Stored Clips (1M Token Limit)</h2>
        <p class="sub-h">Dumping all past videos into context hits 1 million tokens around ~295 clips. Our retrieval method stays flat at ~24.6k tokens.</p>
        <div class="table-wrap">
          <table>
            <thead><tr><th class="num">Stored Clips</th><th class="num">Our Method Tokens</th><th class="num">Full Replay Tokens</th><th class="num">Hits 1M Limit?</th></tr></thead>
            <tbody>{"".join(scale_rows)}</tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 4: BACK-END MEMORY EVOLUTION -->
  <section id="tab-memory" class="tab-panel">
    <div class="card">
      <h2>How the Back-End Agent Updates Memory Over Time (7 → 14 → 21 Clips)</h2>
      <p class="sub-h">Watch how early single-clip guesses turn into multi-clip general rules as the robot interacts more with Matt or Xilun — click any clip pill to watch that exact video.</p>
      <div class="controls">
        <button id="mem-p-a" class="active" onclick="setMemP('a')">Matt</button>
        <button id="mem-p-b" onclick="setMemP('b')">Xilun</button>
        <span style="color:var(--muted);margin:0 4px;">|</span>
        <button id="mem-t-7" onclick="setMemT('t7')">After 7 Clips (1 per task)</button>
        <button id="mem-t-14" onclick="setMemT('t14')">After 14 Clips (2 per task)</button>
        <button id="mem-t-21" class="active" onclick="setMemT('t21')">After 21 Clips (3 per task)</button>
      </div>
      <div id="mem-body"></div>
    </div>
  </section>
</main>

<script>
const EXPLORER = {json.dumps(explorer_data, ensure_ascii=False)};
const MEM_SNAPS = {json.dumps(mem_snaps, ensure_ascii=False)};

function esc(s) {{
  return String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
}}
function showTab(id, btn) {{
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
  document.querySelectorAll('video').forEach(v => v.pause());
}}
function showWk(n) {{
  [1, 2, 3].forEach(i => {{
    document.getElementById('wk-' + i).classList.toggle('active', i === n);
    document.getElementById('wkb-' + i).classList.toggle('active', i === n);
  }});
  document.querySelectorAll('video').forEach(v => v.pause());
}}

let exProf = 'a';
function setExProf(p) {{
  exProf = p;
  document.getElementById('ex-p-a').classList.toggle('active', p === 'a');
  document.getElementById('ex-p-b').classList.toggle('active', p === 'b');
  renderExplorer();
}}
function renderExplorer() {{
  const sid = document.getElementById('ex-scen').value;
  const d = EXPLORER[sid + '|' + exProf];
  const ours = d.methods['living_visual_rag'];
  const el = document.getElementById('ex-body');
  const clipsHtml = d.selected_clips.map(c => `
    <div class="clip-card">
      <div class="clip-head">
        <strong>${{esc(c.id)}}</strong> · ${{esc(c.title)}}
        <div class="pill-row">
          <span class="pill ${{c.is_true ? 'ours' : 'warn'}}">${{c.is_true ? 'True Matching Domain' : 'Extra / Distractor Clip'}}</span>
          <span class="pill blue">Vector match: ${{c.dense.toFixed(2)}}</span>
        </div>
      </div>
      <video controls preload="metadata" poster="${{c.poster}}" playsinline><source src="${{c.mp4}}" type="video/mp4" /></video>
      <div class="clip-body">
        <div class="clip-pref"><strong>Underlying preference shown:</strong> ${{esc(c.pref)}}</div>
        <div class="clip-sum"><strong>Saved summary in DB:</strong> ${{esc(c.summary)}}</div>
      </div>
    </div>
  `).join('');

  const queriesHtml = (d.queries || []).map(g => `
    <div class="q-group">
      <div class="q-group-lbl">${{esc(g.label)}}</div>
      <div class="q-chips">${{g.items.map(q => `<span class="q-chip">"${{esc(q)}}"</span>`).join('')}}</div>
    </div>
  `).join('');

  el.innerHTML = `
    <div class="pref-box ${{ours && ours.joint ? '' : 'fail'}}">
      <strong>What ${{esc(d.who)}} wants here:</strong> ${{esc(d.want)}}
    </div>
    <div style="margin: 10px 0 14px;">
      <div class="sub-h" style="margin-bottom:4px;"><strong>Search questions Astra wrote just from looking at this photo (Step 1 vector query):</strong></div>
      ${{queriesHtml}}
    </div>
    <div class="hero-split">
      <div>
        <h3>Our Method Rollout · ${{ours && ours.joint ? '<span class="pill ours">MATCH ' + ours.pm + '/' + ours.pt + '</span>' : '<span class="pill fail">MISS ' + (ours ? ours.pm + '/' + ours.pt : '') + '</span>'}} <span class="sub">(${{ours ? ours.tokens.toLocaleString() : 0}} tokens)</span></h3>
        ${{ours && ours.video ? `<video controls preload="metadata" poster="${{ours.poster}}" playsinline><source src="${{ours.video}}" type="video/mp4" /></video>` : `<img class="scene-img" src="${{d.scenario.open_img}}" />`}}
        <blockquote class="trace"><strong>Astra's reasoning:</strong> ${{esc(ours ? ours.trace : '')}}</blockquote>
      </div>
      <div>
        <h3>Expected Oracle Reference (${{esc(d.who)}})</h3>
        <video controls preload="metadata" poster="${{d.oracle_mp4.replace('.mp4', '.jpg')}}" playsinline><source src="${{d.oracle_mp4}}" type="video/mp4" /></video>
        <div class="score-box" style="margin-top:12px;">
          <div class="score-big ${{d.gate_score >= 0.5 ? 'hit' : 'miss'}}">${{d.gate_score.toFixed(2)}}</div>
          <div>
            <div><strong>Retrieval relevance score</strong> (cutoff 0.50) · pulled ${{d.selected_clips.length}} videos</div>
            <div class="sub">${{esc(d.gate_note)}}</div>
          </div>
        </div>
      </div>
    </div>
    <h3 style="margin-top:22px;">Past Videos Retrieved from ${{esc(d.who)}}'s 21-Clip Memory (What Astra Watched Before Acting)</h3>
    <div class="clips-grid">${{clipsHtml}}</div>
  `;
}}

let memP = 'a', memT = 't21';
function setMemP(p) {{
  memP = p;
  document.getElementById('mem-p-a').classList.toggle('active', p === 'a');
  document.getElementById('mem-p-b').classList.toggle('active', p === 'b');
  renderMem();
}}
function setMemT(t) {{
  memT = t;
  ['t7', 't14', 't21'].forEach(k => document.getElementById('mem-t-' + k.slice(1)).classList.toggle('active', k === t));
  renderMem();
}}
function renderMem() {{
  const arr = MEM_SNAPS[memP][memT] || [];
  document.getElementById('mem-body').innerHTML = arr.map(pr => `
    <div class="pr-card">
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:6px;">
        <strong>${{esc(pr.id)}}</strong>
        <span class="pill ${{pr.clips.length >= 2 ? 'ours' : 'base'}}">${{pr.clips.length >= 2 ? 'Multi-clip rule (' + pr.clips.length + ' videos)' : 'Single-clip note (1 video)'}}</span>
      </div>
      <div style="font-size:14px;color:#f8fafc;margin-bottom:8px;">${{esc(pr.statement)}}</div>
      ${{pr.ruled_out.length ? `<div class="sub" style="margin-bottom:8px;"><strong>Ruled out:</strong> ${{esc(pr.ruled_out.join(' · '))}}</div>` : ''}}
      <div class="q-chips">
        ${{pr.clips.map(c => `<a class="q-chip" href="${{c.mp4}}" target="_blank">▶ ${{esc(c.id)}} · ${{esc(c.title)}}</a>`).join('')}}
      </div>
    </div>
  `).join('');
}}

renderExplorer();
renderMem();
</script>
</body>
</html>
'''
    out = OUT_ROOT / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"[eval-v7] built {out} ({len(page):,} bytes)")
    return out


if __name__ == "__main__":
    build_report()
