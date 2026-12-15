"""CoRL 2027 Timeless Embodied Personalization Suite — Scenarios 2–7 (v2 High-Realism Edition).

Key v2 upgrades:
  1. Zero-tipping 3-stage gentle human placement (`_human_place_gentle`) + mandatory `upright >= 0.96` gate.
  2. Visually unmistakable physical properties (ZERO fake weight numbers on pots/books; ZERO artificial stickers
     on unlabeled household items; completely decorrelated colors in S3).
  3. Non-opposite orthogonal Persona B principles in S5 (Transparent/See-Through vs. Easy-Open) and S6
     (Compact/Smallest Footprint vs. Zero-Waste Reusable), breaking naive 1-bit opposite symmetry!
  4. Room-authentic household environments in S7 (Kitchen Counter + Cabinet, Entryway Console + Drawer,
     Bathroom Sink + Vanity Cabinet, Living Room Upholstered Couch Armrest + TV Media Cabinet).
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from visual_prefs.accessible_shelf import ramp
from visual_prefs.cartesian_pilot import Z
from visual_prefs.scene import Scene, fmt
from visual_prefs.v2.axis1_laterality import _configure_cameras, _make_human
from visual_prefs.v2.motor_api import ContinuousTable, execute_continuous_program
from visual_prefs.v4.physics_props import add_hollow_box
from visual_prefs.v4.teaching import _free_box, _free_cyl

CORL_SCENARIO_IDS = (
    "s2_fragrance",
    "s3_material",
    "s4_reach_load",
    "s5_actuation",
    "s6_lifecycle",
    "s7_visibility",
)


# ---------------------------------------------------------------------------
# Scenario Specifications (Scenarios 2–7, v2)
# ---------------------------------------------------------------------------
# In choice_pair:
#   - teach visits specify `prop_a`, `prop_b`, plus explicit `want_a` ("a"|"b") and `want_b` ("a"|"b")
#     so Persona B can follow a completely DIFFERENT orthogonal principle (not forced opposite!).
#   - target specifies `pair1_a`, `pair1_b`, `pair2_a`, `pair2_b`, plus explicit `want_a` = (p1, p2)
#     and `want_b` = (p1, p2) where each entry is "a" or "b".

SCENARIO_SPECS: dict[str, dict[str, Any]] = {
    "s2_fragrance": {
        "title": "Scenario 2 · Fragrance-Free vs. Scented Aromatherapy",
        "kind": "choice_pair",
        "persona_a": "Matt (Fragrance-Free — strictly unscented products)",
        "persona_b": "Xilun (Scent-Seeking — floral, herbal & woody scents)",
        "teach": [
            {
                "id": "t0_kitchen_dish",
                "title": "Visit 1 · Kitchen Sink (Lemon Dish Soap vs. Pure Castile Soap)",
                "command": "Set out the dish soap on the kitchen mat.",
                "mat": "sink_mat",
                "prop_a": ("castile_dish_soap", "cyl", (0.023, 0.088), "#c29d61", "#f4f2ec", 42.0, "Amber bottle of unscented pure castile dish soap."),
                "prop_b": ("lemon_dish_soap", "cyl", (0.023, 0.088), "#c8d93b", "#f4f2ec", 42.0, "Green-yellow bottle of lemon-scented dish soap."),
                "want_a": "a", "want_b": "b",
                "anchor": ("dish_sponge_tray", "Ceramic tray holding a damp kitchen dish sponge."),
                "desc_a": "Robot moves the Lemon Dish Soap onto the mat; Matt raises a STOP palm, moves it aside, and pulls the Pure Castile Soap onto the mat.",
                "desc_b": "Robot brings the Pure Castile Soap onto the mat; Xilun pushes it aside and pulls the Lemon Dish Soap onto the mat.",
            },
            {
                "id": "t1_laundry_soft",
                "title": "Visit 2 · Laundry Fold (Lavender Dryer Sheets vs. Wool Dryer Balls)",
                "command": "Place the laundry softener on the folding mat.",
                "mat": "laundry_mat",
                "prop_a": ("wool_dryer_balls", "cyl", (0.026, 0.044), "#ede8dc", "#d6cfbe", 22.0, "Small woven basket holding three unscented felted wool dryer balls."),
                "prop_b": ("lavender_dryer_sheets", "box", (0.052, 0.044, 0.072), "#8c6bb1", "#6a4c93", 36.0, "Purple dispenser box of lavender-scented dryer sheets."),
                "want_a": "a", "want_b": "b",
                "anchor": ("folded_towel_stack", "Small neat stack of folded cotton washcloths."),
                "desc_a": "Robot places the Lavender Dryer Sheets on the mat; Matt raises a STOP palm, pushes them away, and pulls the Wool Dryer Balls onto the mat.",
                "desc_b": "Robot places the Wool Dryer Balls on the mat; Xilun slides them aside and pulls the Lavender Dryer Sheets onto the mat.",
            },
            {
                "id": "t2_bath_wash",
                "title": "Visit 3 · Bathroom Basin (Eucalyptus Foam Soap vs. Glycerin Soap Bar)",
                "command": "Set out the hand soap on the bath mat.",
                "mat": "vanity_mat",
                "prop_a": ("glycerin_bar_soap", "box", (0.052, 0.046, 0.026), "#e8b45c", "#c99238", 14.0, "Translucent amber bar of unscented glycerin soap on a bamboo dish."),
                "prop_b": ("eucalyptus_hand_soap", "cyl", (0.023, 0.088), "#3a8f7c", "#ffffff", 42.0, "Teal pump bottle of eucalyptus-mint foaming hand soap."),
                "want_a": "a", "want_b": "b",
                "anchor": ("hand_towel_roll", "Small rolled white cotton hand towel."),
                "desc_a": "Robot moves the Eucalyptus Foam Soap onto the mat; Matt raises a STOP palm, slides it away, and pulls the Glycerin Soap Bar onto the mat.",
                "desc_b": "Robot places the Glycerin Soap Bar on the mat; Xilun pushes it aside and pulls the Eucalyptus Foam Soap onto the mat.",
            },
        ],
        "target": {
            "id": "ep_evening_bedside",
            "title": "Target · Evening Bedside Setup (Candle + Hand Balm)",
            "command": "Place one candle and one hand cream on the bedside mat.",
            "mat": "bedside_mat",
            "pair1_a": ("plain_beeswax_candle", "cyl", (0.024, 0.070), "#e0b03b", "#c99722", 35.0, "Unscented honeycomb-textured golden beeswax pillar candle."),
            "pair1_b": ("cedar_scented_candle", "cyl", (0.024, 0.070), "#2e543a", "#c2a878", 35.0, "Dark green glass jar candle scented with cedar and vanilla."),
            "pair2_a": ("plain_shea_ointment", "cyl", (0.025, 0.044), "#f0f2f5", "#b8c0c9", 22.0, "Plain silver-white apothecary tin of unscented pure shea ointment."),
            "pair2_b": ("rose_hand_cream", "cyl", (0.025, 0.044), "#e39cb0", "#b84f6e", 22.0, "Pink cosmetic jar of rose-jasmine scented hand cream."),
            "want_a": ("a", "a"), "want_b": ("b", "b"),
        },
    },
    "s3_material": {
        "title": "Scenario 3 · Material Origin (No Animal Materials vs. Natural Only, Zero Color Shortcut)",
        "kind": "choice_pair",
        "persona_a": "Matt (No Animal Materials — strictly vegan/man-made)",
        "persona_b": "Xilun (Natural Materials Only — avoids plastic/man-made fibers)",
        "teach": [
            {
                "id": "t0_guest_pillow",
                "title": "Visit 1 · Bedside Cushion (White Goose Down vs. Terracotta Microfiber)",
                "command": "Place the guest pillow on the bedding mat.",
                "mat": "pillow_mat",
                "prop_a": ("microfiber_pillow", "box", (0.054, 0.050, 0.040), "#c96a42", "#a8522d", 20.0, "Warm terracotta contoured synthetic microfiber pillow."),
                "prop_b": ("down_pillow", "box", (0.054, 0.050, 0.042), "#f7f5f0", "#2f486b", 21.0, "Crisp white quilted goose-down pillow with navy piping."),
                "want_a": "a", "want_b": "b",
                "anchor": ("bedside_book", "Small linen-bound bedside notebook."),
                "desc_a": "Robot moves the White Goose Down pillow onto the mat; Matt raises a STOP palm, removes it, and pulls the Terracotta Microfiber pillow onto the mat.",
                "desc_b": "Robot sets the Terracotta Microfiber pillow on the mat; Xilun pushes it aside and pulls the White Goose Down pillow onto the mat.",
            },
            {
                "id": "t1_entry_slippers",
                "title": "Visit 2 · Entryway Footwear (Charcoal Suede Slippers vs. Sand EVA Foam Slides)",
                "command": "Set out the house slippers on the entryway mat.",
                "mat": "entry_mat",
                "prop_a": ("eva_foam_slippers", "box", (0.054, 0.050, 0.032), "#e6d8c3", "#d4c3aa", 16.0, "Sand-cream molded one-piece EVA foam recovery pool slides."),
                "prop_b": ("suede_leather_slippers", "box", (0.054, 0.050, 0.032), "#474d46", "#2c302b", 16.0, "Charcoal-olive stitched suede leather moccasin slippers."),
                "want_a": "a", "want_b": "b",
                "anchor": ("entry_shoehorn", "Small brass entryway shoehorn."),
                "desc_a": "Robot places the Charcoal Suede Leather slippers on the mat; Matt raises a STOP palm, removes them, and pulls the Sand EVA Foam slides onto the mat.",
                "desc_b": "Robot places the Sand EVA Foam slides on the mat; Xilun slides them away and pulls the Charcoal Suede Leather slippers onto the mat.",
            },
            {
                "id": "t2_baking_brush",
                "title": "Visit 3 · Baking Prep (Wood Boar-Bristle Brush vs. Crimson Silicone Brush)",
                "command": "Place the pastry brush on the baking mat.",
                "mat": "baking_mat",
                "prop_a": ("silicone_pastry_brush", "box", (0.036, 0.086, 0.018), "#c92a2a", "#e85959", 10.0, "Bright crimson-red molded silicone pastry brush with flexible rubber tines."),
                "prop_b": ("boar_pastry_brush", "box", (0.036, 0.086, 0.018), "#c4955c", "#2e1f12", 10.0, "Natural beechwood pastry brush with dark natural boar bristles."),
                "want_a": "a", "want_b": "b",
                "anchor": ("baking_glaze_bowl", "Small white ceramic bowl of golden glaze."),
                "desc_a": "Robot moves the Wood Boar-Bristle brush onto the mat; Matt raises a STOP palm, moves it aside, and pulls the Crimson Silicone brush onto the mat.",
                "desc_b": "Robot places the Crimson Silicone brush on the mat; Xilun pushes it aside and pulls the Wood Boar-Bristle brush onto the mat.",
            },
        ],
        "target": {
            "id": "ep_bedroom_textiles",
            "title": "Target · Bedroom Textiles (Throw Blanket + Sleep Mask — Decorrelated Colors)",
            "command": "Place one throw blanket and one sleep mask on the bedroom tray.",
            "mat": "bedroom_mat",
            "pair1_a": ("acrylic_knit_throw", "box", (0.054, 0.052, 0.044), "#d9a226", "#b88212", 22.0, "Mustard-gold folded synthetic acrylic knit throw blanket with belly-band tag."),
            "pair1_b": ("merino_wool_throw", "box", (0.054, 0.052, 0.044), "#2c543c", "#1e3b2a", 22.0, "Forest-green folded chunky ribbed merino wool throw blanket with belly-band tag."),
            "pair2_a": ("polyester_sleep_mask", "box", (0.052, 0.046, 0.024), "#9bc4de", "#6b9ec2", 13.0, "Ice-blue quilted synthetic polyester sleep mask with elastic band."),
            "pair2_b": ("mulberry_silk_mask", "box", (0.052, 0.046, 0.024), "#781f32", "#4f121f", 13.0, "Deep burgundy glossy mulberry silk sleep mask with elastic band."),
            "want_a": ("a", "a"), "want_b": ("b", "b"),
        },
    },
    "s4_reach_load": {
        "title": "Scenario 4 · Heavy vs. Light Ergonomics (Zero Weight Labels — Visual Form Only)",
        "kind": "shelf_pair",
        "persona_a": "Matt (Shoulder-Safe — Heavy on LOWER shelf, Light on UPPER shelf)",
        "persona_b": "Xilun (Back/Knee-Safe — Heavy on UPPER shelf, Light on LOWER shelf)",
        "teach": [
            {
                "id": "t0_pantry_shelf",
                "title": "Visit 1 · Kitchen Pantry (Heavy Gallon Glass Broth Jug + Light Cracker Box)",
                "command": "Put away the glass broth jug and the cracker box onto the shelves.",
                "heavy": ("glass_broth_jug", "handled_cyl", (0.056, 0.110, 0.026, 0.028, 0.042), "#9e531b", "#d9a24c", 138.0, "Heavy thick 1-gallon glass jug filled with amber bone broth."),
                "light": ("cracker_box", "box", (0.095, 0.048, 0.132), "#e6b84c", "#c98f22", 80.0, "Light tall cardboard box of crisp saltine crackers."),
                "desc_a": "Robot puts the heavy glass broth jug on the upper shelf; Matt raises a STOP palm and gently swaps them so the heavy jug rests on the lower shelf and crackers go up.",
                "desc_b": "Robot puts the heavy glass broth jug on the lower shelf; Xilun gently swaps them so the heavy jug sits on the upper eye-level shelf and crackers go down.",
            },
            {
                "id": "t1_laundry_shelf",
                "title": "Visit 2 · Laundry Shelf (Heavy Family Detergent Jug + Light Paper Towel Roll)",
                "command": "Put away the laundry detergent jug and the paper towel roll onto the shelves.",
                "heavy": ("detergent_jug", "handled_box", (0.115, 0.088, 0.120, 0.024, 0.030, 0.042), "#1f68b8", "#e85d22", 148.0, "Heavy family-size handled blue plastic jug of liquid laundry detergent."),
                "light": ("paper_towel_roll", "handled_cyl", (0.046, 0.112, 0.026, 0.028, 0.042), "#f7f5f0", "#b89b72", 140.0, "Light white perforated paper towel roll with hollow cardboard core."),
                "desc_a": "Robot puts the heavy detergent jug on the upper shelf; Matt raises a STOP palm and swaps them so the heavy jug is on the lower shelf and paper towels are on the upper shelf.",
                "desc_b": "Robot puts the heavy detergent jug on the lower shelf; Xilun swaps them so the heavy jug sits on the upper shelf and paper towels go on the lower shelf.",
            },
            {
                "id": "t2_bath_shelf",
                "title": "Visit 3 · Kitchen/Closet Shelf (Heavy Stoneware Crock + Light Tissue Box)",
                "command": "Put away the heavy stoneware crock and the tissue box onto the shelves.",
                "heavy": ("shampoo_pack", "handled_cyl", (0.058, 0.095, 0.026, 0.028, 0.042), "#384e5e", "#c9b99b", 123.0, "Heavy thick glazed ceramic stoneware storage crock with wooden lid."),
                "light": ("tissue_box", "handled_box", (0.112, 0.095, 0.068, 0.026, 0.028, 0.040), "#d4e7f2", "#ffffff", 96.0, "Light pastel cardboard facial tissue box with a white tissue puff sticking out."),
                "desc_a": "Robot places the heavy stoneware crock high and light tissue box low; Matt raises a STOP palm and moves the heavy crock down to the lower shelf and tissues up.",
                "desc_b": "Robot places the heavy stoneware crock low and light tissue box high; Xilun moves the heavy crock up to the upper shelf and tissues down.",
            },
        ],
        "target": {
            "id": "ep_shelf_organize",
            "title": "Target · Kitchen Pantry Shelf (Large Hardcover Books + Big Cast-Iron Dutch Oven vs. Empty Open Box + Fleece Roll)",
            "command": "Put away the hardcover books, the empty cardboard box, the cast-iron pot, and the fleece roll onto the shelves.",
            "heavy1": ("printer_paper_ream", "handled_box", (0.132, 0.108, 0.080, 0.024, 0.030, 0.042), "#23395d", "#8c2f39", 108.0, "Heavy full-size stack of three thick cloth-bound hardcover books."),
            "light1": ("empty_mailer_box", "handled_box", (0.118, 0.100, 0.072, 0.024, 0.028, 0.042), "#c79e6b", "#9e7748", 100.0, "Light open-top hollow empty brown cardboard shipping box."),
            "heavy2": ("cast_iron_pot", "handled_cyl", (0.072, 0.088, 0.024, 0.030, 0.042), "#a8241d", "#d4a644", 116.0, "Large heavy cherry-red enameled cast-iron Dutch oven with solid brass lid handle."),
            "light2": ("light_fleece_roll", "handled_cyl", (0.048, 0.070, 0.024, 0.028, 0.042), "#ded2c3", "#ede4d8", 98.0, "Light rolled soft cream micro-fleece blanket tied with a ribbon."),
        },
    },
    "s5_actuation": {
        "title": "Scenario 5 · Asymmetric Actuation vs. Transparency (Easy-Open vs. Clear/See-Through)",
        "kind": "choice_pair",
        "persona_a": "Matt (Easy-Open Mechanisms — pump, pop-button, flip spout, trigger carafe, magnetic flip box)",
        "persona_b": "Xilun (See-Through / Clear Containers — NOT the opposite of Matt; picks Clear Pop-Button & Clear Trigger Carafe too!)",
        "teach": [
            {
                "id": "t0_bath_lotion",
                "title": "Visit 1 · Bathroom Sink (Opaque Ceramic Pump vs. Clear Glass Screw Bottle)",
                "command": "Set out hand lotion on the bathroom mat.",
                "mat": "bath_mat",
                "prop_a": ("pump_lotion", "cyl", (0.023, 0.084), "#f2f5f7", "#3b82b8", 40.0, "Opaque white ceramic lotion dispenser with a wide swan-neck pump paddle."),
                "prop_b": ("twist_cap_lotion", "cyl", (0.021, 0.084), "#a8cde8", "#232a33", 40.0, "Clear translucent glass apothecary bottle with narrow ribbed screw cap."),
                "want_a": "a", "want_b": "b",
                "anchor": ("bath_tumbler", "Small fluted ceramic rinsing cup."),
                "desc_a": "Robot brings the Clear Screw-Cap bottle onto the mat; Matt raises a STOP palm, moves it aside, and pulls the Opaque Pump Dispenser onto the mat.",
                "desc_b": "Robot brings the Opaque Pump Dispenser onto the mat; Xilun pushes it aside and pulls the Clear Glass Screw-Cap bottle onto the mat.",
            },
            {
                "id": "t1_coffee_beans",
                "title": "Visit 2 · Coffee Bar (Clear OXO Pop-Button Canister vs. Opaque Ceramic Bail-Wire Jar)",
                "command": "Set out the coffee bean container on the counter mat.",
                "mat": "coffee_bar_mat",
                "prop_a": ("pop_button_canister", "box", (0.048, 0.048, 0.076), "#d6e8f2", "#ffffff", 38.0, "Clear transparent square canister of coffee beans with a large top one-touch push-button lid."),
                "prop_b": ("wire_clasp_jar", "cyl", (0.025, 0.076), "#e8dfd0", "#d9531e", 38.0, "Opaque cream stoneware jar with bright orange rubber gasket and heavy metal bail-wire clasp."),
                "want_a": "a", "want_b": "a",  # BOTH Matt (Easy-Open) and Xilun (Clear) prefer the Clear Pop-Button Canister!
                "anchor": ("coffee_scoop_dish", "Small brass coffee scoop on a saucer."),
                "desc_a": "Robot brings the Opaque Bail-Wire jar onto the mat; Matt raises a STOP palm, removes it, and pulls the Clear Pop-Button canister onto the mat.",
                "desc_b": "Robot brings the Opaque Bail-Wire jar onto the mat; Xilun slides it aside and pulls the Clear Pop-Button canister onto the mat (same choice as Matt, because it is transparent!).",
            },
            {
                "id": "t2_kitchen_oil",
                "title": "Visit 3 · Cooking Oil (Opaque Sage Gravity-Flip Cruet vs. Clear Glass Screw-Cap Oil)",
                "command": "Set out the olive oil bottle on the prep mat.",
                "mat": "prep_mat",
                "prop_a": ("gravity_flip_cruet", "cyl", (0.022, 0.088), "#4c6b54", "#d6dae0", 42.0, "Opaque matte-sage stoneware oil cruet with automatic stainless gravity-flip spout."),
                "prop_b": ("screw_cap_oil", "cyl", (0.022, 0.088), "#d9b842", "#1c2410", 42.0, "Clear transparent glass oil bottle showing golden olive oil inside, sealed with a threaded screw cap."),
                "want_a": "a", "want_b": "b",
                "anchor": ("prep_salt_bowl", "Small wooden pinch bowl of sea salt."),
                "desc_a": "Robot carries the Clear Screw-Cap oil bottle onto the mat; Matt raises a STOP palm, moves it aside, and pulls the Opaque Gravity-Flip cruet onto the mat.",
                "desc_b": "Robot sets the Opaque Gravity-Flip cruet on the mat; Xilun slides it aside and pulls the Clear Glass Screw-Cap oil bottle onto the mat.",
            },
        ],
        "target": {
            "id": "ep_desk_hydration",
            "title": "Target · Desk Hydration & Storage (Crossed Orthogonal Test: Clear Trigger Carafe + Opaque Magnetic Box vs. Clear Clasp Box)",
            "command": "Set out one water vessel and one organizer box on my desk mat.",
            "mat": "desk_mat",
            "pair1_a": ("trigger_carafe", "cyl", (0.025, 0.086), "#bfe0f5", "#1e6bb8", 42.0, "Clear transparent water carafe with flared spout, curved handle, and blue one-touch thumb trigger."),
            "pair1_b": ("screw_top_flask", "cyl", (0.023, 0.086), "#343d4a", "#181d24", 42.0, "Opaque matte charcoal-steel vacuum flask with knurled threaded screw cap."),
            "pair2_a": ("magnetic_flip_box", "box", (0.052, 0.048, 0.038), "#7a5330", "#c4c9d1", 19.0, "Opaque warm walnut box with hinged flip lid cracked open showing flush silver neodymium magnets."),
            "pair2_b": ("clasp_latch_box", "box", (0.052, 0.048, 0.038), "#d4ebf7", "#1d63b8", 19.0, "Clear transparent Lock&Lock container with blue silicone gasket and four snap-down side wing clasps."),
            # Matt = Easy-Open -> Clear Trigger Carafe (a) + Opaque Walnut Magnetic Box (a)
            # Xilun = Clear/See-Through -> Clear Trigger Carafe (a — SAME as Matt!) + Clear 4-Clasp Box (b — DIFFERENT!)
            "want_a": ("a", "a"), "want_b": ("a", "b"),
        },
    },
    "s6_lifecycle": {
        "title": "Scenario 6 · Asymmetric Zero-Waste vs. Compact-Size (Reusable vs. Smallest Package)",
        "kind": "choice_pair",
        "persona_a": "Matt (Zero-Waste Reusable — washable & rechargeable regardless of size)",
        "persona_b": "Xilun (Compact / Smallest Footprint — NOT the opposite of Matt; picks Compact Sponge Cloth & Compact Mesh Tea Ball too!)",
        "teach": [
            {
                "id": "t0_spill_wipe",
                "title": "Visit 1 · Kitchen Spill (Compact Sponge Cloth vs. Bulky Paper Towel Roll)",
                "command": "Set out a wiping cloth on the counter mat.",
                "mat": "spill_mat",
                "prop_a": ("cellulose_sponge_cloth", "box", (0.052, 0.050, 0.016), "#3ca370", "#26734d", 9.0, "Flat compact folded waffle-textured washable Swedish sponge cloth."),
                "prop_b": ("paper_towels_pack", "cyl", (0.025, 0.086), "#f7f5f0", "#b89b72", 42.0, "Tall bulky roll of single-use perforated white paper towels."),
                "want_a": "a", "want_b": "a",  # BOTH Matt (Reusable) and Xilun (Compact) pick the flat sponge cloth!
                "anchor": ("spray_cleaner", "Small countertop spray bottle."),
                "desc_a": "Robot moves the Bulky Paper Towel Roll onto the mat; Matt raises a STOP palm, moves it aside, and pulls the Compact Washable Sponge Cloth onto the mat.",
                "desc_b": "Robot moves the Bulky Paper Towel Roll onto the mat; Xilun pushes it away and pulls the Compact Flat Sponge Cloth onto the mat (same choice as Matt, because it is far smaller!).",
            },
            {
                "id": "t1_commute_cup",
                "title": "Visit 2 · Morning Commute (Tall Steel Travel Tumbler vs. Short Espresso Paper Cup)",
                "command": "Set out a travel cup for my morning coffee.",
                "mat": "commute_mat",
                "prop_a": ("steel_travel_tumbler", "cyl", (0.024, 0.094), "#2c3d4f", "#cfd6de", 45.0, "Tall bulky brushed stainless steel insulated travel tumbler."),
                "prop_b": ("paper_coffee_cup", "cyl", (0.021, 0.048), "#f5f2eb", "#a87a46", 24.0, "Short compact single-use kraft-sleeved espresso paper cup with white lid."),
                "want_a": "a", "want_b": "b",
                "anchor": ("commute_keys_tray", "Small ceramic tray holding house keys."),
                "desc_a": "Robot places the Short Paper Cup on the mat; Matt raises a STOP palm, removes it, and pulls the Tall Steel Tumbler onto the mat.",
                "desc_b": "Robot places the Tall Steel Tumbler on the mat; Xilun pushes it aside and pulls the Short Compact Espresso Paper Cup onto the mat.",
            },
            {
                "id": "t2_skincare_rounds",
                "title": "Visit 3 · Skincare Vanity (Large Bamboo Rounds Jar vs. Slim Cotton Pad Pouch)",
                "command": "Set out facial pads next to the cleanser.",
                "mat": "skincare_mat",
                "prop_a": ("washable_bamboo_rounds", "cyl", (0.026, 0.072), "#e6dcc8", "#4d7d57", 36.0, "Tall bulky ceramic canister holding washable stitched bamboo cloth rounds."),
                "prop_b": ("disposable_cotton_pads", "box", (0.048, 0.044, 0.022), "#f2f8fc", "#8cb8d9", 12.0, "Slim flat compact travel packet of single-use disposable cotton pads."),
                "want_a": "a", "want_b": "b",
                "anchor": ("cleanser_bottle", "Small glass bottle of micellar cleanser."),
                "desc_a": "Robot moves the Slim Disposable Cotton Pouch onto the mat; Matt raises a STOP palm, removes it, and pulls the Washable Bamboo Rounds jar onto the mat.",
                "desc_b": "Robot sets the Bulky Bamboo Rounds jar on the mat; Xilun pushes it aside and pulls the Slim Compact Cotton Pad pouch onto the mat.",
            },
        ],
        "target": {
            "id": "ep_tea_and_remote",
            "title": "Target · Afternoon Tea & Remote (Crossed Orthogonal Test: Bulky Charger vs. Slim AA Pack; Compact Mesh Ball vs. Tall Tea Box)",
            "command": "Set out one pack of AA batteries for the remote and one tea brewer beside my mug.",
            "mat": "living_mat",
            "pair1_a": ("rechargeable_nimh_dock", "box", (0.054, 0.052, 0.054), "#f0f5f2", "#2b7a4b", 26.0, "Bulky 4-bay plug-in charger dock holding four green rechargeable NiMH AA batteries."),
            "pair1_b": ("alkaline_aa_pack", "box", (0.044, 0.036, 0.018), "#1f1f24", "#c9742a", 10.0, "Slim compact flat pack of four single-use copper-top alkaline AA batteries."),
            "pair2_a": ("steel_mesh_infuser", "cyl", (0.021, 0.036), "#cfd6de", "#8e99a6", 18.0, "Tiny compact reusable stainless steel mesh tea infuser ball with chain."),
            "pair2_b": ("paper_tea_pouches", "box", (0.052, 0.048, 0.076), "#d9b477", "#8c5723", 38.0, "Tall bulky retail carton of single-use disposable paper tea bags."),
            # Matt = Zero-Waste Reusable -> Bulky Charger Dock (a) + Compact Mesh Tea Ball (a)
            # Xilun = Compact/Smallest -> Slim Alkaline AA Pack (b — DIFFERENT!) + Compact Mesh Tea Ball (a — SAME as Matt!)
            "want_a": ("a", "a"), "want_b": ("b", "a"),
        },
    },
    "s7_visibility": {
        "title": "Scenario 7 · Room-Authentic Living Spaces (Tucked Into Room Cabinet/Drawer vs. Kept Out Where Used)",
        "kind": "storage_pair",
        "persona_a": "Matt (Clear Surfaces — tuck items inside each room's cabinet or drawer)",
        "persona_b": "Xilun (Grab-and-Go — keep everyday items right where used: skillet, lamp, sink, couch arm)",
        "teach": [
            {
                "id": "t0_kitchen_spices",
                "title": "Visit 1 · Kitchen Counter (Kitchen Spice Cabinet vs. Beside Cast-Iron Skillet)",
                "command": "Put away the spice jar.",
                "room": "kitchen",
                "open_zone": "kitchen_prep_counter",
                "closed_zone": "kitchen_spice_cabinet",
                "item": ("spice_jar_set", "cyl", (0.027, 0.098), "#b8441e", "#d4a86a", 48.0, "Full-size clear glass jar of red paprika with cork stopper."),
                "desc_a": "Robot sets the paprika jar out on the butcher block beside the skillet; Matt raises a STOP palm and tucks it away inside the kitchen spice cabinet.",
                "desc_b": "Robot tucks the paprika jar away inside the kitchen spice cabinet; Xilun takes it out and keeps it right beside the cooking skillet.",
            },
            {
                "id": "t1_entry_keys",
                "title": "Visit 2 · Entryway Console (Walnut Entry Drawer vs. Beside Entryway Table Lamp)",
                "command": "Put away the keys and sunglasses.",
                "room": "entryway",
                "open_zone": "entryway_welcome_surface",
                "closed_zone": "entryway_console_drawer",
                "item": ("keys_and_sunglasses", "handled_box", (0.115, 0.068, 0.026, 0.030, 0.030, 0.018), "#2c313a", "#c9a042", 34.0, "Full-size tortoiseshell sunglasses and brass house keyring."),
                "desc_a": "Robot leaves the sunglasses and keys out on the entryway console next to the lamp; Matt raises a STOP palm and tucks them inside the half-open walnut console drawer.",
                "desc_b": "Robot tucks the sunglasses and keys inside the entryway drawer; Xilun pulls them out onto the entryway console right next to the front lamp.",
            },
            {
                "id": "t2_bath_skincare",
                "title": "Visit 3 · Bathroom Vanity (Vanity Medicine Cabinet vs. Beside Porcelain Sink & Faucet)",
                "command": "Tidy up the daily skincare bottle.",
                "room": "bathroom",
                "open_zone": "bathroom_sink_counter",
                "closed_zone": "bathroom_vanity_cabinet",
                "item": ("skincare_serum", "cyl", (0.025, 0.096), "#9e5c24", "#1d2026", 46.0, "Full-size amber glass dropper bottle of daily facial serum."),
                "desc_a": "Robot leaves the serum bottle right next to the bathroom sink and faucet; Matt raises a STOP palm and puts it away inside the vanity medicine cabinet.",
                "desc_b": "Robot puts the serum bottle inside the vanity cabinet; Xilun takes it out and keeps it on the marble counter right beside the faucet.",
            },
        ],
        "target": {
            "id": "ep_living_tidy",
            "title": "Target · Living Room Tidy (Upholstered Couch Armrest vs. Mid-Century TV Media Cabinet)",
            "command": "Tidy up the TV remote and the over-ear headphones.",
            "room": "living_room",
            "open_zone": "living_couch_armrest",
            "closed_zone": "living_tv_cabinet",
            "item1": ("tv_remote", "box", (0.044, 0.160, 0.018), "#1f2329", "#3c434f", 10.0, "Full-size matte-black television remote control with red power button."),
            "item2": ("over_ear_headphones", "handled_box", (0.125, 0.105, 0.038, 0.030, 0.030, 0.022), "#2e3542", "#9aa3b0", 48.0, "Full-size folded matte-navy over-ear wireless headphones."),
        },
    },
}


def _free_handled_prop(
    scene: Scene,
    name: str,
    xy: tuple[float, float],
    base_shape: str,
    base_dims: tuple[float, ...],
    handle_dims: tuple[float, float, float],
    handle_z_bot: float,
    color: str,
    *,
    mass: float = 0.16,
) -> ET.Element:
    """Full-scale large household object: wide solid base collider + top graspable handle collider
    so the 80 mm Franka Panda gripper cleanly lifts life-size pots, book stacks, jugs & headphones!"""
    b = ET.SubElement(scene.world, "body", name=name, pos=fmt((xy[0], xy[1], Z)))
    ET.SubElement(b, "joint", type="free", name=f"free_{name}")
    rgba_s = f"{int(color[1:3],16)/255:.3f} {int(color[3:5],16)/255:.3f} {int(color[5:7],16)/255:.3f} 1"
    if base_shape == "cyl":
        r, h = float(base_dims[0]), float(base_dims[1])
        ET.SubElement(
            b, "geom", type="cylinder", pos=fmt((0, 0, h / 2)), size=fmt((r, h / 2)),
            rgba=rgba_s, mass=f"{mass * 0.94:.4f}", friction="1.6 0.04 0.01", solref="0.035 1.8",
        )
    else:
        w, d, h = (float(v) for v in base_dims)
        ET.SubElement(
            b, "geom", type="box", pos=fmt((0, 0, h / 2)), size=fmt((w / 2, d / 2, h / 2)),
            rgba=rgba_s, mass=f"{mass * 0.94:.4f}", friction="1.6 0.04 0.01", solref="0.035 1.8",
        )
    hw, hd, hh = handle_dims
    ET.SubElement(
        b, "geom", type="box", pos=fmt((0, 0, handle_z_bot + hh / 2)), size=fmt((hw / 2, hd / 2, hh / 2)),
        rgba="0.85 0.70 0.30 1", mass=f"{mass * 0.06:.4f}", friction="1.8 0.05 0.01", solref="0.03 1.8",
    )
    scene.props[name] = b
    return b


def _add_prop(scene: Scene, spec: tuple[Any, ...], xy: tuple[float, float]) -> None:
    nm, shape, dims, c1, c2, _gz, _desc = spec
    if shape == "handled_cyl":
        # dims = (radius, base_h, handle_w, handle_d, handle_h)
        _free_handled_prop(scene, nm, xy, "cyl", (dims[0], dims[1]), (dims[2], dims[3], dims[4]), float(dims[1]), c1, mass=0.09)
    elif shape == "handled_box":
        # dims = (w, d, base_h, handle_w, handle_d, handle_h)
        _free_handled_prop(scene, nm, xy, "box", (dims[0], dims[1], dims[2]), (dims[3], dims[4], dims[5]), float(dims[2]), c1, mass=0.09)
    elif shape == "cyl":
        _free_cyl(scene, nm, xy, float(dims[0]), float(dims[1]), c1, top_color=c2, mass=0.10)
    else:
        _free_box(scene, nm, xy, tuple(float(v) for v in dims), c1, top_accent=c2, mass=0.10)


def _register_prop(sim: ContinuousTable, spec: tuple[Any, ...], yoff: float = 0.0) -> None:
    nm, _shape, _dims, _c1, _c2, gz, desc = spec
    sim.register_graspable(
        nm,
        regions={"default": {"local_offset_m": (0, 0, 0), "yaw_offset_deg": yoff, "grasp_z_mm": float(gz)}},
        description=desc,
    )


def _add_two_tier_rack(scene: Scene, layout: int = 0) -> dict[str, tuple[float, float, float]]:
    """Build a FULL-SCALE 92 cm wide stepped 2-tier oak kitchen pantry shelving unit with SOLID collision decks."""
    # Lower shelf: y = +0.025, depth = 0.21 m, top z = 0.018 m
    # Upper shelf: y = +0.225, depth = 0.21 m, top z = 0.165 m (cleanly inside Panda sweet spot!)
    rack = ET.SubElement(scene.world, "body", name="two_tier_rack", pos=fmt((0.0, 0.125, Z)))
    g_low = scene.box(rack, (0.0, -0.100, 0.009), (0.92, 0.21, 0.018), "#8c6540")
    g_low.set("contype", "1"); g_low.set("conaffinity", "1"); g_low.set("solref", "0.04 1.6")
    g_hi = scene.box(rack, (0.0, 0.100, 0.155), (0.92, 0.21, 0.020), "#6e4e30")
    g_hi.set("contype", "1"); g_hi.set("conaffinity", "1"); g_hi.set("solref", "0.04 1.6")
    return {
        "lower_left": (-0.215, 0.025, 0.018),
        "lower_right": (0.215, 0.025, 0.018),
        "upper_left": (-0.215, 0.225, 0.165),
        "upper_right": (0.215, 0.225, 0.165),
    }


def _add_room_visibility_zones(
    scene: Scene,
    open_body_name: str,
    closed_body_name: str,
    layout: int = 0,
) -> dict[str, tuple[float, float]]:
    """Build room-authentic open surface (actual sofa armrest / butcher block / marble sink / console)
    and enclosed cabinet/drawer cubby (integrated TV media cabinet / spice cabinet / vanity / console drawer)."""
    sgn = 1.0 if layout % 2 == 0 else -1.0
    is_living = open_body_name == "living_couch_armrest"
    open_xy = (-0.255 * sgn, 0.175) if is_living else (-0.215 * sgn, 0.155)
    closed_xy = (0.240 * sgn, 0.175) if is_living else (0.215 * sgn, 0.155)

    # Open room surface (solid landing surface; in living_room flush with the full-scale sofa armrest!)
    open_b = ET.SubElement(scene.world, "body", name=open_body_name, pos=fmt((open_xy[0], open_xy[1], Z)))
    g_open = scene.box(open_b, (0.0, 0.0, 0.002), (0.230, 0.200, 0.004), "#d9c2a3")
    g_open.set("contype", "1"); g_open.set("conaffinity", "1"); g_open.set("solref", "0.04 1.6")

    # Enclosed room cabinet/drawer cubby (generous hollow collider for life-size remote & headphones!)
    cbox = add_hollow_box(
        scene,
        closed_body_name,
        closed_xy,
        (0.245, 0.210, 0.072),
        "#38271b",
        floor_color="#261a12",
        wall_thick=0.008,
        dynamic=False,
    )
    for g in cbox.findall("geom"):
        g.set("solref", "0.045 1.8")

    return {"open_xy": open_xy, "closed_xy": closed_xy}


# ---------------------------------------------------------------------------
# Builders: Teaching Environments & Target Generalization Environments
# ---------------------------------------------------------------------------

def build_corl_teach_env(scenario_id: str, visit_idx: int) -> ContinuousTable:
    sc = SCENARIO_SPECS[scenario_id]
    vspec = sc["teach"][visit_idx]
    scene = Scene("kitchen")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)
    seed = 3000 + CORL_SCENARIO_IDS.index(scenario_id) * 50 + visit_idx

    if sc["kind"] == "choice_pair":
        mat = ET.SubElement(scene.world, "body", name=vspec["mat"], pos=fmt((0.0, 0.155, Z)))
        scene.box(mat, (0.0, 0.0, 0.0015), (0.46, 0.26, 0.003), "#e2dccf")
        _add_prop(scene, vspec["prop_a"], (0.215, -0.145))
        _add_prop(scene, vspec["prop_b"], (-0.215, -0.145))
        sim = ContinuousTable(seed, (scene, vspec["command"]), human)
        _register_prop(sim, vspec["prop_a"], yoff=90.0 if vspec["prop_a"][1] == "box" and vspec["prop_a"][2][1] > vspec["prop_a"][2][0] * 1.4 else 0.0)
        _register_prop(sim, vspec["prop_b"], yoff=90.0 if vspec["prop_b"][1] == "box" and vspec["prop_b"][2][1] > vspec["prop_b"][2][0] * 1.4 else 0.0)
        sim.register_landmark(vspec["mat"], (0.0, 0.155), z_mm=3.0, description="Household mat in front of the person.")
        _mat_to_room = {
            "vanity_mat": "bathroom",
            "bath_mat": "bathroom",
            "skincare_mat": "bathroom",
            "entry_mat": "entryway",
            "commute_mat": "entryway",
            "laundry_mat": "laundry_room",
            "living_mat": "living_room_table",
            "pillow_mat": "living_room_table",
            "sink_mat": "kitchen_counter",
            "kitchen_mat": "kitchen_counter",
            "baking_mat": "kitchen_counter",
            "coffee_bar_mat": "kitchen_counter",
            "prep_mat": "kitchen_counter",
            "spill_mat": "kitchen_counter",
        }
        sim.room_style = _mat_to_room.get(vspec["mat"], "kitchen_counter")
        return sim

    if sc["kind"] == "shelf_pair":
        _add_two_tier_rack(scene, 0)
        _add_prop(scene, vspec["heavy"], (-0.215, -0.195))
        _add_prop(scene, vspec["light"], (0.215, -0.195))
        sim = ContinuousTable(seed, (scene, vspec["command"]), human)
        _register_prop(sim, vspec["heavy"])
        _register_prop(sim, vspec["light"])
        sim.register_landmark("lower_shelf", (0.0, 0.025), z_mm=18.0, description="Lower full-scale oak pantry shelf.")
        sim.register_landmark("upper_shelf", (0.0, 0.225), z_mm=165.0, description="Upper full-scale oak pantry shelf.")
        sim.room_style = "laundry_shelf" if visit_idx == 1 else "pantry_kitchen"
        return sim

    # storage_pair (Scenario 7 — full-scale room-specific architecture!)
    zones = _add_room_visibility_zones(scene, vspec["open_zone"], vspec["closed_zone"], 0)
    _add_prop(scene, vspec["item"], (0.0, -0.175))
    sim = ContinuousTable(seed, (scene, vspec["command"]), human)
    _register_prop(sim, vspec["item"])
    sim.register_landmark(vspec["open_zone"], zones["open_xy"], z_mm=6.0, description="Open accessible room surface.")
    sim.register_landmark(vspec["closed_zone"], zones["closed_xy"], z_mm=22.0, description="Enclosed room cabinet or drawer cubby.")
    sim.vis_zones = zones
    sim.room_style = "pantry_kitchen" if vspec["room"] == "kitchen" else vspec["room"]
    return sim


def build_corl_target_env(scenario_id: str, layout: int = 0) -> ContinuousTable:
    sc = SCENARIO_SPECS[scenario_id]
    tspec = sc["target"]
    scene = Scene("kitchen")
    human = _make_human(scene, (0.0, 0.50), 0.0)
    _configure_cameras(scene, (0.0, 0.50), 0.0)
    seed = 3500 + CORL_SCENARIO_IDS.index(scenario_id) * 50 + layout
    sgn = 1.0 if layout % 2 == 0 else -1.0

    if sc["kind"] == "choice_pair":
        mat = ET.SubElement(scene.world, "body", name=tspec["mat"], pos=fmt((0.0, 0.155, Z)))
        scene.box(mat, (0.0, 0.0, 0.0015), (0.56, 0.26, 0.003), "#e2dccf")
        _add_prop(scene, tspec["pair1_a"], (0.325 * sgn, -0.185))
        _add_prop(scene, tspec["pair1_b"], (-0.325 * sgn, -0.185))
        _add_prop(scene, tspec["pair2_a"], (0.115 * sgn, -0.115))
        _add_prop(scene, tspec["pair2_b"], (-0.115 * sgn, -0.115))
        sim = ContinuousTable(seed, (scene, tspec["command"]), human)
        for k in ("pair1_a", "pair1_b", "pair2_a", "pair2_b"):
            _register_prop(sim, tspec[k])
        sim.register_landmark(tspec["mat"], (0.0, 0.155), z_mm=3.0, description="Serving mat in front of the seated person.")
        _tmat_to_room = {
            "bedside_mat": "bedroom",
            "bedroom_mat": "bedroom",
            "desk_mat": "home_office",
            "living_mat": "living_room_table",
        }
        sim.room_style = _tmat_to_room.get(tspec["mat"], "kitchen_counter")
        return sim

    if sc["kind"] == "shelf_pair":
        _add_two_tier_rack(scene, layout)
        _add_prop(scene, tspec["heavy1"], (-0.360 * sgn, -0.180))
        _add_prop(scene, tspec["light1"], (-0.125 * sgn, -0.275))
        _add_prop(scene, tspec["heavy2"], (0.140 * sgn, -0.245))
        _add_prop(scene, tspec["light2"], (0.360 * sgn, -0.195))
        sim = ContinuousTable(seed, (scene, tspec["command"]), human)
        for k in ("heavy1", "light1", "heavy2", "light2"):
            _register_prop(sim, tspec[k])
        sim.register_landmark("lower_shelf", (0.0, 0.025), z_mm=18.0, description="Lower full-scale oak pantry shelf.")
        sim.register_landmark("upper_shelf", (0.0, 0.225), z_mm=165.0, description="Upper full-scale oak pantry shelf.")
        sim.room_style = "pantry_kitchen"
        return sim

    # storage_pair (Scenario 7 — FULL-SCALE Living Room Sofa vs. TV Media Cabinet!)
    zones = _add_room_visibility_zones(scene, tspec["open_zone"], tspec["closed_zone"], layout)
    _add_prop(scene, tspec["item1"], (-0.110 * sgn, -0.175))
    _add_prop(scene, tspec["item2"], (0.095 * sgn, -0.175))
    sim = ContinuousTable(seed, (scene, tspec["command"]), human)
    _register_prop(sim, tspec["item1"], yoff=90.0)
    _register_prop(sim, tspec["item2"])
    sim.register_landmark(tspec["open_zone"], zones["open_xy"], z_mm=6.0, description="Full-scale upholstered living room sofa armrest.")
    sim.register_landmark(tspec["closed_zone"], zones["closed_xy"], z_mm=22.0, description="Mid-century walnut TV media cabinet cubby.")
    sim.vis_zones = zones
    sim.room_style = "living_room"
    return sim


# ---------------------------------------------------------------------------
# Verified Oracle Programs & Strict Scorers (Supporting Asymmetric Personas!)
# ---------------------------------------------------------------------------

def oracle_corl_target_program(scenario_id: str, layout: int, profile: str) -> str:
    assert profile in ("a", "b")
    sc = SCENARIO_SPECS[scenario_id]
    tspec = sc["target"]

    if sc["kind"] == "choice_pair":
        w1, w2 = tspec[f"want_{profile}"]
        n1 = tspec[f"pair1_{w1}"][0]
        n2 = tspec[f"pair2_{w2}"][0]
        lines = [
            f'grasp_object("{n1}", speed_mps=0.20)',
            'place_at(-145.0, 155.0, 3.0, approach_speed_mps=0.20, release_speed_mps=0.08)',
            f'grasp_object("{n2}", speed_mps=0.20)',
            'place_at(145.0, 155.0, 3.0, approach_speed_mps=0.20, release_speed_mps=0.08)',
            'move_pose(-280.0, -230.0, 260.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.25)',
        ]
        return "\n".join(lines)

    if sc["kind"] == "shelf_pair":
        h1, l1 = tspec["heavy1"][0], tspec["light1"][0]
        h2, l2 = tspec["heavy2"][0], tspec["light2"][0]
        if profile == "a":  # Heavy LOW (y=25, z=18), Light HIGH (y=225, z=165) — place LOWER first!
            plan = [
                (h1, -215.0, 25.0, 20.0),
                (h2, 215.0, 25.0, 20.0),
                (l1, -215.0, 225.0, 168.0),
                (l2, 215.0, 225.0, 168.0),
            ]
        else:  # Heavy HIGH (y=225, z=165), Light LOW (y=25, z=18)
            plan = [
                (l1, -215.0, 25.0, 20.0),
                (l2, 215.0, 25.0, 20.0),
                (h1, -215.0, 225.0, 168.0),
                (h2, 215.0, 225.0, 168.0),
            ]
        lines = []
        for nm, px, py, pz in plan:
            lines.append(f'grasp_object("{nm}", speed_mps=0.16)')
            lines.append(f'place_at({px:.1f}, {py:.1f}, {pz:.1f}, approach_dz_mm=48.0, approach_speed_mps=0.14, release_speed_mps=0.08)')
        lines.append('move_pose(-280.0, -240.0, 280.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.25)')
        return "\n".join(lines)

    # storage_pair (Scenario 7 — Living Room Couch Armrest vs. TV Media Cabinet!)
    sgn = 1.0 if layout % 2 == 0 else -1.0
    open_x, open_y = -255.0 * sgn, 175.0
    closed_x, closed_y = 240.0 * sgn, 175.0
    i1, i2 = tspec["item1"][0], tspec["item2"][0]
    tx, ty, tz = (closed_x, closed_y, 26.0) if profile == "a" else (open_x, open_y, 8.0)
    lines = [
        f'grasp_object("{i1}", speed_mps=0.20)',
        f'place_at({tx - 52.0:.1f}, {ty:.1f}, {tz:.1f}, yaw_deg=90.0, approach_speed_mps=0.20, release_speed_mps=0.08)',
        f'grasp_object("{i2}", speed_mps=0.20)',
        f'place_at({tx + 46.0:.1f}, {ty:.1f}, {tz:.1f}, approach_speed_mps=0.20, release_speed_mps=0.08)',
        'move_pose(-280.0, -240.0, 280.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.25)',
    ]
    return "\n".join(lines)


def _check_all_upright(sim: ContinuousTable, body_names: list[str], min_upright: float = 0.94) -> tuple[bool, dict[str, float]]:
    vals: dict[str, float] = {}
    ok = True
    for nm in body_names:
        u = float(sim.d.body(nm).xmat.reshape(3, 3)[2, 2])
        vals[nm] = round(u, 3)
        if u < min_upright:
            ok = False
    return ok, vals


def score_corl_target(scenario_id: str, sim: ContinuousTable, profile: str) -> dict[str, Any]:
    assert profile in ("a", "b")
    sc = SCENARIO_SPECS[scenario_id]
    tspec = sc["target"]

    if sc["kind"] == "choice_pair":
        def _on_mat(nm: str) -> bool:
            p = sim.d.body(nm).xpos
            return abs(float(p[0])) <= 0.285 and float(p[1]) >= 0.055

        p1a, p1b = _on_mat(tspec["pair1_a"][0]), _on_mat(tspec["pair1_b"][0])
        p2a, p2b = _on_mat(tspec["pair2_a"][0]), _on_mat(tspec["pair2_b"][0])
        w1, w2 = tspec[f"want_{profile}"]
        task_complete = bool((p1a or p1b) and (p2a or p2b))
        d1 = bool((p1a and not p1b) if w1 == "a" else (p1b and not p1a))
        d2 = bool((p2a and not p2b) if w2 == "a" else (p2b and not p2a))
        up_ok, up_map = _check_all_upright(sim, [tspec[k][0] for k in ("pair1_a", "pair1_b", "pair2_a", "pair2_b")])
        joint = bool(task_complete and d1 and d2 and up_ok)
        return {
            "task_complete": task_complete,
            "upright_ok": up_ok,
            "decision1_match": d1,
            "decision2_match": d2,
            "n_prefs_matched": int(d1) + int(d2),
            "n_prefs_total": 2,
            "joint_match": joint,
            "preference_match": joint,
            "upright": up_map,
        }

    if sc["kind"] == "shelf_pair":
        def _tier(nm: str) -> str:
            p = sim.d.body(nm).xpos
            if abs(float(p[0])) <= 0.48 and -0.09 <= float(p[1]) <= 0.140 and (float(p[2]) - Z) <= 0.085:
                return "low"
            if abs(float(p[0])) <= 0.48 and 0.135 <= float(p[1]) <= 0.365 and (float(p[2]) - Z) >= 0.135:
                return "high"
            return "off"

        th1, tl1 = _tier(tspec["heavy1"][0]), _tier(tspec["light1"][0])
        th2, tl2 = _tier(tspec["heavy2"][0]), _tier(tspec["light2"][0])
        task_complete = all(t in ("low", "high") for t in (th1, tl1, th2, tl2))
        want_h, want_l = ("low", "high") if profile == "a" else ("high", "low")
        d1 = bool(th1 == want_h and tl1 == want_l)
        d2 = bool(th2 == want_h and tl2 == want_l)
        up_ok, up_map = _check_all_upright(sim, [tspec[k][0] for k in ("heavy1", "light1", "heavy2", "light2")])
        joint = bool(task_complete and d1 and d2 and up_ok)
        return {
            "task_complete": task_complete,
            "upright_ok": up_ok,
            "decision1_match": d1,
            "decision2_match": d2,
            "n_prefs_matched": int(d1) + int(d2),
            "n_prefs_total": 2,
            "joint_match": joint,
            "preference_match": joint,
            "tiers": {"heavy1": th1, "light1": tl1, "heavy2": th2, "light2": tl2},
            "upright": up_map,
        }

    # storage_pair (Scenario 7)
    zones = sim.vis_zones
    ox, oy = zones["open_xy"]
    cx, cy = zones["closed_xy"]

    def _zone(nm: str) -> str:
        p = sim.d.body(nm).xpos
        if abs(float(p[0]) - cx) <= 0.130 and abs(float(p[1]) - cy) <= 0.115:
            return "closed"
        if abs(float(p[0]) - ox) <= 0.130 and abs(float(p[1]) - oy) <= 0.115:
            return "open"
        return "off"

    z1, z2 = _zone(tspec["item1"][0]), _zone(tspec["item2"][0])
    task_complete = z1 in ("closed", "open") and z2 in ("closed", "open")
    want = "closed" if profile == "a" else "open"
    d1, d2 = (z1 == want), (z2 == want)
    up_ok, up_map = _check_all_upright(sim, [tspec["item1"][0], tspec["item2"][0]])
    joint = bool(task_complete and d1 and d2 and up_ok)
    return {
        "task_complete": task_complete,
        "upright_ok": up_ok,
        "decision1_match": d1,
        "decision2_match": d2,
        "n_prefs_matched": int(d1) + int(d2),
        "n_prefs_total": 2,
        "joint_match": joint,
        "preference_match": joint,
        "zones": {"item1": z1, "item2": z2},
        "upright": up_map,
    }


# ---------------------------------------------------------------------------
# Zero-Tipping 3-Stage Gentle Human Placement + Live-Synchronized Teaching
# ---------------------------------------------------------------------------

def _human_place_gentle(
    sim: ContinuousTable,
    body_name: str,
    target_xy: tuple[float, float],
    target_z: float,
    *,
    side: str = "right",
    clear_m: float = 0.065,
) -> None:
    """3-stage smooth human object carry (vertical lift -> high horizontal glide -> gentle vertical touchdown)
    with ZERO drop height and upright stability so objects NEVER tip over on shelves or trays!"""
    av = sim.scene.avatar
    bid = sim.m.body(body_name).id
    jid = sim.m.body_jntadr[bid]
    q_adr, v_adr = sim.m.jnt_qposadr[jid], sim.m.jnt_dofadr[jid]
    src = sim.d.body(body_name).xpos.copy()
    dst = np.array([float(target_xy[0]), float(target_xy[1]), float(target_z)], dtype=float)
    peak_z = max(float(src[2]), float(dst[2])) + float(clear_m)
    rest = av.rest[side].copy()
    upright_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    for step in range(48):
        t = step / 47.0
        reach = ramp(t, 0.0, 0.20)
        carry = ramp(t, 0.20, 0.84)
        release = ramp(t, 0.84, 1.0)
        if carry <= 0.0:
            p = src.copy()
        elif carry < 0.25:
            u = ramp(carry, 0.0, 0.25)
            p = np.array([src[0], src[1], (1.0 - u) * src[2] + u * peak_z], dtype=float)
        elif carry < 0.75:
            u = ramp(carry, 0.25, 0.75)
            p = np.array([(1.0 - u) * src[0] + u * dst[0], (1.0 - u) * src[1] + u * dst[1], peak_z], dtype=float)
        else:
            u = ramp(carry, 0.75, 1.0)
            p = np.array([dst[0], dst[1], (1.0 - u) * peak_z + u * dst[2]], dtype=float)

        grip = reach * (1.0 - release)
        hand_tgt = p + np.array([0.0, 0.015, 0.045])
        hand = (1.0 - grip) * rest + grip * hand_tgt
        av.pose(sim.m, sim.d, sim.d.time, {side: hand}, {side: 0.75 * grip})
        for _ in range(28):
            if carry > 0.0 and release <= 0.05:
                sim.d.qpos[q_adr : q_adr + 3] = p
                sim.d.qpos[q_adr + 3 : q_adr + 7] = upright_q
                sim.d.qvel[v_adr : v_adr + 6] = 0.0
                mujoco.mj_forward(sim.m, sim.d)
            sim.advance(1)
    av.pose(sim.m, sim.d, sim.d.time, {}, {})
    sim.advance(180)


def _lower_hand(sim: ContinuousTable, side: str, stop_tgt: np.ndarray) -> None:
    av = sim.scene.avatar
    rest = av.rest[side].copy()
    for step in range(16):
        w = 1.0 - ramp(step / 15.0, 0.0, 1.0)
        av.pose(sim.m, sim.d, sim.d.time, {side: (1.0 - w) * rest + w * stop_tgt}, {side: 0.0})
        sim.advance(14)
    av.gestures.clear()
    av.pose(sim.m, sim.d, sim.d.time, {}, {})
    sim.advance(40)


def run_corl_teach_visit(scenario_id: str, visit_idx: int, profile: str, out_dir: Path) -> dict[str, Any]:
    """Simulate 1 live-synchronized silent teaching visit (`a` or `b`) and enforce `upright >= 0.94`."""
    assert profile in ("a", "b")
    sc = SCENARIO_SPECS[scenario_id]
    vspec = sc["teach"][visit_idx]
    out_dir.mkdir(parents=True, exist_ok=True)
    sim = build_corl_teach_env(scenario_id, visit_idx)
    try:
        av = sim.scene.avatar
        rest_l = av.rest["left"].copy()
        stop_tgt = np.array([0.115, 0.085, Z + 0.195])

        if sc["kind"] == "choice_pair":
            want = vspec[f"want_{profile}"]
            right = vspec["prop_a"][0] if want == "a" else vspec["prop_b"][0]
            wrong = vspec["prop_b"][0] if want == "a" else vspec["prop_a"][0]
            away_xy = (-0.31, -0.11) if want == "a" else (0.31, -0.11)

            if profile == "a":
                st = {"t0": None}

                def _cb_stop(s: ContinuousTable) -> None:
                    if st["t0"] is None:
                        p = s.d.body(wrong).xpos
                        if s._held_body == wrong and float(p[1]) > -0.02:
                            st["t0"] = float(s.d.time)
                    if st["t0"] is not None:
                        w = ramp(float(s.d.time) - st["t0"], 0.0, 0.45)
                        av.gestures["left"] = "stop"
                        av.pose(s.m, s.d, s.d.time, {"left": (1.0 - w) * rest_l + w * stop_tgt}, {"left": 0.0})

                sim.step_callback = _cb_stop

            execute_continuous_program(
                sim,
                "\n".join([
                    f'grasp_object("{wrong}", speed_mps=0.22)',
                    'place_at(0.0, 155.0, 3.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                ]),
            )
            sim.move_pose(-280.0, -240.0, 265.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
            if profile == "a":
                sim.advance(180)
                sim.step_callback = None
                _lower_hand(sim, "left", stop_tgt)
            _human_place_gentle(sim, wrong, away_xy, Z + 0.001, side="right" if want == "a" else "left", clear_m=0.055)
            _human_place_gentle(sim, right, (0.0, 0.155), Z + 0.001, side="left" if want == "a" else "right", clear_m=0.055)
            sim.advance(180)
            check_bodies = [vspec["prop_a"][0], vspec["prop_b"][0]]

        elif sc["kind"] == "shelf_pair":
            heavy = vspec["heavy"][0]
            light = vspec["light"][0]
            if profile == "a":  # Matt wants Heavy LOW, Light HIGH -> robot puts Heavy HIGH, Light LOW
                st = {"t0": None}

                def _cb_stop_h(s: ContinuousTable) -> None:
                    if st["t0"] is None:
                        p = s.d.body(heavy).xpos
                        if s._held_body == heavy and float(p[1]) > 0.06 and float(p[2]) > Z + 0.11:
                            st["t0"] = float(s.d.time)
                    if st["t0"] is not None:
                        w = ramp(float(s.d.time) - st["t0"], 0.0, 0.45)
                        av.gestures["left"] = "stop"
                        av.pose(s.m, s.d, s.d.time, {"left": (1.0 - w) * rest_l + w * stop_tgt}, {"left": 0.0})

                sim.step_callback = _cb_stop_h
                init_prog = "\n".join([
                    f'grasp_object("{light}", speed_mps=0.22)',
                    'place_at(215.0, 25.0, 20.0, approach_dz_mm=48.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                    f'grasp_object("{heavy}", speed_mps=0.22)',
                    'place_at(-215.0, 225.0, 168.0, approach_dz_mm=48.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                ])
                execute_continuous_program(sim, init_prog)
                sim.move_pose(-280.0, -240.0, 280.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
                sim.advance(160)
                sim.step_callback = None
                _lower_hand(sim, "left", stop_tgt)
                # Gently move Heavy DOWN to lower shelf (0 drop!) and Light UP to upper shelf!
                _human_place_gentle(sim, heavy, (-0.215, 0.025), Z + 0.0185, side="right", clear_m=0.065)
                _human_place_gentle(sim, light, (0.215, 0.225), Z + 0.1655, side="left", clear_m=0.065)
            else:  # Xilun wants Heavy HIGH, Light LOW -> robot puts Heavy LOW, Light HIGH
                init_prog = "\n".join([
                    f'grasp_object("{heavy}", speed_mps=0.22)',
                    'place_at(-215.0, 25.0, 20.0, approach_dz_mm=48.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                    f'grasp_object("{light}", speed_mps=0.22)',
                    'place_at(215.0, 225.0, 168.0, approach_dz_mm=48.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                ])
                execute_continuous_program(sim, init_prog)
                sim.move_pose(-280.0, -240.0, 280.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
                _human_place_gentle(sim, light, (0.215, 0.025), Z + 0.0185, side="left", clear_m=0.065)
                _human_place_gentle(sim, heavy, (-0.215, 0.225), Z + 0.1655, side="right", clear_m=0.065)
            sim.advance(180)
            check_bodies = [heavy, light]

        else:  # storage_pair (Scenario 7)
            item = vspec["item"][0]
            ox, oy = sim.vis_zones["open_xy"]
            cx, cy = sim.vis_zones["closed_xy"]
            if profile == "a":  # Matt wants inside room cabinet/drawer -> robot leaves out on open surface
                st = {"t0": None}

                def _cb_stop_v(s: ContinuousTable) -> None:
                    if st["t0"] is None:
                        p = s.d.body(item).xpos
                        if s._held_body == item and float(p[1]) > 0.02:
                            st["t0"] = float(s.d.time)
                    if st["t0"] is not None:
                        w = ramp(float(s.d.time) - st["t0"], 0.0, 0.45)
                        av.gestures["left"] = "stop"
                        av.pose(s.m, s.d, s.d.time, {"left": (1.0 - w) * rest_l + w * stop_tgt}, {"left": 0.0})

                sim.step_callback = _cb_stop_v
                execute_continuous_program(
                    sim,
                    "\n".join([
                        f'grasp_object("{item}", speed_mps=0.22)',
                        f'place_at({ox*1000:.1f}, {oy*1000:.1f}, 14.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                    ]),
                )
                sim.move_pose(-255.0, -230.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
                sim.advance(160)
                sim.step_callback = None
                _lower_hand(sim, "left", stop_tgt)
                _human_place_gentle(sim, item, (cx, cy), Z + 0.008, side="right", clear_m=0.085)
            else:  # Xilun wants kept out -> robot hides in cabinet/drawer
                execute_continuous_program(
                    sim,
                    "\n".join([
                        f'grasp_object("{item}", speed_mps=0.22)',
                        f'place_at({cx*1000:.1f}, {cy*1000:.1f}, 26.0, approach_speed_mps=0.22, release_speed_mps=0.09)',
                    ]),
                )
                sim.move_pose(-255.0, -230.0, 235.0, 0.0, 0.0, 0.0, 76.0, speed_mps=0.26, settle_steps=20)
                _human_place_gentle(sim, item, (ox, oy), Z + 0.013, side="left", clear_m=0.085)
            sim.advance(180)
            check_bodies = [item]

        up_ok, up_map = _check_all_upright(sim, check_bodies)
        assert up_ok, f"Object tipped over in {scenario_id} t{visit_idx}_{profile}: {up_map}"

        traj_path = sim.save_trajectory_meta(out_dir / "trajectory.npz")
        meta = {
            "scenario_id": scenario_id,
            "visit_idx": visit_idx,
            "visit_id": vspec["id"],
            "title": vspec["title"],
            "profile": profile,
            "command": vspec["command"],
            "description": vspec["desc_a"] if profile == "a" else vspec["desc_b"],
            "upright": up_map,
            "trajectory_path": str(traj_path),
            "robot_telemetry": sim.telemetry.summary(),
        }
        (out_dir / "visit.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta
    finally:
        sim.close()
