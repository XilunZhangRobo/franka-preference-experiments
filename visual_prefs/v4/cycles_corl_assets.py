"""Bespoke Blender 4.3 Cycles PBR Sculpted Assets (v2 High-Realism Edition)
for CoRL 2027 Personalization Scenarios 2–7.

Design principles (per Matt & Xilun's v2 audit):
  - ZERO fake weight stickers ("3.2 KG", "110 G") — weight is visually self-evident from real-world material & form.
  - ZERO artificial labels slapped onto organically unlabeled household items (slippers, pastry brushes, cast-iron pot,
    hardcover books, empty box, fleece roll, wool balls, soap bar, beeswax candle, trigger carafe, vacuum flask,
    magnetic flip box, Lock&Lock 4-clasp box, sponge cloth, paper towels, steel tumbler, mesh tea infuser, remote,
    headphones, sunglasses, paprika jar, serum dropper).
  - Real grocery/retail product labels ONLY on packaged items that naturally have labels in real homes.
  - Completely decorrelated colors across S3 pairs (zero color-shortcutting).
  - Four distinct room-authentic household furniture vignettes in S7 (Kitchen Counter & Spice Cabinet, Entryway Lamp &
    Drawer, Bathroom Porcelain Sink & Vanity Cabinet, Living Room Upholstered Couch Armrest & Mid-Century TV Cabinet).
"""

from __future__ import annotations

import math
from typing import Any

import bpy

from visual_prefs.v4.cycles_dairy_assets import (
    _curved_label_wrap,
    _label_plate,
    _make_label_png,
    _make_lid_png,
    _mat_label,
    _top_disc_label,
)

CAM_AZ = -math.pi * 0.36

# Realistic retail labels ONLY for packaged household products that organically carry product text!
RETAIL_LABEL_SPECS: dict[str, tuple[str, str, str, str, str, str]] = {
    # S2 packaged bottles/boxes/jars
    "lemon_dish_soap": ("LEMON", "DISH SOAP", "#fffde8", "#6d9926", "#2d4a08", "#e8c41c"),
    "castile_dish_soap": ("PURE", "CASTILE", "#fbf7ed", "#8a6838", "#3b280e", "#c29d61"),
    "lavender_dryer_sheets": ("LAVENDER", "DRYER SHEETS", "#f8f2ff", "#6f4b9c", "#3a1e5e", "#b58ce6"),
    "eucalyptus_hand_soap": ("EUCALYPTUS", "HAND SOAP", "#edfbf8", "#267367", "#114039", "#52b3a3"),
    "cedar_scented_candle": ("CEDAR", "VANILLA", "#eff7f1", "#2c593c", "#14301e", "#c9a55b"),
    "rose_hand_cream": ("ROSE", "HAND CREAM", "#fff2f6", "#b84f6e", "#631930", "#e68aa4"),
    "plain_shea_ointment": ("PURE SHEA", "UNSCENTED", "#ffffff", "#596573", "#1e2630", "#9ba7b5"),
    # S3 subtle fabric retail belly-bands / corner woven tags (NO weights, decorrelated!)
    "merino_wool_throw": ("100% MERINO", "WOOL", "#f8f4eb", "#3b352c", "#26211a", "#c9b99b"),
    "acrylic_knit_throw": ("100% ACRYLIC", "SYNTHETIC", "#f8f4eb", "#3b352c", "#26211a", "#c9b99b"),
    "mulberry_silk_mask": ("100% SILK", "MULBERRY", "#faf7f2", "#3b352c", "#26211a", "#c9b99b"),
    "polyester_sleep_mask": ("100% POLY", "SATIN", "#faf7f2", "#3b352c", "#26211a", "#c9b99b"),
    # S4 packaged pantry/laundry items (ZERO weight numbers!)
    "glass_broth_jug": ("BONE", "BROTH", "#fff8ea", "#8c4a18", "#3d1e06", "#d99b38"),
    "cracker_box": ("SEA SALT", "CRACKERS", "#fff9e6", "#c48418", "#573602", "#f0b941"),
    "detergent_jug": ("LIQUID", "DETERGENT", "#eef6ff", "#1a5ba8", "#0d3263", "#e85d22"),
    # S6 retail battery/tea/cotton packs
    "disposable_cotton_pads": ("COTTON", "PADS · 30CT", "#f2f8ff", "#3a82c4", "#173c63", "#8ec0eb"),
    "alkaline_aa_pack": ("ALKALINE", "AA 4-PACK", "#1b1d21", "#c9742a", "#fff7eb", "#e39844"),
    "paper_tea_pouches": ("EARL GREY", "TEA BAGS", "#fcf5e3", "#8c5723", "#40250a", "#d9b477"),
}


def _lbl_mat(name: str) -> bpy.types.Material:
    l1, l2, bg, band, fg, acc = RETAIL_LABEL_SPECS[name]
    png = _make_label_png(f"corl_v2_{name}", l1, l2, bg=bg, band=band, fg=fg, accent=acc)
    return _mat_label(f"mat_corl_v2_{name}", png, rough=0.34, coat=0.18)


def _lid_mat(name: str) -> bpy.types.Material:
    l1, l2, bg, band, fg, _acc = RETAIL_LABEL_SPECS[name]
    png = _make_lid_png(f"corl_v2_{name}_lid", l1, l2, bg=bg, ring=band, fg=fg)
    return _mat_label(f"mat_corl_v2_{name}_lid", png, rough=0.32, coat=0.18)


def _mat_emissive(name: str, hex_col: str, strength: float = 2.8) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    r, g, b = int(hex_col[1:3], 16) / 255.0, int(hex_col[3:5], 16) / 255.0, int(hex_col[5:7], 16) / 255.0
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
    bsdf.inputs["Emission Color"].default_value = (r, g, b, 1.0)
    bsdf.inputs["Emission Strength"].default_value = strength
    return mat


def _mat_fabric(name: str, hex_col: str, rough: float = 0.88, sheen: float = 0.65) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    r, g, b = int(hex_col[1:3], 16) / 255.0, int(hex_col[3:5], 16) / 255.0, int(hex_col[5:7], 16) / 255.0
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = sheen
    return mat


# True-to-life adult human scale multipliers applied cleanly via an intermediate child empty
# anchored at z=0 so EVERY household item matches Matt's 1.75m height, 20cm hands & 27cm foot!
TRUE_LIFE_SCALE: dict[str, tuple[float, float, float]] = {
    # S2 Fragrance-Free
    "lemon_dish_soap": (1.65, 1.65, 1.78),
    "castile_dish_soap": (1.65, 1.65, 1.78),
    "eucalyptus_hand_soap": (1.65, 1.65, 1.68),
    "wool_dryer_balls": (2.35, 2.35, 2.35),
    "lavender_dryer_sheets": (2.40, 2.15, 2.00),
    "glycerin_bar_soap": (1.95, 1.95, 1.95),
    "plain_beeswax_candle": (1.65, 1.65, 1.65),
    "cedar_scented_candle": (1.65, 1.65, 1.65),
    "rose_hand_cream": (1.68, 1.68, 1.68),
    "plain_shea_ointment": (1.68, 1.68, 1.68),
    # S3 Material Origin (TRUE ADULT HUMAN SCALE!)
    "down_pillow": (4.20, 3.80, 2.35),          # ~29 x 22 x 9.5 cm plump stitched pillow!
    "microfiber_pillow": (4.20, 3.80, 2.35),    # ~29 x 22 x 9.5 cm ergonomic wave pillow!
    "suede_leather_slippers": (1.0, 1.0, 1.0),  # Sculpted natively at 25 cm true adult size below!
    "eva_foam_slippers": (1.0, 1.0, 1.0),       # Sculpted natively at 25 cm true adult size below!
    "boar_pastry_brush": (2.45, 2.45, 2.10),    # ~24 cm real wooden basting brush!
    "silicone_pastry_brush": (2.45, 2.45, 2.10),# ~24 cm real crimson silicone basting brush!
    "merino_wool_throw": (2.85, 2.85, 2.15),    # ~19 x 16 x 9.5 cm thick folded wool throw!
    "acrylic_knit_throw": (2.85, 2.85, 2.15),   # ~19 x 16 x 9.5 cm thick folded acrylic throw!
    "mulberry_silk_mask": (2.55, 2.40, 2.10),   # ~19 cm real adult face sleep mask!
    "polyester_sleep_mask": (2.55, 2.40, 2.10), # ~19 cm real adult face sleep mask!
    # S4 Heavy vs. Light (BIG UNMISTAKABLY HEAVY 5.5-QT DUTCH OVEN & REAL-SIZE HOUSEHOLD ITEMS!)
    "cast_iron_pot": (1.58, 1.58, 1.48),        # ~24 cm dia (28 cm w/ handles!) heavy Le Creuset!
    "printer_paper_ream": (1.58, 1.58, 1.50),   # ~21.5 x 17.5 x 13 cm thick hardcover book stack!
    "empty_mailer_box": (1.72, 1.72, 1.65),     # ~21 x 17.5 x 13 cm open hollow shipping box!
    "light_fleece_roll": (1.55, 1.55, 1.68),    # ~14 cm dia x 18 cm tall rolled fleece!
    "glass_broth_jug": (1.42, 1.42, 1.45),      # ~16.5 cm dia x 22.5 cm tall 1-gallon glass jug!
    "cracker_box": (1.55, 1.60, 1.55),          # ~15.5 x 8 x 21 cm tall family cracker box!
    "detergent_jug": (1.52, 1.52, 1.50),        # ~18 x 13.5 x 23.5 cm family laundry detergent jug!
    "paper_towel_roll": (1.35, 1.35, 1.72),     # ~12.5 cm dia x 25.5 cm tall real paper towel roll!
    "shampoo_pack": (1.42, 1.42, 1.42),         # ~17 cm dia x 18.5 cm tall heavy stoneware crock!
    "tissue_box": (1.85, 1.40, 1.45),           # ~21.5 x 13.5 x 11 cm full-size Kleenex box!
    # S5 Asymmetric Easy-Open vs. Clear
    "pump_lotion": (1.75, 1.75, 1.80),          # ~20.5 cm tall full-size ceramic lotion pump!
    "twist_cap_lotion": (1.75, 1.75, 1.80),     # ~19.5 cm tall clear glass screw bottle!
    "pop_button_canister": (2.05, 2.05, 1.95),  # ~11 x 11 x 18 cm real OXO POP coffee canister!
    "wire_clasp_jar": (1.95, 1.95, 2.00),       # ~11 cm dia x 16.5 cm Kilner bail-wire jar!
    "gravity_flip_cruet": (1.75, 1.75, 1.98),   # ~22 cm tall olive oil gravity-flip cruet!
    "screw_cap_oil": (1.75, 1.75, 1.98),        # ~22 cm tall clear glass olive oil bottle!
    "trigger_carafe": (1.85, 1.85, 1.95),       # ~20 cm tall clear glass trigger water carafe!
    "screw_top_flask": (1.75, 1.75, 1.95),      # ~22 cm tall matte charcoal HydroFlask!
    "magnetic_flip_box": (2.35, 2.25, 2.05),    # ~15 x 13 x 9 cm walnut magnetic keepsake box!
    "clasp_latch_box": (2.35, 2.25, 2.05),      # ~15 x 13 x 8.5 cm clear Lock&Lock 4-clasp box!
    # S6 Asymmetric Reusable vs. Compact
    "cellulose_sponge_cloth": (2.75, 2.65, 1.35), # ~15 x 13 x 2.2 cm flat Swedish sponge cloth!
    "paper_towels_pack": (2.35, 2.35, 2.75),      # ~12 cm dia x 24.5 cm tall bulky paper towel roll!
    "steel_travel_tumbler": (1.75, 1.75, 2.05),   # ~20.5 cm tall brushed steel Yeti tumbler!
    "paper_coffee_cup": (2.05, 2.05, 2.20),       # ~10.8 cm short compact 8oz espresso paper cup!
    "washable_bamboo_rounds": (1.95, 1.95, 2.15), # ~11.5 cm dia x 16 cm ceramic jar!
    "disposable_cotton_pads": (2.35, 2.25, 1.65), # ~11.5 x 10 x 3.6 cm slim travel cotton pad pack!
    "rechargeable_nimh_dock": (2.10, 2.05, 1.95), # ~14 x 12 x 11 cm bulky 4-bay AA charger dock!
    "alkaline_aa_pack": (1.90, 1.85, 1.65),       # ~8.8 x 7.0 x 2.5 cm slim copper-top AA 4-pack!
    "steel_mesh_infuser": (1.85, 1.85, 1.85),     # ~6.8 cm compact stainless steel mesh tea ball!
    "paper_tea_pouches": (2.05, 2.05, 2.05),      # ~11.5 x 10.5 x 16 cm tall Earl Grey tea box!
    # S7 Cross-Room Tidiness (slight bump to exact real-world size!)
    "spice_jar_set": (1.28, 1.28, 1.32),          # ~14.5 cm glass paprika spice jar!
    "keys_and_sunglasses": (1.25, 1.25, 1.25),    # ~16 cm wide adult sunglasses + brass keys!
    "skincare_serum": (1.28, 1.28, 1.30),         # ~14.5 cm amber glass dropper serum!
    "tv_remote": (1.20, 1.22, 1.20),              # ~19.8 cm real TV remote!
    "over_ear_headphones": (1.28, 1.28, 1.28),    # ~17.5 cm real over-ear wireless headphones!
}


def build_corl_prop(body_name: str, parent: bpy.types.Object, helpers: dict[str, Any]) -> bool:
    """Build photorealistic true-to-life adult human-scale Cycles PBR props for CoRL Scenarios 2–7."""
    _link = helpers["link"]
    _lathe = helpers["lathe"]
    _rbox = helpers["rbox"]
    mat_cer = helpers["mat_ceramic"]
    mat_met = helpers["mat_metal"]
    mat_gls = helpers["mat_glass"]
    mat_liq = helpers["mat_liquid"]
    mat_wd = helpers["mat_wood"]

    name = body_name
    # Attach intermediate `scale_root` empty anchored at z=0 so TRUE_LIFE_SCALE multiplies cleanly
    # while `parent.matrix_world` tracks rigid MuJoCo poses every frame!
    if name in TRUE_LIFE_SCALE and TRUE_LIFE_SCALE[name] != (1.0, 1.0, 1.0):
        sroot = bpy.data.objects.new(f"scale_{name}", None)
        bpy.context.collection.objects.link(sroot)
        sroot.parent = parent
        sroot.location = (0.0, 0.0, 0.0)
        sroot.scale = TRUE_LIFE_SCALE[name]
        parent = sroot

    # -----------------------------------------------------------------------
    # 1. Placemats, Two-Tier Rack, Context Anchors & S7 Room Vignettes
    # -----------------------------------------------------------------------
    if name in (
        "sink_mat", "laundry_mat", "vanity_mat", "bedside_mat",
        "pillow_mat", "entry_mat", "baking_mat", "bedroom_mat",
        "bath_mat", "coffee_bar_mat", "prep_mat", "desk_mat",
        "spill_mat", "commute_mat", "skincare_mat", "living_mat",
    ):
        is_target = name in ("bedside_mat", "bedroom_mat", "desk_mat", "living_mat")
        w = 0.562 if is_target else 0.462
        d = 0.262 if is_target else 0.262
        m_lin = mat_cer(f"{name}_linen", "#e3dccf", speckle_hex="#b8aa95", rough=0.84, coat=0.02)
        m_st = mat_cer(f"{name}_stitch", "#9c8a6e", rough=0.78, coat=0.02)
        _link(_rbox(f"{name}_body", (w, d, 0.003), (0, 0, 0.0015), 0.001), parent, m_lin)
        for tag, dims, pos in (
            ("n", (w - 0.024, 0.0020, 0.0034), (0, d / 2 - 0.012, 0.0017)),
            ("s", (w - 0.024, 0.0020, 0.0034), (0, -d / 2 + 0.012, 0.0017)),
            ("e", (0.0020, d - 0.024, 0.0034), (w / 2 - 0.012, 0, 0.0017)),
            ("w", (0.0020, d - 0.024, 0.0034), (-w / 2 + 0.012, 0, 0.0017)),
        ):
            _link(_rbox(f"{name}_hem_{tag}", dims, pos, 0.0004), parent, m_st)
        return True

    if name == "two_tier_rack":
        # FULL-SCALE 92 cm wide architectural oak & matte-steel 2-tier kitchen pantry shelving unit!
        m_oak = mat_wd("rack_walnut_wood", "#966b40", "#664523", rough=0.38)
        m_stl = mat_met("rack_matte_steel", "#1e2228", rough=0.40)
        _link(_rbox("rack_low_deck", (0.92, 0.215, 0.018), (0, -0.100, 0.009), 0.003), parent, m_oak)
        _link(_rbox("rack_hi_deck", (0.92, 0.215, 0.020), (0, 0.100, 0.155), 0.003), parent, m_oak)
        for sx in (-0.43, 0.0, 0.43):
            _link(_rbox(f"rack_leg_f_{sx:.2f}", (0.022, 0.022, 0.154), (sx, 0.012, 0.077), 0.003), parent, m_stl)
            _link(_rbox(f"rack_leg_b_{sx:.2f}", (0.022, 0.022, 0.154), (sx, 0.195, 0.077), 0.003), parent, m_stl)
        _link(_rbox("rack_back_bar", (0.86, 0.014, 0.026), (0, 0.195, 0.082), 0.002), parent, m_stl)
        return True

    # ---- S7 FULL-SCALE INTEGRATED ROOM ZONES (NO MINIATURE DOLLHOUSE FURNITURE!) ----

    # S7 Visit 1: Full-Scale Kitchen Induction Burner + 22cm Cast-Iron Skillet & White Shaker Spice Cabinet
    if name == "kitchen_prep_counter":
        m_glass = mat_cer("s7_ind_glass", "#14171c", rough=0.08, coat=0.95)
        m_glow = _mat_emissive("s7_ind_ring", "#ff5e14", strength=2.4)
        m_iron = mat_met("s7_skillet_iron", "#1c1f24", rough=0.52)
        m_herb = mat_cer("s7_skillet_herb", "#4a8c3c", rough=0.65, coat=0.10)
        m_pep = mat_cer("s7_skillet_pep", "#d94a2b", rough=0.35, coat=0.35)
        # Full-scale induction burner + 22 cm cast-iron skillet positioned to the LEFT of the spice drop zone!
        _link(_rbox("kprep_cooktop", (0.28, 0.28, 0.008), (-0.23, 0.02, 0.004), 0.002), parent, m_glass)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.095, minor_radius=0.0025, major_segments=40, minor_segments=8, location=(-0.23, 0.02, 0.009))
        _link(bpy.context.object, parent, m_glow)
        prof = [(0.001, 0.009), (0.095, 0.009), (0.112, 0.044), (0.105, 0.044), (0.090, 0.017), (0.001, 0.017)]
        sk = _lathe("kprep_skillet", prof, segs=40); sk.location = (-0.23, 0.02, 0.0); _link(sk, parent, m_iron)
        _link(_rbox("kprep_sk_hdl", (0.125, 0.024, 0.010), (-0.38, 0.02, 0.042), 0.003), parent, m_iron)
        for dx, dy, mat_g in ((-0.25, 0.04, m_herb), (-0.20, 0.01, m_pep), (-0.22, 0.05, m_herb), (-0.26, -0.01, m_pep), (-0.19, 0.03, m_herb)):
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.011, location=(dx, dy, 0.024))
            _link(bpy.context.object, parent, mat_g)
        return True

    if name == "kitchen_spice_cabinet":
        m_cab = mat_cer("s7_shaker_white", "#f4f2eb", rough=0.30, coat=0.25)
        m_in = mat_wd("s7_cab_wood_in", "#cfb288", "#b39164", rough=0.45)
        m_brs = mat_met("s7_cab_brass", "#cfa042", rough=0.22)
        _link(_rbox("kcab_floor", (0.245, 0.210, 0.008), (0, 0, 0.004), 0.002), parent, m_in)
        for nm, dims, pos in (
            ("n", (0.248, 0.012, 0.088), (0, 0.104, 0.044)),
            ("s", (0.248, 0.012, 0.074), (0, -0.104, 0.037)),
            ("e", (0.012, 0.210, 0.088), (0.122, 0, 0.044)),
            ("w", (0.012, 0.210, 0.088), (-0.122, 0, 0.044)),
        ):
            _link(_rbox(f"kcab_w_{nm}", dims, pos, 0.002), parent, m_cab)
        _link(_rbox("kcab_trim", (0.196, 0.005, 0.050), (0, -0.111, 0.037), 0.001), parent, mat_cer("s7_shaker_panel", "#e6e2d8", rough=0.36))
        bpy.ops.mesh.primitive_uv_sphere_add(segments=18, ring_count=12, radius=0.009, location=(0.074, -0.118, 0.050))
        _link(bpy.context.object, parent, m_brs)
        return True

    # S7 Visit 2: Entryway Full-Scale Brass Table Lamp (left of open console zone) & Fluted Walnut Console Drawer
    if name == "entryway_welcome_surface":
        m_brs = mat_met("s7_lamp_brass", "#d4a644", rough=0.18)
        m_shd = _mat_emissive("s7_lamp_glow", "#fff0cf", strength=1.8)
        # Full-scale 34 cm tall brass & linen entryway table lamp standing beside the console landing spot!
        lx, ly = -0.24, 0.04
        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.068, depth=0.018, location=(lx, ly, 0.009))
        _link(bpy.context.object, parent, m_brs)
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.010, depth=0.22, location=(lx, ly, 0.125))
        _link(bpy.context.object, parent, m_brs)
        bpy.ops.mesh.primitive_cone_add(vertices=32, radius1=0.115, radius2=0.062, depth=0.145, location=(lx, ly, 0.265))
        _link(bpy.context.object, parent, m_shd)
        return True

    if name == "entryway_console_drawer":
        m_wal = mat_wd("s7_entry_walnut", "#4a3220", "#2e1d12", rough=0.36)
        m_felt = _mat_fabric("s7_drawer_felt", "#303834", rough=0.92)
        m_brs = mat_met("s7_drawer_pull", "#c99c42", rough=0.22)
        _link(_rbox("edrw_floor", (0.245, 0.210, 0.008), (0, 0, 0.004), 0.0015), parent, m_felt)
        for nm, dims, pos in (
            ("n", (0.248, 0.011, 0.072), (0, 0.104, 0.036)),
            ("s", (0.252, 0.014, 0.076), (0, -0.104, 0.038)),
            ("e", (0.011, 0.210, 0.072), (0.122, 0, 0.036)),
            ("w", (0.011, 0.210, 0.072), (-0.122, 0, 0.036)),
        ):
            _link(_rbox(f"edrw_w_{nm}", dims, pos, 0.002), parent, m_wal)
        for rx in (-0.095, -0.075, -0.055, 0.055, 0.075, 0.095):
            _link(_rbox(f"edrw_rib_{rx:.3f}", (0.007, 0.005, 0.062), (rx, -0.112, 0.038), 0.001), parent, m_wal)
        _link(_rbox("edrw_pull", (0.060, 0.012, 0.012), (0, -0.116, 0.048), 0.003), parent, m_brs)
        return True

    # S7 Visit 3: Full-Scale Bathroom Marble Sink (built in cycles_rooms!) & Mirrored Vanity Organizer Cubby
    if name == "bathroom_sink_counter":
        # Real full-scale Carrara marble counter, recessed porcelain sink & tall chrome faucet are built in `cycles_rooms.py`!
        return True

    if name == "bathroom_vanity_cabinet":
        m_wh = mat_cer("s7_vanity_white", "#f6f7f8", rough=0.22, coat=0.55)
        m_mir = mat_met("s7_mirror_trim", "#dfe4ea", rough=0.05)
        _link(_rbox("bvan_floor", (0.245, 0.210, 0.008), (0, 0, 0.004), 0.0015), parent, m_wh)
        for nm, dims, pos in (
            ("n", (0.248, 0.011, 0.074), (0, 0.104, 0.037)),
            ("s", (0.248, 0.011, 0.074), (0, -0.104, 0.037)),
            ("e", (0.011, 0.210, 0.074), (0.122, 0, 0.037)),
            ("w", (0.011, 0.210, 0.074), (-0.122, 0, 0.037)),
        ):
            _link(_rbox(f"bvan_w_{nm}", dims, pos, 0.0015), parent, m_wh)
        _link(_rbox("bvan_mir", (0.210, 0.004, 0.052), (0, -0.110, 0.037), 0.001), parent, m_mir)
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.007, depth=0.010, location=(0.0, -0.116, 0.054))
        kn = bpy.context.object; kn.rotation_euler = (math.pi / 2.0, 0.0, 0.0); _link(kn, parent, m_mir)
        return True

    # S7 Target: FULL-SCALE LIVING ROOM — Real 1.8m Bouclé Sofa (built in cycles_rooms!) & Integrated TV Media Cabinet Cubby!
    if name == "living_couch_armrest":
        # The REAL full-scale upholstered bouclé sofa armrest is already sculpted in `cycles_rooms.py` flush at z=0.75!
        return True

    if name == "living_tv_cabinet":
        # Recessed walnut TV media cabinet cubby flush-integrated into the left end of the 1.6m TV media console in `cycles_rooms.py`!
        m_wal = mat_wd("s7_tv_walnut", "#59381e", "#36200f", rough=0.34)
        m_slat = mat_wd("s7_tv_slat", "#3b2311", "#241308", rough=0.40)
        m_brs = mat_met("s7_tv_brass", "#d4a644", rough=0.18)
        _link(_rbox("tvcab_floor", (0.245, 0.210, 0.008), (0, 0, 0.004), 0.0015), parent, m_wal)
        for nm, dims, pos in (
            ("n", (0.248, 0.011, 0.074), (0, 0.104, 0.037)),
            ("s", (0.248, 0.011, 0.074), (0, -0.104, 0.037)),
            ("e", (0.011, 0.210, 0.074), (0.122, 0, 0.037)),
            ("w", (0.011, 0.210, 0.074), (-0.122, 0, 0.037)),
        ):
            _link(_rbox(f"tvcab_w_{nm}", dims, pos, 0.002), parent, m_wal)
        for i in range(-8, 9):
            _link(_rbox(f"tvcab_slat_{i}", (0.007, 0.005, 0.062), (i * 0.0135, -0.111, 0.037), 0.001), parent, m_slat)
        _link(_rbox("tvcab_hdl", (0.010, 0.010, 0.034), (0.088, -0.116, 0.038), 0.002), parent, m_brs)
        return True

    # Context anchor props on teaching mats
    if name in (
        "dish_sponge_tray", "folded_towel_stack", "hand_towel_roll",
        "bedside_book", "entry_shoehorn", "baking_glaze_bowl",
        "bath_tumbler", "coffee_scoop_dish", "prep_salt_bowl",
        "spray_cleaner", "commute_keys_tray", "cleanser_bottle",
    ):
        m_cer = mat_cer(f"{name}_cer", "#f2efe9", rough=0.24, coat=0.55)
        m_acc = mat_cer(f"{name}_acc", "#c4a878" if "book" in name or "salt" in name else "#6b9987", rough=0.55, coat=0.10)
        _link(_rbox(f"{name}_base", (0.064, 0.052, 0.016), (0, 0, 0.008), 0.004), parent, m_cer)
        _link(_rbox(f"{name}_top", (0.050, 0.038, 0.012), (0, 0, 0.020), 0.003), parent, m_acc)
        return True

    # -----------------------------------------------------------------------
    # 2. S2 — FRAGRANCE-FREE vs. SCENTED (Sculpted Real Products!)
    # -----------------------------------------------------------------------
    if name in ("lemon_dish_soap", "castile_dish_soap", "eucalyptus_hand_soap"):
        col = "#b8d638" if name == "lemon_dish_soap" else ("#b38246" if name == "castile_dish_soap" else "#349482")
        m_b = mat_gls(f"{name}_gls", col, rough=0.06, trans=0.65)
        m_w = mat_cer(f"{name}_p", "#f7f7f5", rough=0.25, coat=0.45)
        prof = [(0.001, 0.001), (0.025, 0.001), (0.027, 0.008), (0.027, 0.080), (0.016, 0.092), (0.011, 0.100), (0.001, 0.100)]
        _link(_lathe(f"{name}_body", prof, segs=36), parent, m_b)
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.0055, depth=0.016, location=(0, 0, 0.106))
        _link(bpy.context.object, parent, m_w)
        _link(_rbox(f"{name}_pump", (0.016, 0.036, 0.010), (0, -0.010, 0.116), 0.003), parent, m_w)
        _curved_label_wrap(f"{name}_lbl", 0.0275, 0.014, 0.074, CAM_AZ, math.pi * 0.56, parent, _lbl_mat(name), _link)
        return True

    if name == "wool_dryer_balls":
        # Woven little basket holding 3 fluffy cream felted wool spheres — ZERO fake label!
        m_bsk = mat_wd("wool_basket", "#b58d59", "#876539", rough=0.62)
        m_wl = _mat_fabric("wool_felt_ball", "#f5f1e6", rough=0.95, sheen=0.80)
        prof = [(0.001, 0.001), (0.024, 0.001), (0.032, 0.024), (0.028, 0.024), (0.022, 0.006), (0.001, 0.006)]
        _link(_lathe("wool_bsk", prof, segs=28), parent, m_bsk)
        for bx, by, bz in ((-0.011, -0.007, 0.024), (0.012, -0.006, 0.024), (0.0, 0.011, 0.026)):
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.0155, location=(bx, by, bz))
            _link(bpy.context.object, parent, m_wl)
        return True

    if name == "lavender_dryer_sheets":
        m_box = mat_cer("lav_box", "#7a53a8", rough=0.45, coat=0.12)
        _link(_rbox("lav_box_m", (0.056, 0.048, 0.074), (0, 0, 0.037), 0.003), parent, m_box)
        # Oval dispenser slot on top with a ruffled lavender sheet peeking out!
        _link(_rbox("lav_sheet", (0.030, 0.008, 0.018), (0, 0, 0.080), 0.002), parent, _mat_fabric("lav_sh_mat", "#e8dbf7", rough=0.90))
        ml = _lbl_mat(name)
        _label_plate("lav_lbl_f", 0.050, 0.054, (0, -0.0248, 0.037), 0.0, parent, ml, _link)
        _label_plate("lav_lbl_r", 0.042, 0.054, (0.0288, 0, 0.037), math.pi / 2.0, parent, ml, _link)
        return True

    if name == "glycerin_bar_soap":
        # Translucent amber oval glycerin bar sitting on a slatted bamboo dish — ZERO fake label!
        m_bm = mat_wd("soap_bamboo", "#cca56e", "#a67f49", rough=0.42)
        m_gl = mat_gls("soap_amber_glyc", "#e8a33a", rough=0.14, trans=0.72)
        _link(_rbox("soap_dish_b", (0.062, 0.048, 0.007), (0, 0, 0.0035), 0.002), parent, m_bm)
        for sx in (-0.020, -0.007, 0.007, 0.020):
            _link(_rbox(f"soap_slat_{sx:.3f}", (0.008, 0.042, 0.004), (sx, 0, 0.009), 0.001), parent, m_bm)
        _link(_rbox("soap_bar", (0.050, 0.036, 0.018), (0, 0, 0.020), 0.007), parent, m_gl)
        return True

    if name == "plain_beeswax_candle":
        # Textured warm golden honeycomb beeswax pillar candle with cotton wick — ZERO label!
        m_wax = mat_cer("beeswax_gold", "#e3ad30", speckle_hex="#c99018", rough=0.46, coat=0.12)
        prof = [(0.001, 0.001), (0.025, 0.001), (0.026, 0.004), (0.026, 0.072), (0.024, 0.074), (0.001, 0.074)]
        _link(_lathe("beeswax_body", prof, segs=32), parent, m_wax)
        # Subtle ribbed honeycomb bands around wax pillar
        for rz in (0.014, 0.026, 0.038, 0.050, 0.062):
            bpy.ops.mesh.primitive_torus_add(major_radius=0.026, minor_radius=0.0016, major_segments=32, minor_segments=8, location=(0, 0, rz))
            _link(bpy.context.object, parent, m_wax)
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.0016, depth=0.012, location=(0, 0, 0.080))
        _link(bpy.context.object, parent, mat_cer("beeswax_wick", "#1a1816", rough=0.85))
        return True

    if name == "cedar_scented_candle":
        # Forest-green apothecary glass jar candle with cream wax, wick & retail scent label
        m_jar = mat_gls("cedar_jar", "#224a32", rough=0.06, trans=0.55)
        m_wx = mat_cer("cedar_wax", "#f2ebd9", rough=0.52, coat=0.10)
        prof = [(0.001, 0.001), (0.026, 0.001), (0.028, 0.006), (0.028, 0.074), (0.024, 0.074), (0.024, 0.062), (0.001, 0.062)]
        _link(_lathe("cedar_jar_m", prof, segs=36), parent, m_jar)
        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.0235, depth=0.058, location=(0, 0, 0.033))
        _link(bpy.context.object, parent, m_wx)
        bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.0016, depth=0.014, location=(0, 0, 0.069))
        _link(bpy.context.object, parent, mat_cer("cedar_wick", "#1a1816", rough=0.85))
        _curved_label_wrap("cedar_lbl", 0.0286, 0.012, 0.062, CAM_AZ, math.pi * 0.56, parent, _lbl_mat(name), _link)
        return True

    if name in ("rose_hand_cream", "plain_shea_ointment"):
        is_rose = name == "rose_hand_cream"
        m_b = mat_cer(f"{name}_b", "#e39cb0" if is_rose else "#e8ecf0", rough=0.22, coat=0.65)
        m_lid = mat_met("shea_tin_lid", "#cfd5dc", rough=0.22) if not is_rose else mat_cer("rose_lid", "#b84f6e", rough=0.20, coat=0.70)
        prof = [(0.001, 0.001), (0.028, 0.001), (0.030, 0.005), (0.030, 0.038), (0.001, 0.038)]
        _link(_lathe(f"{name}_jar", prof, segs=36), parent, m_b)
        bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.0308, depth=0.010, location=(0, 0, 0.043))
        _link(bpy.context.object, parent, m_lid)
        _curved_label_wrap(f"{name}_lbl", 0.0306, 0.006, 0.036, CAM_AZ, math.pi * 0.56, parent, _lbl_mat(name), _link)
        _top_disc_label(f"{name}_lid_lbl", 0.026, 0.0485, 0.48, parent, _lid_mat(name), _link)
        return True

    # -----------------------------------------------------------------------
    # 3. S3 — MATERIAL ORIGIN (Sculpted Objects + Completely Decorrelated Colors!)
    # -----------------------------------------------------------------------
    if name == "down_pillow":
        # Plump crisp WHITE quilted goose-down pillow with navy edge piping (ZERO giant sticker!)
        m_w = _mat_fabric("down_white", "#f7f5f0", rough=0.88, sheen=0.60)
        m_pip = _mat_fabric("down_piping", "#243b5e", rough=0.75)
        _link(_rbox("down_core", (0.068, 0.058, 0.040), (0, 0, 0.020), 0.016), parent, m_w)
        # Quilted baffle puffs on top
        for qx in (-0.016, 0.016):
            for qy in (-0.013, 0.013):
                bpy.ops.mesh.primitive_uv_sphere_add(segments=18, ring_count=12, radius=0.015, location=(qx, qy, 0.032))
                s = bpy.context.object; s.scale = (1.15, 1.0, 0.52); _link(s, parent, m_w)
        # Navy stitched border rim
        bpy.ops.mesh.primitive_torus_add(major_radius=0.031, minor_radius=0.0022, major_segments=32, minor_segments=8, location=(0, 0, 0.020))
        p = bpy.context.object; p.scale = (1.08, 0.94, 0.7); _link(p, parent, m_pip)
        return True

    if name == "microfiber_pillow":
        # Warm TERRACOTTA smooth wave-contoured memory-foam ergonomic pillow!
        m_t = _mat_fabric("micro_terracotta", "#c96a42", rough=0.78, sheen=0.35)
        _link(_rbox("micro_base", (0.068, 0.058, 0.026), (0, 0, 0.013), 0.008), parent, m_t)
        # Ergonomic front & back wave ridges (classic memory-foam contour silhouette!)
        for wy, rad in ((-0.016, 0.013), (0.016, 0.015)):
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=rad, depth=0.064, location=(0, wy, 0.024))
            c = bpy.context.object; c.rotation_euler = (0.0, math.pi / 2.0, 0.0); _link(c, parent, m_t)
        return True

    if name == "suede_leather_slippers":
        # TRUE ADULT SIZE-10 (25 cm LONG!) sculpted pair of WARM COGNAC SUEDE MOCCASIN SLIPPERS with plush cream shearling cuff!
        m_s = _mat_fabric("suede_cognac", "#8a5632", rough=0.95, sheen=0.88)
        m_sole = mat_cer("suede_sole", "#211a14", rough=0.78, coat=0.05)
        m_lin = _mat_fabric("suede_shearling", "#ebe2d2", rough=0.96, sheen=0.85)
        m_in = _mat_fabric("suede_footbed", "#5c4a38", rough=0.95)
        m_lace = _mat_fabric("suede_stitch", "#c79e6b", rough=0.85)
        for sx in (-0.058, 0.058):
            # Contoured rubber outsole (25 cm long × 9.5 cm wide)
            _link(_rbox(f"moc_sole_{sx:.3f}", (0.094, 0.245, 0.014), (sx, 0.0, 0.007), 0.022), parent, m_sole)
            # Sculpted suede moccasin toe vamp (front half, rounded dome!)
            bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=16, radius=0.052, location=(sx, -0.056, 0.036))
            toe = bpy.context.object; toe.scale = (0.90, 1.48, 0.66); _link(toe, parent, m_s)
            # Stitched raised moccasin apron seam around top of toe box!
            bpy.ops.mesh.primitive_torus_add(major_radius=0.034, minor_radius=0.0038, major_segments=28, minor_segments=8, location=(sx, -0.062, 0.064))
            ap = bpy.context.object; ap.scale = (0.88, 1.35, 0.55); _link(ap, parent, m_lace)
            # Side & heel walls wrapping around the open rear foot cavity
            _link(_rbox(f"moc_heel_{sx:.3f}", (0.092, 0.135, 0.052), (sx, 0.048, 0.038), 0.022), parent, m_s)
            # Recessed dark interior foot opening + thick fluffy cream shearling fleece collar!
            _link(_rbox(f"moc_cav_{sx:.3f}", (0.064, 0.115, 0.026), (sx, 0.036, 0.056), 0.016), parent, m_in)
            bpy.ops.mesh.primitive_torus_add(major_radius=0.044, minor_radius=0.014, major_segments=28, minor_segments=12, location=(sx, 0.038, 0.066))
            cuff = bpy.context.object; cuff.scale = (0.92, 1.42, 0.72); _link(cuff, parent, m_lin)
        return True

    if name == "eva_foam_slippers":
        # TRUE ADULT SIZE-10 (25 cm LONG!) sculpted pair of SLATE-BLUE CHUNKY MOLDED EVA FOAM CLOUD SLIDES!
        m_eva = mat_cer("eva_slate_blue", "#4b6b88", rough=0.52, coat=0.18)
        m_rib = mat_cer("eva_sole_rib", "#3a556e", rough=0.58, coat=0.14)
        for sx in (-0.058, 0.058):
            # Thick chunky 3.2 cm contoured cloud-slide EVA sole (25 cm long × 9.8 cm wide!)
            _link(_rbox(f"eva_sole_{sx:.3f}", (0.096, 0.248, 0.032), (sx, 0.0, 0.016), 0.024), parent, m_eva)
            # Recessed contoured footbed oval
            _link(_rbox(f"eva_bed_{sx:.3f}", (0.074, 0.210, 0.008), (sx, 0.004, 0.031), 0.018), parent, m_rib)
            # Iconic wide molded single-piece arched slide strap over the forefoot (sleek low-profile cloud slide!)
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.046, depth=0.088, location=(sx, -0.022, 0.032))
            st = bpy.context.object; st.rotation_euler = (math.pi / 2.0, 0.0, 0.0); st.scale = (1.06, 1.0, 0.56); _link(st, parent, m_eva)
            # Dark shadow hollow under arch so the open toe-through tunnel reads unmistakably as a slide sandal!
            bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.030, depth=0.092, location=(sx, -0.022, 0.029))
            hl = bpy.context.object; hl.rotation_euler = (math.pi / 2.0, 0.0, 0.0); hl.scale = (1.04, 1.0, 0.48); _link(hl, parent, mat_cer(f"eva_shad_{sx}", "#1e2a36", rough=0.85))
        return True

    if name == "boar_pastry_brush":
        # Natural BEECHWOOD handle + brushed steel ferrule + fanned dark natural bristles — ZERO label!
        m_w = mat_wd("boar_wood", "#cfa068", "#9c6f3b", rough=0.40)
        m_fer = mat_met("boar_steel", "#cfd6de", rough=0.22)
        m_br = _mat_fabric("boar_bristles", "#26190e", rough=0.90)
        _link(_rbox("boar_hdl", (0.016, 0.064, 0.009), (0, -0.018, 0.005), 0.004), parent, m_w)
        _link(_rbox("boar_fer", (0.030, 0.012, 0.011), (0, 0.018, 0.006), 0.002), parent, m_fer)
        for bx in (-0.012, -0.006, 0.0, 0.006, 0.012):
            _link(_rbox(f"boar_t_{bx:.3f}", (0.004, 0.028, 0.009), (bx, 0.038, 0.0055), 0.001), parent, m_br)
        return True

    if name == "silicone_pastry_brush":
        # Bright CRIMSON-RED glossy one-piece molded silicone brush with thick separated rubber tines — ZERO label!
        m_sil = mat_cer("sil_crimson", "#d42626", rough=0.28, coat=0.55)
        _link(_rbox("sil_hdl", (0.016, 0.064, 0.009), (0, -0.018, 0.005), 0.004), parent, m_sil)
        _link(_rbox("sil_head", (0.032, 0.014, 0.010), (0, 0.018, 0.0055), 0.003), parent, m_sil)
        for bx in (-0.012, -0.006, 0.0, 0.006, 0.012):
            bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.0020, depth=0.026, location=(bx, 0.037, 0.0055))
            c = bpy.context.object; c.rotation_euler = (math.pi / 2.0, 0.0, 0.0); _link(c, parent, m_sil)
        return True

    if name in ("merino_wool_throw", "acrylic_knit_throw"):
        # Sculpted FOLDED THROW BLANKETS in completely decorrelated colors (Forest Green vs. Mustard Gold!) + subtle paper retail belly-band!
        is_wool = name == "merino_wool_throw"
        m_fab = _mat_fabric(f"{name}_fab", "#264d36" if is_wool else "#d99e26", rough=0.95 if is_wool else 0.78, sheen=0.85)
        # 3 stacked soft folded blanket layers with rounded corners
        for i, lz in enumerate((0.009, 0.023, 0.037)):
            _link(_rbox(f"{name}_fold_{i}", (0.066, 0.056, 0.014), (0, 0, lz), 0.006), parent, m_fab)
        if is_wool:
            # Chunky knitted cable ridges across top fold
            for rx in (-0.020, -0.007, 0.007, 0.020):
                bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.0032, depth=0.052, location=(rx, 0, 0.044))
                c = bpy.context.object; c.rotation_euler = (math.pi / 2.0, 0.0, 0.0); _link(c, parent, m_fab)
        # Crisp narrow natural-paper retail belly-band wrapping the folded blanket
        ml = _lbl_mat(name)
        _label_plate(f"{name}_band_top", 0.048, 0.022, (0, 0, 0.0462), 0.0, parent, ml, _link, rot_x=0.0)
        _label_plate(f"{name}_band_f", 0.048, 0.024, (0, -0.0292, 0.023), 0.0, parent, ml, _link)
        return True

    if name in ("mulberry_silk_mask", "polyester_sleep_mask"):
        # Sculpted CONTOURED SLEEP EYE MASKS (Deep Burgundy glossy silk vs. Ice-Blue quilted polyester!) + small woven care tag!
        is_silk = name == "mulberry_silk_mask"
        m_mk = mat_cer("silk_burgundy", "#731b2f", rough=0.22, coat=0.68) if is_silk else _mat_fabric("poly_iceblue", "#8dbad9", rough=0.72, sheen=0.45)
        m_str = _mat_fabric(f"{name}_strap", "#1f2126", rough=0.85)
        # Dual contoured eye-cup silhouette + nose bridge curve
        for ex in (-0.018, 0.018):
            bpy.ops.mesh.primitive_uv_sphere_add(segments=22, ring_count=14, radius=0.017, location=(ex, -0.004, 0.011))
            s = bpy.context.object; s.scale = (1.15, 0.95, 0.55); _link(s, parent, m_mk)
        _link(_rbox(f"{name}_bridge", (0.024, 0.018, 0.012), (0, 0.002, 0.011), 0.005), parent, m_mk)
        # Curved elastic headband arc tucked neatly behind mask
        bpy.ops.mesh.primitive_torus_add(major_radius=0.026, minor_radius=0.0026, major_segments=28, minor_segments=8, location=(0, 0.006, 0.010))
        hb = bpy.context.object; hb.scale = (1.15, 0.85, 0.7); _link(hb, parent, m_str)
        # Small subtle woven fabric care tag resting neatly on front edge
        ml = _lbl_mat(name)
        _label_plate(f"{name}_tag", 0.036, 0.016, (0.0, -0.024, 0.011), 0.0, parent, ml, _link, rot_x=1.22)
        return True

    # -----------------------------------------------------------------------
    # 4. S4 — FULL-SCALE LIFE-SIZE HEAVY vs. LIGHT ITEMS (ZERO WEIGHT NUMBERS!)
    # -----------------------------------------------------------------------
    if name == "glass_broth_jug":
        # FULL-SCALE 1-gallon thick glass jug (`11.6 cm` wide × `15.6 cm` tall) filled with amber bone broth!
        m_g = mat_gls("broth_glass", "#ffffff", rough=0.05, trans=0.82)
        m_l = mat_liq("broth_liquid", "#b86b18", trans=0.25, rough=0.06)
        m_cap = mat_met("broth_cap", "#b89352", rough=0.28)
        prof = [(0.001, 0.001), (0.052, 0.001), (0.058, 0.018), (0.058, 0.106), (0.024, 0.132), (0.016, 0.152), (0.001, 0.152)]
        _link(_lathe("broth_jug_g", prof, segs=40), parent, m_g)
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.052, depth=0.095, location=(0, 0, 0.054))
        _link(bpy.context.object, parent, m_l)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.024, minor_radius=0.0065, major_segments=24, minor_segments=10, location=(0.044, 0, 0.120))
        h = bpy.context.object; h.rotation_euler = (math.pi / 2.0, 0, 0); _link(h, parent, m_g)
        bpy.ops.mesh.primitive_cylinder_add(vertices=22, radius=0.018, depth=0.014, location=(0, 0, 0.158))
        _link(bpy.context.object, parent, m_cap)
        _curved_label_wrap("broth_lbl", 0.059, 0.026, 0.098, CAM_AZ, math.pi * 0.54, parent, _lbl_mat(name), _link)
        return True

    if name == "cracker_box":
        m_b = mat_cer("cracker_card", "#e3b342", rough=0.68, coat=0.04)
        _link(_rbox("cracker_body", (0.098, 0.050, 0.134), (0, 0, 0.067), 0.003), parent, m_b)
        ml = _lbl_mat(name)
        _label_plate("crk_f", 0.086, 0.102, (0, -0.026, 0.067), 0.0, parent, ml, _link)
        _label_plate("crk_r", 0.042, 0.102, (0.050, 0, 0.067), math.pi / 2.0, parent, ml, _link)
        return True

    if name == "detergent_jug":
        # FULL-SCALE family-size handled laundry detergent jug (`12 cm × 9 cm × 16 cm`)!
        m_j = mat_cer("det_blue", "#1a62b8", rough=0.28, coat=0.42)
        m_cap = mat_cer("det_orange", "#eb5b21", rough=0.26, coat=0.45)
        _link(_rbox("det_body", (0.118, 0.090, 0.136), (0, 0, 0.068), 0.018), parent, m_j)
        # Sculpted top carry handle arch (matches Panda grasp!) + bright orange pour cap
        _link(_rbox("det_top_hdl", (0.072, 0.024, 0.014), (0, 0, 0.156), 0.005), parent, m_j)
        for sx in (-0.030, 0.030):
            _link(_rbox(f"det_hp_{sx:.3f}", (0.014, 0.024, 0.026), (sx, 0, 0.142), 0.004), parent, m_j)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.020, depth=0.028, location=(-0.036, -0.016, 0.144))
        _link(bpy.context.object, parent, m_cap)
        _label_plate("det_lbl_f", 0.088, 0.084, (0, -0.046, 0.066), 0.0, parent, _lbl_mat(name), _link)
        return True

    if name in ("paper_towel_roll", "paper_towels_pack"):
        # Perforated white paper towel roll with visible HOLLOW brown cardboard core — ZERO label!
        is_s4 = name == "paper_towel_roll"
        rad = 0.046 if is_s4 else 0.026
        ht = 0.148 if is_s4 else 0.088
        cr = 0.017 if is_s4 else 0.0095
        m_pt = _mat_fabric("pt_white", "#faf8f2", rough=0.92, sheen=0.30)
        m_core = mat_cer("pt_card_core", "#9e7c54", rough=0.82, coat=0.02)
        m_dark = mat_cer("pt_hollow", "#241d15", rough=0.95)
        prof = [(cr, 0.001), (rad, 0.001), (rad, ht), (cr, ht), (cr, 0.001)]
        _link(_lathe(f"{name}_roll", prof, segs=36), parent, m_pt)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=cr + 0.0008, depth=ht + 0.002, location=(0, 0, ht / 2.0))
        _link(bpy.context.object, parent, m_core)
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=cr * 0.78, depth=ht + 0.003, location=(0, 0, ht / 2.0))
        _link(bpy.context.object, parent, m_dark)
        return True

    if name == "shampoo_pack":
        # FULL-SCALE heavy thick glazed ceramic stoneware storage crock (`12 cm` wide × `13 cm` tall) with wooden lid & knob!
        m_st = mat_cer("crock_slate", "#344959", speckle_hex="#1f2e3a", rough=0.20, coat=0.75)
        m_wd = mat_wd("crock_wood", "#9e7244", "#6b4926", rough=0.38)
        prof = [(0.001, 0.001), (0.052, 0.001), (0.060, 0.022), (0.060, 0.098), (0.054, 0.104), (0.001, 0.104)]
        _link(_lathe("crock_body", prof, segs=40), parent, m_st)
        bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.058, depth=0.016, location=(0, 0, 0.110))
        _link(bpy.context.object, parent, m_wd)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=14, radius=0.014, location=(0, 0, 0.128))
        _link(bpy.context.object, parent, m_wd)
        return True

    if name == "tissue_box":
        # FULL-SCALE pastel facial tissue box (`11.6 × 9.8 × 7.5 cm`) with big ruffled white paper tissue puff!
        m_tb = mat_cer("tissue_pastel", "#c4dfed", rough=0.58, coat=0.08)
        m_sl = mat_cer("tissue_slot", "#2b3842", rough=0.80)
        m_ti = _mat_fabric("tissue_puff", "#ffffff", rough=0.92, sheen=0.40)
        _link(_rbox("tb_body", (0.116, 0.098, 0.074), (0, 0, 0.037), 0.005), parent, m_tb)
        _link(_rbox("tb_slot", (0.054, 0.022, 0.003), (0, 0, 0.0745), 0.001), parent, m_sl)
        p1 = _rbox("tb_puff1", (0.056, 0.010, 0.044), (0, -0.004, 0.094), 0.004); p1.rotation_euler = (0.18, 0, 0.2); _link(p1, parent, m_ti)
        p2 = _rbox("tb_puff2", (0.048, 0.010, 0.038), (0.006, 0.004, 0.090), 0.004); p2.rotation_euler = (-0.22, 0, -0.3); _link(p2, parent, m_ti)
        return True

    if name == "printer_paper_ream":
        # FULL-SCALE HEAVY STACK OF 3 COFFEE-TABLE HARDCOVER BOOKS (`13.6 × 11.2 × 8.8 cm`) + leather carry strap!
        m_pg = mat_cer("book_pages", "#f5eedc", rough=0.82, coat=0.02)
        m_gld = mat_met("book_gold", "#d4a644", rough=0.22)
        m_str = mat_wd("book_leather_strap", "#6e4324", "#472913", rough=0.52)
        for i, col in enumerate(("#1f3557", "#782430", "#264d3b")):
            zc = 0.0145 + i * 0.0285
            m_cov = _mat_fabric(f"book_cov_{i}", col, rough=0.80, sheen=0.35)
            _link(_rbox(f"bk_b_{i}", (0.136, 0.110, 0.0045), (0, 0, zc - 0.012), 0.001), parent, m_cov)
            _link(_rbox(f"bk_t_{i}", (0.136, 0.110, 0.0045), (0, 0, zc + 0.012), 0.001), parent, m_cov)
            _link(_rbox(f"bk_p_{i}", (0.128, 0.102, 0.021), (0.002, 0.002, zc), 0.0008), parent, m_pg)
            _link(_rbox(f"bk_sp_{i}", (0.136, 0.008, 0.027), (0, -0.053, zc), 0.002), parent, m_cov)
            for gx in (-0.042, 0.042):
                _link(_rbox(f"bk_g_{i}_{gx:.3f}", (0.005, 0.009, 0.026), (gx, -0.054, zc), 0.0006), parent, m_gld)
        # Vintage brown leather book-carrier strap + top grip handle (matches Panda grasp!)
        _link(_rbox("bk_strap_loop", (0.026, 0.116, 0.090), (0, 0, 0.045), 0.002), parent, m_str)
        _link(_rbox("bk_strap_hdl", (0.028, 0.036, 0.012), (0, 0, 0.104), 0.004), parent, m_str)
        return True

    if name == "cast_iron_pot":
        # HUGE FULL-SCALE (`15.0 cm` wide × `12.0 cm` tall!) Cherry-Red Enameled Le Creuset Cast-Iron Dutch Oven — ZERO LABEL!
        m_red = mat_cer("dutch_cherry", "#b3201b", rough=0.12, coat=0.94)
        m_rim = mat_met("dutch_rim_iron", "#181a1e", rough=0.58)
        m_brs = mat_met("dutch_brass", "#d9a944", rough=0.16)
        prof = [
            (0.001, 0.001), (0.062, 0.001), (0.074, 0.018), (0.075, 0.074),
            (0.079, 0.079), (0.075, 0.088), (0.056, 0.095), (0.001, 0.097),
        ]
        _link(_lathe("dutch_body", prof, segs=48), parent, m_red)
        # Matte-black heavy cast-iron lip + signature concentric stepped lid rings
        bpy.ops.mesh.primitive_torus_add(major_radius=0.078, minor_radius=0.0032, major_segments=44, minor_segments=10, location=(0, 0, 0.079))
        _link(bpy.context.object, parent, m_rim)
        for rr in (0.054, 0.036):
            bpy.ops.mesh.primitive_torus_add(major_radius=rr, minor_radius=0.0024, major_segments=36, minor_segments=8, location=(0, 0, 0.095))
            _link(bpy.context.object, parent, m_red)
        # Solid sculpted brass lid bridge handle (matches Panda grasp!) + twin thick cast-iron side loop handles!
        _link(_rbox("dutch_lid_arch", (0.026, 0.044, 0.012), (0, 0, 0.114), 0.004), parent, m_brs)
        for sy in (-0.016, 0.016):
            bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.005, depth=0.018, location=(0, sy, 0.104))
            _link(bpy.context.object, parent, m_brs)
        for sx in (-0.086, 0.086):
            bpy.ops.mesh.primitive_torus_add(major_radius=0.019, minor_radius=0.0062, major_segments=24, minor_segments=10, location=(sx, 0, 0.066))
            _link(bpy.context.object, parent, m_red)
        return True

    if name == "empty_mailer_box":
        # FULL-SCALE open-top HOLLOW brown kraft cardboard shipping box (`12.2 × 10.4 × 8.0 cm`) with 4 wide-open flaps — ZERO LABEL!
        m_kb = mat_cer("kraft_cardboard", "#c79e6b", speckle_hex="#a67e4c", rough=0.84, coat=0.02)
        m_in = mat_cer("kraft_inner", "#9e7849", rough=0.88, coat=0.02)
        _link(_rbox("kb_floor", (0.120, 0.102, 0.005), (0, 0, 0.0025), 0.001), parent, m_in)
        for nm, dims, pos in (
            ("n", (0.120, 0.005, 0.078), (0, 0.049, 0.039)),
            ("s", (0.120, 0.005, 0.078), (0, -0.049, 0.039)),
            ("e", (0.005, 0.102, 0.078), (0.058, 0, 0.039)),
            ("w", (0.005, 0.102, 0.078), (-0.058, 0, 0.039)),
        ):
            _link(_rbox(f"kb_w_{nm}", dims, pos, 0.001), parent, m_kb)
        for tag, dims, pos, rot in (
            ("fn", (0.116, 0.038, 0.004), (0, 0.068, 0.084), (0.38, 0, 0)),
            ("fs", (0.116, 0.038, 0.004), (0, -0.068, 0.084), (-0.38, 0, 0)),
            ("fe", (0.038, 0.096, 0.004), (0.077, 0, 0.084), (0, -0.38, 0)),
            ("fw", (0.038, 0.096, 0.004), (-0.077, 0, 0.084), (0, 0.38, 0)),
        ):
            fl = _rbox(f"kb_{tag}", dims, pos, 0.0008); fl.rotation_euler = rot; _link(fl, parent, m_kb)
        return True

    if name == "light_fleece_roll":
        # FULL-SCALE soft rolled cream plush micro-fleece blanket (`9.2 cm` wide × `11.0 cm` tall) tied with sage ribbon — ZERO LABEL!
        m_fl = _mat_fabric("fleece_cream", "#ebe2d5", rough=0.96, sheen=0.85)
        m_rib = _mat_fabric("fleece_ribbon", "#5b856b", rough=0.72, sheen=0.50)
        bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.045, depth=0.108, location=(0, 0, 0.054))
        _link(bpy.context.object, parent, m_fl)
        for rr in (0.032, 0.018):
            bpy.ops.mesh.primitive_torus_add(major_radius=rr, minor_radius=0.0028, major_segments=28, minor_segments=8, location=(0, 0, 0.108))
            _link(bpy.context.object, parent, _mat_fabric(f"fl_swirl_{rr}", "#cfc3b2", rough=0.95))
        bpy.ops.mesh.primitive_torus_add(major_radius=0.0455, minor_radius=0.0042, major_segments=32, minor_segments=10, location=(0, 0, 0.054))
        _link(bpy.context.object, parent, m_rib)
        return True

    # -----------------------------------------------------------------------
    # 5. S5 — SCULPTED REAL MECHANISMS + CLEAR GLASS TRANSPARENCY (ZERO FAKE LABELS!)
    # -----------------------------------------------------------------------
    if name == "pump_lotion":
        # Opaque white ceramic dispenser with gleaming swan-neck pump paddle!
        m_c = mat_cer("pump_porcelain", "#f5f4f0", rough=0.14, coat=0.85)
        m_m = mat_met("pump_steel", "#d6dce2", rough=0.20)
        prof = [(0.001, 0.001), (0.025, 0.001), (0.027, 0.008), (0.027, 0.074), (0.015, 0.086), (0.012, 0.094), (0.001, 0.094)]
        _link(_lathe("pump_body", prof, segs=36), parent, m_c)
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.006, depth=0.020, location=(0, 0, 0.102))
        _link(bpy.context.object, parent, m_m)
        _link(_rbox("pump_paddle", (0.024, 0.042, 0.009), (0, -0.013, 0.114), 0.003), parent, m_m)
        return True

    if name == "twist_cap_lotion":
        # CLEAR TRANSPARENT sky-tinted glass apothecary bottle (shows liquid inside!) + ribbed black screw cap!
        m_g = mat_gls("apoth_clear_glass", "#d4ecfa", rough=0.04, trans=0.88)
        m_l = mat_liq("apoth_clear_liq", "#a8d8f0", trans=0.55, rough=0.05)
        m_cap = mat_cer("apoth_screw_cap", "#1a1e24", rough=0.38, coat=0.22)
        prof = [(0.001, 0.001), (0.023, 0.001), (0.025, 0.008), (0.025, 0.074), (0.013, 0.086), (0.010, 0.096), (0.001, 0.096)]
        _link(_lathe("apoth_body", prof, segs=36), parent, m_g)
        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.0215, depth=0.056, location=(0, 0, 0.032))
        _link(bpy.context.object, parent, m_l)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.0125, depth=0.018, location=(0, 0, 0.102))
        _link(bpy.context.object, parent, m_cap)
        return True

    if name == "pop_button_canister":
        # CLEAR TRANSPARENT square OXO POP canister filled with roasted coffee beans + white lid with tall round PUSH-BUTTON!
        m_g = mat_gls("oxo_clear", "#eef8ff", rough=0.04, trans=0.88)
        m_bn = mat_cer("oxo_bean", "#3b2212", rough=0.45, coat=0.25)
        m_lid = mat_cer("oxo_white_lid", "#f7f8fa", rough=0.22, coat=0.45)
        m_btn = mat_cer("oxo_green_btn", "#219653", rough=0.20, coat=0.55)
        _link(_rbox("oxo_glass", (0.054, 0.054, 0.074), (0, 0, 0.037), 0.006), parent, m_g)
        # Coffee beans piled cleanly inside so clear transparency is 100% unmistakable!
        for bz in (0.014, 0.028, 0.042):
            for bx in (-0.012, 0.0, 0.012):
                for by in (-0.012, 0.0, 0.012):
                    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.0065, location=(bx, by, bz))
                    _link(bpy.context.object, parent, m_bn)
        _link(_rbox("oxo_lid", (0.056, 0.056, 0.012), (0, 0, 0.078), 0.003), parent, m_lid)
        # Iconic prominent center POP push-button rising right out of the lid!
        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.015, depth=0.016, location=(0, 0, 0.091))
        _link(bpy.context.object, parent, m_btn)
        return True

    if name == "wire_clasp_jar":
        # OPAQUE stoneware Kilner/Fido bail-wire jar with bright ORANGE rubber gasket + gleaming CHROME WIRE CLAMP!
        m_st = mat_cer("kilner_stone", "#e3dacb", speckle_hex="#bfb29b", rough=0.26, coat=0.55)
        m_org = mat_cer("kilner_gasket", "#eb4e1a", rough=0.52, coat=0.10)
        m_chr = mat_met("kilner_wire", "#e2e6eb", rough=0.12)
        prof = [(0.001, 0.001), (0.025, 0.001), (0.028, 0.008), (0.028, 0.068), (0.024, 0.074), (0.026, 0.082), (0.001, 0.082)]
        _link(_lathe("kilner_body", prof, segs=36), parent, m_st)
        # Signature bright orange rubber seal ring
        bpy.ops.mesh.primitive_torus_add(major_radius=0.0265, minor_radius=0.0038, major_segments=32, minor_segments=10, location=(0, 0, 0.073))
        _link(bpy.context.object, parent, m_org)
        # 3D chrome wire bail ring + side hinged clamping lever!
        bpy.ops.mesh.primitive_torus_add(major_radius=0.029, minor_radius=0.0018, major_segments=32, minor_segments=8, location=(0, 0, 0.065))
        _link(bpy.context.object, parent, m_chr)
        for sx in (-0.008, 0.008):
            _link(_rbox(f"kilner_arm_{sx:.3f}", (0.003, 0.003, 0.036), (sx, -0.031, 0.056), 0.001), parent, m_chr)
        _link(_rbox("kilner_lever", (0.020, 0.004, 0.006), (0, -0.032, 0.038), 0.0015), parent, m_chr)
        return True

    if name == "gravity_flip_cruet":
        # OPAQUE matte-sage stoneware oil cruet with gleaming stainless GRAVITY-FLIP pour spout!
        m_sg = mat_cer("cruet_sage", "#486651", rough=0.38, coat=0.30)
        m_st = mat_met("cruet_steel", "#dfe4ea", rough=0.16)
        prof = [(0.001, 0.001), (0.023, 0.001), (0.026, 0.012), (0.026, 0.072), (0.014, 0.088), (0.012, 0.098), (0.001, 0.098)]
        _link(_lathe("cruet_body", prof, segs=36), parent, m_sg)
        bpy.ops.mesh.primitive_cylinder_add(vertices=22, radius=0.013, depth=0.016, location=(0, 0, 0.104))
        _link(bpy.context.object, parent, m_st)
        spout = _rbox("cruet_spout", (0.007, 0.028, 0.007), (0, -0.014, 0.114), 0.002)
        spout.rotation_euler = (-0.42, 0, 0); _link(spout, parent, m_st)
        return True

    if name == "screw_cap_oil":
        # CLEAR TRANSPARENT glass bottle filled with golden olive oil + dark ribbed screw cap!
        m_g = mat_gls("oil_clear_glass", "#ffffff", rough=0.04, trans=0.88)
        m_o = mat_liq("oil_golden_liq", "#d4a61e", trans=0.45, rough=0.05)
        m_cap = mat_cer("oil_screw_cap", "#1b1f24", rough=0.38, coat=0.22)
        prof = [(0.001, 0.001), (0.023, 0.001), (0.025, 0.008), (0.025, 0.074), (0.012, 0.088), (0.010, 0.098), (0.001, 0.098)]
        _link(_lathe("oil_glass_b", prof, segs=36), parent, m_g)
        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.022, depth=0.062, location=(0, 0, 0.034))
        _link(bpy.context.object, parent, m_o)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.0115, depth=0.018, location=(0, 0, 0.104))
        _link(bpy.context.object, parent, m_cap)
        return True

    if name == "trigger_carafe":
        # CLEAR TRANSPARENT Tritan water pitcher/carafe showing water inside + flared spout + ergonomic handle + BRIGHT BLUE THUMB TRIGGER! — ZERO LABEL!
        m_g = mat_gls("carafe_tritan", "#e3f4ff", rough=0.04, trans=0.88)
        m_w = mat_liq("carafe_water", "#88cef2", trans=0.65, rough=0.04)
        m_lid = mat_cer("carafe_lid_w", "#f5f7fa", rough=0.22, coat=0.50)
        m_trg = mat_cer("carafe_trigger_b", "#1565c0", rough=0.22, coat=0.60)
        prof = [(0.001, 0.001), (0.026, 0.001), (0.029, 0.010), (0.027, 0.088), (0.029, 0.094), (0.001, 0.094)]
        _link(_lathe("carafe_body", prof, segs=36), parent, m_g)
        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.0245, depth=0.068, location=(0, 0, 0.038))
        _link(bpy.context.object, parent, m_w)
        # Flared pouring beak on left + curved handle & bright blue thumb trigger lever on right!
        sp = _rbox("carafe_spout", (0.022, 0.012, 0.014), (-0.028, 0, 0.090), 0.003); sp.rotation_euler = (0, 0.35, 0); _link(sp, parent, m_lid)
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.0285, depth=0.012, location=(0, 0, 0.096))
        _link(bpy.context.object, parent, m_lid)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.024, minor_radius=0.0048, major_segments=24, minor_segments=10, location=(0.034, 0, 0.056))
        h = bpy.context.object; h.rotation_euler = (math.pi / 2.0, 0, 0); _link(h, parent, m_lid)
        _link(_rbox("carafe_thumb_trg", (0.024, 0.016, 0.008), (0.030, 0, 0.104), 0.002), parent, m_trg)
        return True

    if name == "screw_top_flask":
        # OPAQUE matte charcoal-steel Hydro Flask vacuum bottle with narrow threaded screw cap & carry loop — ZERO LABEL!
        m_st = mat_cer("flask_charcoal", "#2c3440", rough=0.38, coat=0.22)
        m_cap = mat_cer("flask_cap_blk", "#14171c", rough=0.35, coat=0.20)
        prof = [(0.001, 0.001), (0.024, 0.001), (0.026, 0.008), (0.026, 0.078), (0.016, 0.088), (0.015, 0.094), (0.001, 0.094)]
        _link(_lathe("flask_body", prof, segs=36), parent, m_st)
        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.0165, depth=0.016, location=(0, 0, 0.100))
        _link(bpy.context.object, parent, m_cap)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.012, minor_radius=0.0028, major_segments=22, minor_segments=8, location=(0, 0, 0.114))
        lp = bpy.context.object; lp.rotation_euler = (math.pi / 2.0, 0, 0); _link(lp, parent, m_cap)
        return True

    if name == "magnetic_flip_box":
        # OPAQUE warm walnut hinged valet box — LID CRACKED AJAR (16°) EXPOSING TWO GLEAMING SILVER NEODYMIUM MAGNET DISCS! — ZERO LABEL!
        m_wal = mat_wd("mag_walnut", "#6e4726", "#422813", rough=0.34)
        m_vel = _mat_fabric("mag_velvet", "#24302a", rough=0.95)
        m_mag = mat_met("mag_neodymium", "#e8edf2", rough=0.08)
        m_brs = mat_met("mag_hinge_brass", "#d4a644", rough=0.20)
        # Hollow walnut base + velvet interior floor
        _link(_rbox("mag_base_fl", (0.064, 0.056, 0.006), (0, 0, 0.003), 0.0015), parent, m_vel)
        for nm, dims, pos in (
            ("n", (0.064, 0.007, 0.028), (0, 0.0245, 0.014)),
            ("s", (0.064, 0.007, 0.028), (0, -0.0245, 0.014)),
            ("e", (0.007, 0.056, 0.028), (0.0285, 0, 0.014)),
            ("w", (0.007, 0.056, 0.028), (-0.0285, 0, 0.014)),
        ):
            _link(_rbox(f"mag_w_{nm}", dims, pos, 0.0015), parent, m_wal)
        # TWO shiny flush-mounted round neodymium magnet discs embedded in the front wood rim!
        for mx in (-0.018, 0.018):
            bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.0042, depth=0.0025, location=(mx, -0.0245, 0.0285))
            _link(bpy.context.object, parent, m_mag)
        # Hinged wooden flip lid propped slightly open (18°) on rear brass hinges so magnets & flip action are 100% self-evident!
        lid = _rbox("mag_flip_lid", (0.065, 0.057, 0.008), (0, -0.001, 0.041), 0.002)
        lid.rotation_euler = (-0.30, 0.0, 0.0)
        _link(lid, parent, m_wal)
        for mx in (-0.018, 0.018):
            bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.0042, depth=0.0025, location=(mx, -0.0235, 0.0445))
            c = bpy.context.object; c.rotation_euler = (-0.30, 0, 0); _link(c, parent, m_mag)
        for hx in (-0.018, 0.018):
            _link(_rbox(f"mag_hinge_{hx:.3f}", (0.010, 0.005, 0.007), (hx, 0.029, 0.028), 0.001), parent, m_brs)
        return True

    if name == "clasp_latch_box":
        # CLEAR TRANSPARENT Lock&Lock food/desk container with BRIGHT BLUE SILICONE GASKET + 4 SCULPTED SNAP-DOWN SIDE WING CLASPS! — ZERO LABEL!
        m_g = mat_gls("lock_clear_body", "#ebf7ff", rough=0.04, trans=0.88)
        m_gsk = mat_cer("lock_blue_gasket", "#1565c0", rough=0.40, coat=0.25)
        m_clp = mat_cer("lock_wing_clasp", "#1e78d6", rough=0.24, coat=0.55)
        _link(_rbox("lock_body", (0.062, 0.054, 0.036), (0, 0, 0.018), 0.006), parent, m_g)
        _link(_rbox("lock_lid", (0.065, 0.057, 0.008), (0, 0, 0.039), 0.003), parent, m_g)
        # Signature bright blue airtight silicone gasket ring visible right under the clear lid!
        _link(_rbox("lock_gasket", (0.060, 0.052, 0.004), (0, 0, 0.035), 0.002), parent, m_gsk)
        # FOUR unmistakable hinged snap-down Lock&Lock wing clasps clamping over all 4 sides!
        for tag, dims, pos in (
            ("f", (0.028, 0.007, 0.020), (0, -0.0305, 0.031)),
            ("b", (0.028, 0.007, 0.020), (0, 0.0305, 0.031)),
            ("l", (0.007, 0.024, 0.020), (-0.0345, 0, 0.031)),
            ("r", (0.007, 0.024, 0.020), (0.0345, 0, 0.031)),
        ):
            _link(_rbox(f"lock_clasp_{tag}", dims, pos, 0.002), parent, m_clp)
        return True

    # -----------------------------------------------------------------------
    # 6. S6 — ZERO-WASTE REUSABLE vs. COMPACT/SMALLEST FOOTPRINT (Unmistakable Size Contrast!)
    # -----------------------------------------------------------------------
    if name == "cellulose_sponge_cloth":
        # Flat COMPACT folded waffle-textured teal Swedish sponge cloth (`1.6 cm` flat!) — ZERO LABEL!
        m_sp = _mat_fabric("sponge_teal", "#349e6b", rough=0.92, sheen=0.40)
        _link(_rbox("sp_f1", (0.054, 0.050, 0.008), (0, 0, 0.004), 0.003), parent, m_sp)
        _link(_rbox("sp_f2", (0.054, 0.050, 0.008), (0, 0, 0.012), 0.003), parent, m_sp)
        # Subtle waffle grid dimples across top
        for wx in (-0.016, 0.0, 0.016):
            _link(_rbox(f"sp_rib_{wx:.3f}", (0.003, 0.044, 0.002), (wx, 0, 0.0165), 0.0005), parent, _mat_fabric(f"sp_d_{wx}", "#24754d", rough=0.95))
        return True

    if name == "steel_travel_tumbler":
        # TALL BULKY brushed stainless steel insulated Yeti tumbler (`10.2 cm` tall!) — ZERO LABEL!
        m_st = mat_met("yeti_steel", "#cfd6de", rough=0.20)
        m_lid = mat_cer("yeti_lid", "#1c2026", rough=0.25, coat=0.45)
        prof = [(0.001, 0.001), (0.021, 0.001), (0.025, 0.026), (0.028, 0.094), (0.001, 0.094)]
        _link(_lathe("yeti_body", prof, segs=36), parent, m_st)
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.0285, depth=0.010, location=(0, 0, 0.098))
        _link(bpy.context.object, parent, m_lid)
        return True

    if name == "paper_coffee_cup":
        # SHORT COMPACT single-use kraft-sleeved espresso paper cup (`4.8 cm` short!) — ZERO LABEL!
        m_p = mat_cer("ecup_white", "#faf8f3", rough=0.68, coat=0.05)
        m_kr = mat_cer("ecup_kraft", "#b5854f", rough=0.82, coat=0.02)
        m_l = mat_cer("ecup_lid", "#ffffff", rough=0.30, coat=0.35)
        prof = [(0.001, 0.001), (0.016, 0.001), (0.021, 0.044), (0.001, 0.044)]
        _link(_lathe("ecup_body", prof, segs=32), parent, m_p)
        prof_s = [(0.0175, 0.012), (0.0205, 0.032), (0.0195, 0.032), (0.0168, 0.012)]
        _link(_lathe("ecup_sleeve", prof_s, segs=32), parent, m_kr)
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.0225, depth=0.007, location=(0, 0, 0.047))
        _link(bpy.context.object, parent, m_l)
        return True

    if name == "washable_bamboo_rounds":
        # TALL BULKY cream ceramic jar with wooden lid + stitched bamboo rounds (`7.6 cm` tall!) — ZERO LABEL!
        m_jar = mat_cer("bamb_jar", "#ebe3d5", rough=0.22, coat=0.65)
        m_wd = mat_wd("bamb_lid", "#b5864c", "#875f2e", rough=0.40)
        m_rd = _mat_fabric("bamb_cloth", "#6a9674", rough=0.92)
        prof = [(0.001, 0.001), (0.027, 0.001), (0.029, 0.008), (0.029, 0.068), (0.001, 0.068)]
        _link(_lathe("bamb_jar_m", prof, segs=36), parent, m_jar)
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.0295, depth=0.009, location=(0, 0, 0.072))
        _link(bpy.context.object, parent, m_wd)
        # Decorative sage cloth band around jar
        bpy.ops.mesh.primitive_torus_add(major_radius=0.0295, minor_radius=0.003, major_segments=32, minor_segments=8, location=(0, 0, 0.036))
        _link(bpy.context.object, parent, m_rd)
        return True

    if name == "disposable_cotton_pads":
        # SLIM FLAT COMPACT travel zip-pouch of white cotton pads with crisp blue zip strip & clean retail print!
        m_bag = mat_gls("cpad_pouch", "#eaf5ff", rough=0.16, trans=0.62)
        m_zip = mat_cer("cpad_zip", "#2b78bd", rough=0.35, coat=0.25)
        m_cot = _mat_fabric("cpad_cotton", "#ffffff", rough=0.95)
        _link(_rbox("cpad_sleeve", (0.050, 0.046, 0.022), (0, 0, 0.011), 0.005), parent, m_bag)
        # Blue resealable zip-lock seam along the back edge
        _link(_rbox("cpad_zip_bar", (0.051, 0.004, 0.004), (0, 0.022, 0.014), 0.001), parent, m_zip)
        # Stacked white round cotton pads visibly nestled inside!
        for cz in (0.006, 0.011, 0.016):
            bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.018, depth=0.004, location=(0, -0.002, cz))
            _link(bpy.context.object, parent, m_cot)
        ml = _lbl_mat(name)
        _label_plate("cpad_lbl_top", 0.040, 0.028, (0, -0.002, 0.0226), 0.0, parent, ml, _link, rot_x=0.0)
        return True

    if name == "rechargeable_nimh_dock":
        # BULKY 4-bay plug-in rechargeable charger dock (`5.8 cm` tall!) with 4 green NiMH batteries + glowing green charge LED! — ZERO LABEL!
        m_case = mat_cer("nimh_dock_wh", "#f4f6f8", rough=0.26, coat=0.45)
        m_cell = mat_cer("nimh_green", "#219653", rough=0.20, coat=0.60)
        m_tip = mat_met("nimh_tip", "#e2e6eb", rough=0.16)
        m_led = _mat_emissive("nimh_led", "#34eb74", strength=3.5)
        _link(_rbox("nimh_base", (0.068, 0.060, 0.034), (0, 0, 0.017), 0.005), parent, m_case)
        _link(_rbox("nimh_led_bar", (0.044, 0.004, 0.004), (0, -0.0305, 0.026), 0.001), parent, m_led)
        for bx in (-0.021, -0.007, 0.007, 0.021):
            bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.0058, depth=0.038, location=(bx, 0.004, 0.040))
            _link(bpy.context.object, parent, m_cell)
            bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.0028, depth=0.004, location=(bx, 0.004, 0.060))
            _link(bpy.context.object, parent, m_tip)
        return True

    if name == "alkaline_aa_pack":
        # SLIM FLAT COMPACT 4-pack of copper-top alkaline AA batteries lying flat (`1.8 cm` flat!)
        m_card = mat_cer("alk_card", "#1b1d21", rough=0.35, coat=0.25)
        m_cop = mat_met("alk_copper", "#d4792a", rough=0.22)
        m_blk = mat_cer("alk_body_b", "#181a1f", rough=0.24, coat=0.50)
        _link(_rbox("alk_base", (0.046, 0.038, 0.005), (0, 0, 0.0025), 0.001), parent, m_card)
        for bx in (-0.014, -0.0047, 0.0047, 0.014):
            bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.0044, depth=0.022, location=(bx, -0.002, 0.010))
            c = bpy.context.object; c.rotation_euler = (math.pi / 2.0, 0, 0); _link(c, parent, m_blk)
            bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.0045, depth=0.009, location=(bx, 0.010, 0.010))
            c2 = bpy.context.object; c2.rotation_euler = (math.pi / 2.0, 0, 0); _link(c2, parent, m_cop)
        _label_plate("alk_lbl", 0.042, 0.010, (0, -0.0195, 0.007), 0.0, parent, _lbl_mat(name), _link, rot_x=1.25)
        return True

    if name == "steel_mesh_infuser":
        # TINY COMPACT stainless steel mesh tea infuser ball (`3.6 cm` diameter!) with silver chain & clasp ring — ZERO LABEL!
        m_st = mat_met("tea_mesh_st", "#cfd6de", rough=0.24)
        m_rim = mat_met("tea_mesh_rim", "#aeb8c4", rough=0.18)
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.018, location=(0, 0, 0.019))
        _link(bpy.context.object, parent, m_st)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.0185, minor_radius=0.0022, major_segments=28, minor_segments=8, location=(0, 0, 0.019))
        _link(bpy.context.object, parent, m_rim)
        # Little curved hanging chain & hook tag
        bpy.ops.mesh.primitive_torus_add(major_radius=0.012, minor_radius=0.0014, major_segments=20, minor_segments=6, location=(0.022, -0.004, 0.010))
        _link(bpy.context.object, parent, m_st)
        return True

    if name == "paper_tea_pouches":
        # TALL BULKY retail carton of single-use paper tea bags (`7.8 cm` tall!) with two tea-bag tags draping over the top!
        m_bx = mat_cer("tea_carton", "#b87f3b", rough=0.62, coat=0.08)
        m_tg = mat_cer("tea_tag_w", "#faf7f0", rough=0.75)
        _link(_rbox("tea_box_m", (0.056, 0.050, 0.078), (0, 0, 0.039), 0.003), parent, m_bx)
        for tx in (-0.012, 0.012):
            _link(_rbox(f"tea_tag_{tx:.3f}", (0.010, 0.003, 0.014), (tx, -0.026, 0.074), 0.0008), parent, m_tg)
        ml = _lbl_mat(name)
        _label_plate("tea_lbl_f", 0.050, 0.056, (0, -0.0258, 0.038), 0.0, parent, ml, _link)
        _label_plate("tea_lbl_r", 0.044, 0.056, (0.0288, 0, 0.038), math.pi / 2.0, parent, ml, _link)
        return True

    # -----------------------------------------------------------------------
    # 7. S7 — FULL-SCALE LIFE-SIZE PERSONAL ITEMS (Spice Jar, Sunglasses+Keys, Serum, Remote, Headphones!)
    # -----------------------------------------------------------------------
    if name == "spice_jar_set":
        # Full-size clear glass spice jar (`10.8 cm` tall) filled with vibrant red paprika + natural cork stopper!
        m_g = mat_gls("paprika_glass", "#ffffff", rough=0.05, trans=0.85)
        m_sp = mat_cer("paprika_red", "#c43414", speckle_hex="#8f1f08", rough=0.85, coat=0.02)
        m_ck = mat_wd("paprika_cork", "#c99c63", "#9c703c", rough=0.88)
        prof = [(0.001, 0.001), (0.028, 0.001), (0.031, 0.010), (0.031, 0.084), (0.020, 0.096), (0.001, 0.096)]
        _link(_lathe("pap_glass", prof, segs=36), parent, m_g)
        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.027, depth=0.070, location=(0, 0, 0.040))
        _link(bpy.context.object, parent, m_sp)
        bpy.ops.mesh.primitive_cylinder_add(vertices=22, radius=0.019, depth=0.022, location=(0, 0, 0.102))
        _link(bpy.context.object, parent, m_ck)
        return True

    if name == "keys_and_sunglasses":
        # Full-size sculpted tortoiseshell SUNGLASSES (`13.0 cm` wide!) + gleaming BRASS HOUSE KEYRING!
        m_frm = mat_cer("sg_tortoise", "#4a2c14", speckle_hex="#1c0f06", rough=0.18, coat=0.82)
        m_lns = mat_cer("sg_lens", "#14181f", rough=0.06, coat=0.95)
        m_brs = mat_met("key_brass", "#d9a844", rough=0.18)
        for lx in (-0.032, 0.032):
            _link(_rbox(f"sg_f_{lx:.3f}", (0.048, 0.034, 0.022), (lx, -0.020, 0.015), 0.009), parent, m_frm)
            _link(_rbox(f"sg_l_{lx:.3f}", (0.040, 0.036, 0.016), (lx, -0.021, 0.015), 0.006), parent, m_lns)
        _link(_rbox("sg_bridge", (0.024, 0.010, 0.007), (0, -0.020, 0.020), 0.002), parent, m_frm)
        for ax in (-0.056, 0.056):
            _link(_rbox(f"sg_arm_{ax:.3f}", (0.007, 0.068, 0.010), (ax, 0.016, 0.017), 0.003), parent, m_frm)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.018, minor_radius=0.003, major_segments=24, minor_segments=8, location=(0.0, 0.028, 0.006))
        _link(bpy.context.object, parent, m_brs)
        for ky, rot in ((0.012, 0.35), (-0.008, -0.45)):
            k = _rbox(f"key_bl_{ky:.3f}", (0.044, 0.011, 0.004), (ky, 0.028, 0.006), 0.0012)
            k.rotation_euler = (0, 0, rot); _link(k, parent, m_brs)
        return True

    if name == "skincare_serum":
        # Full-size amber glass facial serum bottle (`10.8 cm` tall) with gold collar & black rubber squeeze pipette!
        m_amb = mat_gls("serum_amber", "#9c5518", rough=0.05, trans=0.68)
        m_blk = mat_cer("serum_dropper", "#1a1d22", rough=0.42, coat=0.20)
        m_gld = mat_met("serum_collar", "#d4a644", rough=0.18)
        prof = [(0.001, 0.001), (0.026, 0.001), (0.028, 0.008), (0.028, 0.072), (0.016, 0.084), (0.001, 0.084)]
        _link(_lathe("serum_bottle", prof, segs=36), parent, m_amb)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.0165, depth=0.013, location=(0, 0, 0.088))
        _link(bpy.context.object, parent, m_gld)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=18, ring_count=12, radius=0.011, location=(0, 0, 0.106))
        b = bpy.context.object; b.scale = (0.85, 0.85, 1.55); _link(b, parent, m_blk)
        return True

    if name == "tv_remote":
        # FULL-SIZE sleek matte-black TV remote control (`16.2 cm` long × `4.4 cm` wide!) — ZERO WHITE STICKER!
        m_blk = mat_cer("remote_matte", "#1a1e24", rough=0.40, coat=0.20)
        m_btn = mat_cer("remote_btn", "#4b5463", rough=0.38)
        m_red = mat_cer("remote_pwr", "#e02b2b", rough=0.22)
        m_blu = mat_cer("remote_ok", "#2a75c7", rough=0.25)
        _link(_rbox("remote_body", (0.044, 0.162, 0.016), (0, 0, 0.008), 0.005), parent, m_blk)
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.0055, depth=0.005, location=(-0.012, 0.062, 0.0165))
        _link(bpy.context.object, parent, m_red)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.014, minor_radius=0.003, major_segments=26, minor_segments=8, location=(0.0, 0.024, 0.0168))
        _link(bpy.context.object, parent, m_btn)
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.006, depth=0.0045, location=(0.0, 0.024, 0.0168))
        _link(bpy.context.object, parent, m_blu)
        for ry in (-0.008, -0.026, -0.044, -0.062):
            for rx in (-0.012, 0.0, 0.012):
                _link(_rbox(f"rbtn_{rx:.3f}_{ry:.3f}", (0.008, 0.008, 0.004), (rx, ry, 0.0165), 0.0015), parent, m_btn)
        return True

    if name == "over_ear_headphones":
        # FULL-SIZE sculpted matte-navy folded over-ear wireless headphones (`13.5 cm` wide!) — ZERO WHITE STICKER!
        m_hp = mat_cer("hp_navy", "#253042", rough=0.28, coat=0.48)
        m_pad = _mat_fabric("hp_leather", "#14171d", rough=0.62, sheen=0.25)
        m_stl = mat_met("hp_steel", "#cfd6de", rough=0.16)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.056, minor_radius=0.010, major_segments=36, minor_segments=14, location=(0, 0.008, 0.032))
        hb = bpy.context.object; hb.scale = (1.06, 0.96, 0.65); _link(hb, parent, m_hp)
        for sx in (-0.040, 0.040):
            bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.036, depth=0.030, location=(sx, -0.014, 0.018))
            c = bpy.context.object; c.rotation_euler = (0.20, 0.0, 0.0); _link(c, parent, m_hp)
            bpy.ops.mesh.primitive_torus_add(major_radius=0.028, minor_radius=0.010, major_segments=28, minor_segments=12, location=(sx, -0.012, 0.032))
            _link(bpy.context.object, parent, m_pad)
            _link(_rbox(f"hp_sl_{sx:.3f}", (0.010, 0.018, 0.007), (sx * 1.34, 0.004, 0.034), 0.002), parent, m_stl)
        return True

    return False
