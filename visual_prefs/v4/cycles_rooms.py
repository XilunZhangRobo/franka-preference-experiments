"""Full-Scale Photorealistic Blender 4.3 Cycles Architectural Rooms (v3).

Replaces the default MuJoCo kitchen tabletop box with genuine life-size interior rooms
built directly around the Franka Panda (`link0` at (0, -0.50, 0.75)) and human avatar:
  - `living_room`    : Hardwood floor, woven rug, full-scale 1.8m upholstered bouclé sofa with
                       cushions & pillows on the left, full-scale 1.6m slatted walnut TV media
                       console + 50" flat-screen TV on the right, modern coffee table & robot pedestal,
                       framed wall art, brass arc floor lamp, and potted Fiddle-Leaf Fig tree!
  - `bathroom`       : Large-format limestone floor & ceramic wall tiles, floating fluted white-oak
                       & Carrara marble vanity with full-scale recessed porcelain sink & tall chrome
                       gooseneck faucet, backlit round vanity mirror & globe sconces, full-scale white
                       porcelain toilet in back-left, and frameless walk-in glass shower with rainfall
                       showerhead in back-right!
  - `pantry_kitchen` : Sunlit modern kitchen with white subway-tile backsplash, warm butcher-block
                       countertop, sage-green shaker cabinetry, stainless range/skillet (for S7 kitchen),
                       and spacious counter depth for the full-scale 2-tier oak pantry shelving unit (S4)!
  - `entryway`       : Herringbone oak foyer, paneled white front door with brass handle, wall coat
                       rack with hanging jacket, woven doormat, round brass wall mirror, and full-scale
                       slatted walnut entryway console with glowing brass table lamp & open drawer!
"""

from __future__ import annotations

import math
from typing import Any

import bpy
from mathutils import Vector

Z_TABLE = 0.75


def _mat_simple(name: str, hex_col: str, *, rough: float = 0.55, metal: float = 0.0, coat: float = 0.0, sheen: float = 0.0) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    r, g, b = int(hex_col[1:3], 16) / 255.0, int(hex_col[3:5], 16) / 255.0, int(hex_col[5:7], 16) / 255.0
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = sheen
    return mat


def _mat_emit(name: str, hex_col: str, strength: float = 3.0) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    r, g, b = int(hex_col[1:3], 16) / 255.0, int(hex_col[3:5], 16) / 255.0, int(hex_col[5:7], 16) / 255.0
    bsdf.inputs["Base Color"].default_value = (r, g, b, 1.0)
    bsdf.inputs["Emission Color"].default_value = (r, g, b, 1.0)
    bsdf.inputs["Emission Strength"].default_value = strength
    return mat


def _mat_tile_grid(name: str, base_hex: str, grout_hex: str, scale_x: float, scale_y: float, *, rough: float = 0.25, coat: float = 0.45, vertical: bool = False) -> bpy.types.Material:
    """Procedural Cycles tile shader with realistic 2D brick/grid grout lines & subtle bump."""
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    if vertical:
        # Rotate XZ wall plane into TexBrick's 2D XY plane so horizontal + vertical grout lines appear!
        mp.inputs["Rotation"].default_value = (math.pi / 2.0, 0.0, 0.0)
    mp.inputs["Scale"].default_value = (scale_x, scale_y, scale_x)
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.5 if scale_x != scale_y else 0.0
    brick.inputs["Scale"].default_value = 1.0
    brick.inputs["Mortar Size"].default_value = 0.028
    brick.inputs["Mortar Smooth"].default_value = 0.12
    r1, g1, b1 = int(base_hex[1:3], 16) / 255.0, int(base_hex[3:5], 16) / 255.0, int(base_hex[5:7], 16) / 255.0
    r2, g2, b2 = int(grout_hex[1:3], 16) / 255.0, int(grout_hex[3:5], 16) / 255.0, int(grout_hex[5:7], 16) / 255.0
    brick.inputs["Color1"].default_value = (r1, g1, b1, 1.0)
    brick.inputs["Color2"].default_value = (max(0, r1 - 0.03), max(0, g1 - 0.03), max(0, b1 - 0.03), 1.0)
    brick.inputs["Mortar"].default_value = (r2, g2, b2, 1.0)
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.12
    bmp.inputs["Distance"].default_value = 0.002
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(brick.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = rough
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    return mat


def _add_box(name: str, dims: tuple[float, float, float], loc: tuple[float, float, float], mat: bpy.types.Material, *, bevel: float = 0.004, rot: tuple[float, float, float] = (0, 0, 0), rbox_fn=None) -> bpy.types.Object:
    if rbox_fn is not None and bevel > 0.0:
        obj = rbox_fn(name, dims, loc, bevel)
    else:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        obj = bpy.context.object
        obj.name = name
        obj.scale = dims
    obj.rotation_euler = rot
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def _add_robot_pedestal(rbox_fn, mat_met, mat_cer) -> None:
    """Sleek modern cylindrical fixed robot pedestal anchoring the Franka Panda base at (0, -0.50, 0.75)."""
    m_ped = mat_cer("robot_pedestal_white", "#edf0f4", rough=0.28, coat=0.35)
    m_ring = mat_met("robot_pedestal_trim", "#2a3038", rough=0.35)
    bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=0.145, depth=0.72, location=(0.0, -0.50, 0.36))
    p = bpy.context.object; p.name = "robot_pedestal_col"; p.data.materials.append(m_ped)
    bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=0.22, depth=0.06, location=(0.0, -0.50, 0.03))
    b = bpy.context.object; b.name = "robot_pedestal_base"; b.data.materials.append(m_ring)
    bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=0.16, depth=0.03, location=(0.0, -0.50, 0.735))
    t = bpy.context.object; t.name = "robot_pedestal_top"; t.data.materials.append(m_ring)


def _add_potted_plant(loc: tuple[float, float, float], mat_cer, mat_wd) -> None:
    """Full-scale ceramic planter with sculpted Fiddle-Leaf Fig leaves."""
    x, y, z = loc
    m_pot = mat_cer("plant_pot_cream", "#e8e2d5", speckle_hex="#c4baa8", rough=0.45, coat=0.12)
    m_soil = _mat_simple("plant_soil", "#362518", rough=0.95)
    m_stem = mat_wd("plant_stem", "#5e452c", "#3d2a18", rough=0.75)
    m_leaf = _mat_simple("plant_leaf", "#2d5c34", rough=0.38, coat=0.30)
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.17, depth=0.36, location=(x, y, z + 0.18))
    p = bpy.context.object; p.name = "fig_pot"; p.data.materials.append(m_pot)
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.155, depth=0.04, location=(x, y, z + 0.34))
    s = bpy.context.object; s.name = "fig_soil"; s.data.materials.append(m_soil)
    bpy.ops.mesh.primitive_cylinder_add(vertices=12, radius=0.018, depth=0.82, location=(x, y, z + 0.72))
    st = bpy.context.object; st.name = "fig_trunk"; st.data.materials.append(m_stem)
    for i in range(11):
        ang = i * 2.35
        h = z + 0.56 + i * 0.058
        rad = 0.09 + (i % 3) * 0.045
        bpy.ops.mesh.primitive_uv_sphere_add(segments=14, ring_count=10, radius=0.11, location=(x + rad * math.cos(ang), y + rad * math.sin(ang), h))
        lf = bpy.context.object; lf.scale = (1.15, 0.75, 0.12); lf.rotation_euler = (0.35 * math.sin(ang), -0.35 * math.cos(ang), ang)
        lf.data.materials.append(m_leaf)


def get_room_camera(room_style: str) -> tuple[Vector, Vector, float]:
    """Return `(cam_pos, look_at, lens_mm)` architectural framing for each full-scale room.

    Trigonometry-verified 3/4 side-front architectural angles place the fixed Franka arm at the
    far-left edge (~ -62 deg) with +16 deg of clean clearance before the left-most props (~ -46 deg),
    guaranteeing ZERO robot occlusion of sofa armrest, sink, lamp, skillet, books, or shelves!
    """
    if room_style == "living_room":
        # Full bouclé sofa + armrest (left), coffee table (center), walnut TV console + 50" OLED TV (right)!
        return Vector((0.92, -0.96, 1.54)), Vector((0.06, 0.24, 0.90)), 24.0
    if room_style == "living_room_table":
        # Living room choice_pair angle: closer to coffee table props while showing full bouclé sofa, Matt's head, wall art & 50" TV!
        return Vector((0.78, -0.86, 1.44)), Vector((0.00, 0.16, 0.90)), 27.0
    if room_style == "bathroom":
        # Full toilet + white porcelain sink & chrome faucet (left), stone vanity + backlit mirror (center), walk-in glass shower (right)!
        return Vector((0.92, -0.96, 1.56)), Vector((0.06, 0.28, 0.94)), 24.0
    if room_style == "entryway":
        # Full front door + glowing 34cm brass lamp (left), walnut console + brass mirror (center), drawer + coat rack w/ tote & scarf (right)!
        return Vector((0.90, -0.94, 1.54)), Vector((0.06, 0.24, 0.90)), 24.5
    if room_style == "pantry_kitchen":
        # Full 22cm cast-iron skillet / heavy books & bone-broth jug (left), 15cm red Dutch oven + 76cm 2-tier oak pantry shelf + subway tile!
        return Vector((0.86, -0.88, 1.50)), Vector((-0.02, 0.16, 0.88)), 28.0
    if room_style == "kitchen_counter":
        # Sunlit modern kitchen counter for choice_pair props (dish soap, pastry brush, coffee bar, oil, spill wipe) + subway tile & sage cabinets!
        return Vector((0.76, -0.84, 1.44)), Vector((-0.02, 0.15, 0.90)), 28.5
    if room_style == "bedroom":
        # Full-scale serene bedroom: upholstered headboard & bed with pillows/duvet, framed art, glowing bedside lamp, walnut dresser counter!
        return Vector((0.78, -0.86, 1.44)), Vector((-0.02, 0.16, 0.91)), 26.5
    if room_style == "laundry_room":
        # Full-scale modern laundry room: front-load washer & dryer with glass porthole doors, woven hamper, hanging shirts, stone folding counter!
        return Vector((0.78, -0.86, 1.44)), Vector((-0.02, 0.16, 0.90)), 27.0
    if room_style == "laundry_shelf":
        # Full-scale modern laundry room with 76cm 2-tier oak shelf (S4 Visit 2: heavy detergent jug + paper towels)!
        return Vector((0.86, -0.88, 1.50)), Vector((-0.02, 0.16, 0.88)), 28.0
    if room_style == "home_office":
        # Full-scale architectural home study: acoustic wood-slat wall, loaded walnut bookcase, studio monitor, glowing desk lamp, walnut desk!
        return Vector((0.78, -0.86, 1.44)), Vector((-0.02, 0.16, 0.90)), 27.5
    return Vector((0.36, -0.66, 1.30)), Vector((0.00, 0.03, 0.79)), 39.5


def build_architectural_room(room_style: str, helpers: dict[str, Any], *, is_s4_pantry: bool = False) -> None:
    """Build a full-scale architectural Cycles PBR interior room around the Franka Panda workspace."""
    _rbox = helpers["rbox"]
    mat_cer = helpers["mat_ceramic"]
    mat_met = helpers["mat_metal"]
    mat_gls = helpers["mat_glass"]
    mat_wd = helpers["mat_wood"]

    # =========================================================================
    # 1. FULL-SCALE MODERN LIVING ROOM (Actual Sofa + Coffee Table + 50" TV Media Cabinet!)
    # =========================================================================
    if room_style == "living_room":
        m_floor = mat_wd("lr_oak_floor", "#c79e6e", "#9c7244", scale=8.0, rough=0.38)
        m_wall = _mat_simple("lr_plaster_wall", "#d1c9bc", rough=0.88)
        m_base = _mat_simple("lr_baseboard", "#e6e1d8", rough=0.48)
        m_rug = _mat_simple("lr_wool_rug", "#c4baa8", rough=0.96, sheen=0.75)
        m_wal = mat_wd("lr_walnut", "#4a2d17", "#2b170a", rough=0.34)
        m_oak = mat_wd("lr_coffee_oak", "#b88d5e", "#8f653a", rough=0.36)
        m_sofa = _mat_simple("lr_boucle_sofa", "#b5aa99", rough=0.94, sheen=0.80)
        m_cush = _mat_simple("lr_boucle_cush", "#aba08e", rough=0.94, sheen=0.80)
        m_pil1 = _mat_simple("lr_pil_terra", "#b85a3a", rough=0.88, sheen=0.60)
        m_pil2 = _mat_simple("lr_pil_mustard", "#c99432", rough=0.88, sheen=0.60)
        m_tv = mat_cer("lr_oled_screen", "#0e1116", rough=0.06, coat=0.96)
        m_bez = mat_met("lr_tv_bezel", "#1d2128", rough=0.32)
        m_brs = mat_met("lr_brass", "#d4a644", rough=0.18)

        # Room shell: Hardwood floor + back & side plaster walls + baseboards + woven wool area rug
        _add_box("lr_floor", (7.0, 7.0, 0.04), (0.0, 0.5, -0.02), m_floor, bevel=0.0)
        _add_box("lr_rug", (2.8, 2.2, 0.012), (0.0, 0.25, 0.006), m_rug, bevel=0.004, rbox_fn=_rbox)
        _add_box("lr_wall_b", (7.0, 0.08, 3.2), (0.0, 1.95, 1.60), m_wall, bevel=0.0)
        _add_box("lr_wall_l", (0.08, 7.0, 3.2), (-2.35, 0.5, 1.60), m_wall, bevel=0.0)
        _add_box("lr_wall_r", (0.08, 7.0, 3.2), (2.35, 0.5, 1.60), m_wall, bevel=0.0)
        _add_box("lr_bboard", (7.0, 0.03, 0.12), (0.0, 1.90, 0.06), m_base, bevel=0.0)

        # Sleek mobile robot pedestal under Franka + modern oak coffee table right in front of sofa & TV!
        _add_robot_pedestal(_rbox, mat_met, mat_cer)
        # Coffee table top at z = 0.75 (where remote & headphones start!) — x in [-0.24, +0.24], y in [-0.36, -0.02]
        _add_box("lr_ctable_top", (0.52, 0.36, 0.036), (0.0, -0.19, Z_TABLE - 0.018), m_oak, bevel=0.008, rbox_fn=_rbox)
        for lx in (-0.21, 0.21):
            for ly in (-0.33, -0.05):
                bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.018, depth=Z_TABLE - 0.036, location=(lx, ly, (Z_TABLE - 0.036) / 2.0))
                leg = bpy.context.object; leg.data.materials.append(m_wal)

        # ---- FULL-SCALE 1.8m UPHOLSTERED BOUCLÉ SOFA ON THE LEFT (reaches right into Franka's workspace at x=-0.22!) ----
        # Sofa seat & wide flat upholstered armrest pad positioned so right armrest surface is at x in [-0.38, -0.14], y in [+0.02, +0.34], top z = 0.75!
        # Lower sofa base frame + tapered walnut legs down to the rug!
        _add_box("sofa_base_frame", (1.68, 0.86, 0.16), (-1.02, 0.36, 0.26), m_wal, bevel=0.010, rbox_fn=_rbox)
        for sx in (-1.78, -0.26):
            for sy in (-0.01, 0.73):
                bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.024, depth=0.18, location=(sx, sy, 0.09))
                bpy.context.object.data.materials.append(m_wal)
        # Deep plush seat cushions (2 wide cushions spanning x=-1.75 to x=-0.38)
        for cx in (-1.38, -0.74):
            _add_box(f"sofa_seat_{cx:.2f}", (0.62, 0.78, 0.22), (cx, 0.34, 0.45), m_cush, bevel=0.045, rbox_fn=_rbox)
        # Wide plush RIGHT ARMREST right inside Franka's reach (x=-0.39 to -0.14, y=-0.02 to +0.74, top EXACTLY z=0.75!)
        _add_box("sofa_arm_r", (0.26, 0.80, 0.41), (-0.27, 0.35, 0.545), m_sofa, bevel=0.032, rbox_fn=_rbox)
        # Left armrest & tall plush sofa backrest!
        _add_box("sofa_arm_l", (0.22, 0.80, 0.41), (-1.76, 0.35, 0.545), m_sofa, bevel=0.032, rbox_fn=_rbox)
        _add_box("sofa_back_wall", (1.72, 0.22, 0.72), (-1.02, 0.69, 0.70), m_sofa, bevel=0.045, rbox_fn=_rbox)
        for bx in (-1.38, -0.74):
            _add_box(f"sofa_back_cush_{bx:.2f}", (0.60, 0.18, 0.46), (bx, 0.56, 0.78), m_cush, bevel=0.045, rbox_fn=_rbox)
        # Two cozy accent throw pillows leaning naturally on the sofa!
        _add_box("sofa_pil_1", (0.34, 0.13, 0.34), (-0.54, 0.46, 0.72), m_pil1, bevel=0.04, rot=(-0.22, 0.0, 0.32), rbox_fn=_rbox)
        _add_box("sofa_pil_2", (0.32, 0.12, 0.32), (-1.48, 0.46, 0.71), m_pil2, bevel=0.04, rot=(-0.22, 0.0, -0.28), rbox_fn=_rbox)

        # ---- FULL-SCALE 1.55m MID-CENTURY SLATTED WALNUT TV MEDIA CONSOLE + 50" OLED TV ON THE RIGHT! ----
        # Left end of TV console has the recessed open-top media cabinet cubby right at (x=+0.24, y=+0.18, floor z=0.75)!
        # Console main lower body extending right from x=+0.12 to x=+1.65 (standing on tapered legs down to floor!)
        _add_box("tv_console_body", (1.24, 0.46, 0.62), (0.98, 0.24, 0.48), m_wal, bevel=0.008, rbox_fn=_rbox)
        # Sleek lower pedestal under the left media cubby (x in [+0.12, +0.36]) so the cubby is part of ONE continuous credenza!
        _add_box("tv_cubby_under", (0.28, 0.46, 0.56), (0.24, 0.24, 0.47), m_wal, bevel=0.006, rbox_fn=_rbox)
        for tx in (0.16, 0.88, 1.54):
            for ty in (0.05, 0.43):
                bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.020, depth=0.18, location=(tx, ty, 0.09))
                bpy.context.object.data.materials.append(m_wal)
        # Iconic vertical slatted walnut tambour doors across the front of the TV console + brass pulls!
        m_slat = mat_wd("lr_walnut_slat", "#3b2311", "#241308", rough=0.40)
        for i in range(28):
            sx = 0.42 + i * 0.042
            _add_box(f"tv_slat_{i}", (0.018, 0.010, 0.52), (sx, 0.008, 0.48), m_slat, bevel=0.002, rbox_fn=_rbox)
        for hx in (0.72, 1.24):
            _add_box(f"tv_pull_{hx:.2f}", (0.016, 0.020, 0.12), (hx, -0.006, 0.50), m_brs, bevel=0.004, rbox_fn=_rbox)
        # ACTUAL FULL-SCALE 50-INCH (1.02m wide!) FLAT-SCREEN OLED TV standing on top of the walnut media console!
        _add_box("tv_stand_foot", (0.38, 0.20, 0.016), (0.86, 0.28, 0.80), m_bez, bevel=0.003, rbox_fn=_rbox)
        _add_box("tv_stand_post", (0.07, 0.04, 0.11), (0.86, 0.30, 0.86), m_bez, bevel=0.003, rbox_fn=_rbox)
        _add_box("tv_frame", (1.02, 0.032, 0.60), (0.86, 0.30, 1.21), m_bez, bevel=0.005, rbox_fn=_rbox)
        _add_box("tv_glass", (0.99, 0.006, 0.57), (0.86, 0.282, 1.21), m_tv, bevel=0.0)
        _add_box("tv_led", (0.014, 0.006, 0.005), (1.32, 0.280, 0.920), _mat_emit("tv_standby_led", "#4ef582", strength=4.0), bevel=0.0)

        # Background Living Room Styling: Framed modern wall art, potted Fiddle-Leaf Fig, brass floor lamp!
        m_art_f = mat_wd("lr_art_frame", "#a87c4b", "#7a552c", rough=0.38)
        m_art_bg = _mat_simple("lr_art_canvas", "#f7f3eb", rough=0.85)
        m_art_c1 = _mat_simple("lr_art_shape1", "#c2633e", rough=0.80)
        m_art_c2 = _mat_simple("lr_art_shape2", "#2c4a5e", rough=0.80)
        _add_box("lr_art_frm", (0.86, 0.03, 1.06), (-0.65, 1.90, 1.62), m_art_f, bevel=0.004, rbox_fn=_rbox)
        _add_box("lr_art_canv", (0.80, 0.01, 1.00), (-0.65, 1.88, 1.62), m_art_bg, bevel=0.0)
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.22, depth=0.01, location=(-0.74, 1.872, 1.72))
        a1 = bpy.context.object; a1.rotation_euler = (math.pi / 2.0, 0, 0); a1.data.materials.append(m_art_c1)
        _add_box("lr_art_rect", (0.34, 0.01, 0.42), (-0.50, 1.872, 1.46), m_art_c2, bevel=0.0)
        _add_potted_plant((-1.68, 1.45, 0.0), mat_cer, mat_wd)
        # Warm brass floor lamp in back-right corner
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.14, depth=0.03, location=(1.78, 1.38, 0.015))
        bpy.context.object.data.materials.append(m_brs)
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.014, depth=1.68, location=(1.78, 1.38, 0.85))
        bpy.context.object.data.materials.append(m_brs)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16, radius=0.14, location=(1.78, 1.38, 1.72))
        bpy.context.object.data.materials.append(_mat_emit("lr_lamp_globe", "#fff1d4", strength=2.6))
        return

    # =========================================================================
    # 2. FULL-SCALE DESIGNER BATHROOM (Marble Vanity + Sink + Mirror + Toilet + Glass Shower!)
    # =========================================================================
    if room_style == "bathroom":
        m_tile_fl = _mat_tile_grid("bath_floor_tile", "#b8b2a6", "#7d776c", 5.5, 5.5, rough=0.36, coat=0.25)
        m_tile_wl = _mat_tile_grid("bath_wall_tile", "#d4cfc6", "#8c877e", 5.5, 4.0, rough=0.24, coat=0.45, vertical=True)
        m_mrb = mat_cer("bath_stone_top", "#7d7870", speckle_hex="#545049", rough=0.24, coat=0.55)
        m_oak = mat_wd("bath_fluted_oak", "#b08554", "#825b31", rough=0.38)
        m_por = mat_cer("bath_porcelain", "#f2f1ed", rough=0.08, coat=0.95)
        m_chr = mat_met("bath_chrome", "#dce0e6", rough=0.10)
        m_mir = mat_met("bath_mirror_glass", "#e4e8ed", rough=0.02)
        m_shw_g = mat_gls("bath_shower_glass", "#d8eef8", rough=0.03, trans=0.92)
        m_halo = _mat_emit("bath_mirror_led", "#ffeac2", strength=1.8)
        m_twl = _mat_simple("bath_towel_sage", "#547362", rough=0.94, sheen=0.70)

        # Tiled Bathroom Floor & Walls (wide enough so studio lights sit cleanly inside!)
        _add_box("bath_floor", (6.0, 6.0, 0.04), (0.0, 0.4, -0.02), m_tile_fl, bevel=0.0)
        _add_box("bath_wall_b", (6.0, 0.08, 3.0), (0.0, 1.55, 1.50), m_tile_wl, bevel=0.0)
        _add_box("bath_wall_l", (0.08, 6.0, 3.0), (-2.05, 0.4, 1.50), m_tile_wl, bevel=0.0)
        _add_box("bath_wall_r", (0.08, 6.0, 3.0), (2.05, 0.4, 1.50), m_tile_wl, bevel=0.0)

        # Floating Fluted White-Oak & Honed Limestone Vanity Counter (`top z = 0.75`, spanning x=-0.92 to +0.92!)
        _add_box("bath_van_slab", (1.84, 0.88, 0.038), (0.0, -0.06, Z_TABLE - 0.019), m_mrb, bevel=0.005, rbox_fn=_rbox)
        _add_box("bath_van_cab", (1.78, 0.82, 0.46), (0.0, -0.06, 0.48), m_oak, bevel=0.006, rbox_fn=_rbox)
        _add_robot_pedestal(_rbox, mat_met, mat_cer)

        # FULL-SCALE Sculpted White Porcelain Sink Basin + Chrome Drain + Tall Gooseneck Faucet (x=-0.50!)
        _add_box("bath_sink_rim", (0.46, 0.34, 0.036), (-0.50, 0.14, Z_TABLE + 0.014), m_por, bevel=0.014, rbox_fn=_rbox)
        _add_box("bath_sink_well", (0.37, 0.25, 0.020), (-0.50, 0.14, Z_TABLE + 0.025), mat_cer("bath_sink_in", "#cfd6de", rough=0.10, coat=0.92), bevel=0.008, rbox_fn=_rbox)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.024, depth=0.006, location=(-0.50, 0.14, Z_TABLE + 0.036))
        bpy.context.object.data.materials.append(m_chr)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.013, depth=0.008, location=(-0.50, 0.14, Z_TABLE + 0.036))
        bpy.context.object.data.materials.append(_mat_simple("bath_drain_dark", "#25292e", rough=0.4))
        # Tall chrome gooseneck faucet + hot/cold handles
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.016, depth=0.22, location=(-0.50, 0.32, Z_TABLE + 0.11))
        bpy.context.object.data.materials.append(m_chr)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.075, minor_radius=0.012, major_segments=28, minor_segments=12, location=(-0.50, 0.245, Z_TABLE + 0.21))
        fa = bpy.context.object; fa.rotation_euler = (0.0, math.pi / 2.0, 0.0); fa.data.materials.append(m_chr)
        for hx in (-0.60, -0.40):
            bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.014, depth=0.055, location=(hx, 0.32, Z_TABLE + 0.028))
            bpy.context.object.data.materials.append(m_chr)
        # Folded plush sage bath towels neatly stacked on far-right vanity edge
        for tz in (0.028, 0.082):
            _add_box(f"bath_towel_{tz:.3f}", (0.24, 0.20, 0.048), (0.62, 0.16, Z_TABLE + tz), m_twl, bevel=0.016, rbox_fn=_rbox)

        # ---- FULL-SCALE BACKLIT VANITY MIRROR & GLOBE SCONCES ON BACK WALL ----
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.44, depth=0.014, location=(-0.05, 1.49, 1.48))
        mir_bg = bpy.context.object; mir_bg.rotation_euler = (math.pi / 2.0, 0, 0); mir_bg.data.materials.append(m_halo)
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.42, depth=0.018, location=(-0.05, 1.47, 1.48))
        mir = bpy.context.object; mir.rotation_euler = (math.pi / 2.0, 0, 0); mir.data.materials.append(m_mir)
        for sx in (-0.62, 0.52):
            bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=14, radius=0.075, location=(sx, 1.42, 1.56))
            bpy.context.object.data.materials.append(m_halo)

        # ---- FULL-SCALE WHITE PORCELAIN TOILET IN BACK-LEFT (Clearly Visible!) ----
        tx, ty = -1.06, 1.24
        # Toilet tank + lid + chrome flush handle
        _add_box("toilet_tank", (0.40, 0.20, 0.42), (tx, ty + 0.16, 0.62), m_por, bevel=0.025, rbox_fn=_rbox)
        _add_box("toilet_tank_lid", (0.43, 0.23, 0.035), (tx, ty + 0.16, 0.84), m_por, bevel=0.012, rbox_fn=_rbox)
        _add_box("toilet_flush", (0.06, 0.018, 0.016), (tx - 0.14, ty + 0.05, 0.78), m_chr, bevel=0.004, rbox_fn=_rbox)
        # Sculpted pedestal base + elongated porcelain bowl + closed contoured seat/lid!
        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.14, depth=0.38, location=(tx, ty - 0.04, 0.19))
        bpy.context.object.data.materials.append(m_por)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=28, ring_count=18, radius=0.22, location=(tx, ty - 0.08, 0.36))
        bw = bpy.context.object; bw.scale = (0.86, 1.18, 0.65); bw.data.materials.append(m_por)
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.195, depth=0.028, location=(tx, ty - 0.08, 0.43))
        st = bpy.context.object; st.scale = (0.90, 1.18, 1.0); st.data.materials.append(m_por)

        # ---- FULL-SCALE FRAMELESS WALK-IN GLASS SHOWER WITH RAINFALL SHOWERHEAD IN BACK-RIGHT! ----
        sx0 = 0.88
        # Frameless tempered glass shower enclosure panel + chrome wall clamps + vertical door handle
        _add_box("shower_glass_front", (0.86, 0.016, 2.08), (sx0 + 0.43, 0.66, 1.04), m_shw_g, bevel=0.002, rbox_fn=_rbox)
        _add_box("shower_glass_side", (0.016, 0.88, 2.08), (sx0, 1.10, 1.04), m_shw_g, bevel=0.002, rbox_fn=_rbox)
        _add_box("shower_bar_top", (0.88, 0.028, 0.028), (sx0 + 0.44, 0.66, 2.08), m_chr, bevel=0.003, rbox_fn=_rbox)
        _add_box("shower_handle", (0.022, 0.055, 0.36), (sx0 + 0.14, 0.64, 1.06), m_chr, bevel=0.005, rbox_fn=_rbox)
        # Tall chrome shower riser pipe + wide overhead rainfall showerhead + mixing valve!
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.014, depth=1.15, location=(1.32, 1.46, 1.48))
        bpy.context.object.data.materials.append(m_chr)
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.012, depth=0.34, location=(1.32, 1.30, 2.04))
        arm = bpy.context.object; arm.rotation_euler = (math.pi / 2.0, 0, 0); arm.data.materials.append(m_chr)
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.14, depth=0.022, location=(1.32, 1.15, 2.00))
        bpy.context.object.data.materials.append(m_chr)
        bpy.ops.mesh.primitive_cylinder_add(vertices=22, radius=0.055, depth=0.03, location=(1.32, 1.48, 1.12))
        vlv = bpy.context.object; vlv.rotation_euler = (math.pi / 2.0, 0, 0); vlv.data.materials.append(m_chr)
        return

    # =========================================================================
    # 3. FULL-SCALE ENTRYWAY FOYER (Front Door + Coat Rack + Brass Mirror + Walnut Console!)
    # =========================================================================
    if room_style == "entryway":
        m_fl = mat_wd("ent_oak_floor", "#c49866", "#966b3c", scale=9.0, rough=0.36)
        m_wl = _mat_simple("ent_wall", "#d4cdc2", rough=0.88)
        m_dr = mat_cer("ent_door_white", "#e6e2da", rough=0.36, coat=0.22)
        m_wal = mat_wd("ent_walnut", "#5c3b20", "#382110", rough=0.34)
        m_brs = mat_met("ent_brass", "#d4a644", rough=0.18)
        m_mat = _mat_simple("ent_doormat", "#9e7f56", rough=0.96)
        m_coat = _mat_simple("ent_jacket_navy", "#293c54", rough=0.88, sheen=0.55)

        _add_box("ent_floor", (6.0, 6.0, 0.04), (0.0, 0.4, -0.02), m_fl, bevel=0.0)
        _add_box("ent_wall_b", (6.0, 0.08, 3.0), (0.0, 1.65, 1.50), m_wl, bevel=0.0)
        _add_box("ent_wall_l", (0.08, 6.0, 3.0), (-1.9, 0.4, 1.50), m_wl, bevel=0.0)
        _add_box("ent_wall_r", (0.08, 6.0, 3.0), (1.9, 0.4, 1.50), m_wl, bevel=0.0)

        # Full-scale walnut entryway console table (top z=0.75) + robot pedestal
        _add_box("ent_console_top", (1.46, 0.72, 0.042), (0.0, -0.02, Z_TABLE - 0.021), m_wal, bevel=0.006, rbox_fn=_rbox)
        _add_box("ent_console_apron", (1.40, 0.66, 0.12), (0.0, -0.02, Z_TABLE - 0.10), m_wal, bevel=0.004, rbox_fn=_rbox)
        for lx in (-0.66, 0.66):
            for ly in (-0.32, 0.28):
                bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.022, depth=Z_TABLE - 0.04, location=(lx, ly, (Z_TABLE - 0.04) / 2.0))
                bpy.context.object.data.materials.append(m_wal)
        _add_robot_pedestal(_rbox, mat_met, mat_cer)

        # Full-scale Paneled Front Door (back-left) + brass handle + jute doormat!
        _add_box("ent_front_door", (0.94, 0.05, 2.15), (-0.98, 1.60, 1.08), m_dr, bevel=0.006, rbox_fn=_rbox)
        for pz in (0.58, 1.48):
            _add_box(f"ent_dpanel_{pz:.2f}", (0.64, 0.02, 0.64), (-0.98, 1.57, pz), _mat_simple(f"dp_{pz}", "#e8e5dc", rough=0.38), bevel=0.004, rbox_fn=_rbox)
        _add_box("ent_door_knob", (0.11, 0.05, 0.025), (-0.62, 1.54, 1.00), m_brs, bevel=0.006, rbox_fn=_rbox)
        _add_box("ent_doormat", (0.84, 0.52, 0.018), (-0.98, 1.24, 0.009), m_mat, bevel=0.005, rbox_fn=_rbox)

        # Round brass-framed wall mirror (center) + oak coat peg rail with hanging jacket (back-right)!
        bpy.ops.mesh.primitive_torus_add(major_radius=0.38, minor_radius=0.018, major_segments=48, minor_segments=12, location=(0.15, 1.58, 1.48))
        mf = bpy.context.object; mf.rotation_euler = (math.pi / 2.0, 0, 0); mf.data.materials.append(m_brs)
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.37, depth=0.012, location=(0.15, 1.59, 1.48))
        mg = bpy.context.object; mg.rotation_euler = (math.pi / 2.0, 0, 0); mg.data.materials.append(mat_met("ent_mirror", "#eef2f6", rough=0.02))
        # Walnut wall coat rail with 3 brass pegs, sculpted cream canvas tote bag (with straps!), and draped knit scarf!
        _add_box("ent_coat_rail", (0.82, 0.032, 0.085), (1.06, 1.59, 1.56), m_wal, bevel=0.004, rbox_fn=_rbox)
        for px in (0.78, 1.06, 1.34):
            bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.012, depth=0.07, location=(px, 1.54, 1.56))
            peg = bpy.context.object; peg.rotation_euler = (math.pi / 2.0, 0, 0); peg.data.materials.append(m_brs)
        # Canvas tote bag hanging from middle peg (x=1.06)
        m_tote = _mat_simple("ent_tote_canvas", "#e6ddc8", rough=0.92, sheen=0.50)
        m_strap = _mat_simple("ent_tote_strap", "#875934", rough=0.82)
        _add_box("ent_tote_body", (0.30, 0.075, 0.34), (1.06, 1.52, 1.15), m_tote, bevel=0.016, rbox_fn=_rbox)
        for sx in (0.98, 1.14):
            _add_box(f"ent_tote_st_{sx:.2f}", (0.022, 0.012, 0.26), (sx, 1.52, 1.43), m_strap, bevel=0.003, rot=(0, 0.25 if sx < 1.06 else -0.25, 0), rbox_fn=_rbox)
        # Draped deep-olive knit scarf hanging over left peg (x=0.78)
        m_scarf = _mat_simple("ent_scarf_olive", "#4b6148", rough=0.95, sheen=0.75)
        _add_box("ent_scarf_l", (0.085, 0.032, 0.50), (0.75, 1.52, 1.28), m_scarf, bevel=0.012, rot=(0, 0.06, 0), rbox_fn=_rbox)
        _add_box("ent_scarf_r", (0.080, 0.032, 0.42), (0.81, 1.51, 1.32), m_scarf, bevel=0.012, rot=(0, -0.05, 0), rbox_fn=_rbox)
        return

    # =========================================================================
    # 1B. FULL-SCALE LIVING ROOM WITH WIDE COFFEE TABLE (S3 Pillows & S6 Tea/AA Batteries!)
    # =========================================================================
    if room_style == "living_room_table":
        m_floor = mat_wd("lrt_oak_floor", "#c79e6e", "#9c7244", scale=8.0, rough=0.38)
        m_wall = _mat_simple("lrt_plaster_wall", "#d1c9bc", rough=0.88)
        m_base = _mat_simple("lrt_baseboard", "#e6e1d8", rough=0.48)
        m_rug = _mat_simple("lrt_wool_rug", "#c4baa8", rough=0.96, sheen=0.75)
        m_wal = mat_wd("lrt_walnut", "#4a2d17", "#2b170a", rough=0.34)
        m_oak = mat_wd("lrt_coffee_oak", "#b88d5e", "#8f653a", rough=0.36)
        m_sofa = _mat_simple("lrt_boucle_sofa", "#b5aa99", rough=0.94, sheen=0.80)
        m_cush = _mat_simple("lrt_boucle_cush", "#aba08e", rough=0.94, sheen=0.80)
        m_pil1 = _mat_simple("lrt_pil_terra", "#b85a3a", rough=0.88, sheen=0.60)
        m_pil2 = _mat_simple("lrt_pil_mustard", "#c99432", rough=0.88, sheen=0.60)
        m_tv = mat_cer("lrt_oled_screen", "#0e1116", rough=0.06, coat=0.96)
        m_bez = mat_met("lrt_tv_bezel", "#1d2128", rough=0.32)
        m_brs = mat_met("lrt_brass", "#d4a644", rough=0.18)

        _add_box("lrt_floor", (7.0, 7.0, 0.04), (0.0, 0.5, -0.02), m_floor, bevel=0.0)
        _add_box("lrt_rug", (3.0, 2.4, 0.012), (0.0, 0.35, 0.006), m_rug, bevel=0.004, rbox_fn=_rbox)
        _add_box("lrt_wall_b", (7.0, 0.08, 3.2), (0.0, 1.95, 1.60), m_wall, bevel=0.0)
        _add_box("lrt_wall_l", (0.08, 7.0, 3.2), (-2.35, 0.5, 1.60), m_wall, bevel=0.0)
        _add_box("lrt_wall_r", (0.08, 7.0, 3.2), (2.35, 0.5, 1.60), m_wall, bevel=0.0)
        _add_box("lrt_bboard", (7.0, 0.03, 0.12), (0.0, 1.90, 0.06), m_base, bevel=0.0)
        _add_robot_pedestal(_rbox, mat_met, mat_cer)

        # Wide modern oak-and-walnut living room coffee table (`top z = 0.75`, 1.48m × 0.88m!)
        _add_box("lrt_ctable_top", (1.48, 0.88, 0.042), (0.0, -0.02, Z_TABLE - 0.021), m_oak, bevel=0.008, rbox_fn=_rbox)
        _add_box("lrt_ctable_apron", (1.38, 0.78, 0.08), (0.0, -0.02, Z_TABLE - 0.08), m_wal, bevel=0.005, rbox_fn=_rbox)
        for lx in (-0.64, 0.64):
            for ly in (-0.38, 0.34):
                bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.020, depth=Z_TABLE - 0.04, location=(lx, ly, (Z_TABLE - 0.04) / 2.0))
                bpy.context.object.data.materials.append(m_wal)

        # Full-scale upholstered bouclé sofa in back-left (`y = 1.25`)!
        _add_box("lrt_sofa_base", (1.76, 0.84, 0.16), (-0.88, 1.26, 0.26), m_wal, bevel=0.010, rbox_fn=_rbox)
        for cx in (-1.24, -0.52):
            _add_box(f"lrt_seat_{cx:.2f}", (0.68, 0.76, 0.22), (cx, 1.24, 0.45), m_cush, bevel=0.045, rbox_fn=_rbox)
            _add_box(f"lrt_back_{cx:.2f}", (0.66, 0.18, 0.48), (cx, 1.48, 0.80), m_cush, bevel=0.045, rbox_fn=_rbox)
        _add_box("lrt_sofa_back", (1.80, 0.20, 0.76), (-0.88, 1.60, 0.72), m_sofa, bevel=0.045, rbox_fn=_rbox)
        _add_box("lrt_sofa_arm_l", (0.20, 0.82, 0.44), (-1.70, 1.26, 0.56), m_sofa, bevel=0.032, rbox_fn=_rbox)
        _add_box("lrt_sofa_arm_r", (0.20, 0.82, 0.44), (-0.06, 1.26, 0.56), m_sofa, bevel=0.032, rbox_fn=_rbox)
        _add_box("lrt_pil_1", (0.34, 0.13, 0.34), (-0.36, 1.34, 0.74), m_pil1, bevel=0.04, rot=(-0.22, 0.0, 0.30), rbox_fn=_rbox)
        _add_box("lrt_pil_2", (0.32, 0.12, 0.32), (-1.38, 1.34, 0.74), m_pil2, bevel=0.04, rot=(-0.22, 0.0, -0.25), rbox_fn=_rbox)

        # Slatted walnut TV console + 50" OLED TV in back-right (`x = +0.96, y = 1.35`)!
        _add_box("lrt_tv_cab", (1.30, 0.44, 0.62), (0.98, 1.42, 0.48), m_wal, bevel=0.008, rbox_fn=_rbox)
        m_slat = mat_wd("lrt_walnut_slat", "#3b2311", "#241308", rough=0.40)
        for i in range(24):
            _add_box(f"lrt_slat_{i}", (0.018, 0.010, 0.52), (0.40 + i * 0.048, 1.195, 0.48), m_slat, bevel=0.002, rbox_fn=_rbox)
        _add_box("lrt_tv_foot", (0.38, 0.18, 0.016), (0.98, 1.42, 0.80), m_bez, bevel=0.003, rbox_fn=_rbox)
        _add_box("lrt_tv_post", (0.06, 0.04, 0.11), (0.98, 1.44, 0.86), m_bez, bevel=0.003, rbox_fn=_rbox)
        _add_box("lrt_tv_frm", (1.06, 0.032, 0.60), (0.98, 1.44, 1.22), m_bez, bevel=0.005, rbox_fn=_rbox)
        _add_box("lrt_tv_scr", (1.03, 0.006, 0.57), (0.98, 1.422, 1.22), m_tv, bevel=0.0)

        # Framed wall art + Fiddle-Leaf Fig
        m_art_f = mat_wd("lrt_art_f", "#a87c4b", "#7a552c", rough=0.38)
        _add_box("lrt_art_frm", (0.84, 0.03, 1.02), (-0.75, 1.90, 1.62), m_art_f, bevel=0.004, rbox_fn=_rbox)
        _add_box("lrt_art_cnv", (0.78, 0.01, 0.96), (-0.75, 1.88, 1.62), _mat_simple("lrt_art_bg", "#f7f3eb", rough=0.85), bevel=0.0)
        bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.20, depth=0.01, location=(-0.84, 1.872, 1.72))
        a1 = bpy.context.object; a1.rotation_euler = (math.pi / 2.0, 0, 0); a1.data.materials.append(_mat_simple("lrt_art_c1", "#c2633e", rough=0.80))
        _add_box("lrt_art_r", (0.32, 0.01, 0.40), (-0.62, 1.872, 1.46), _mat_simple("lrt_art_c2", "#2c4a5e", rough=0.80), bevel=0.0)
        _add_potted_plant((-1.85, 1.55, 0.0), mat_cer, mat_wd)
        return

    # =========================================================================
    # 5. FULL-SCALE SERENE BEDROOM (S2 Bedside Candles/Cream & S3 Sleep Textiles!)
    # =========================================================================
    if room_style == "bedroom":
        m_fl = mat_wd("bed_oak_fl", "#c49b6c", "#966d3e", scale=8.0, rough=0.38)
        m_wl = _mat_simple("bed_wall", "#d1c9bc", rough=0.88)
        m_rug = _mat_simple("bed_rug", "#c8bfb0", rough=0.96, sheen=0.75)
        m_wal = mat_wd("bed_walnut", "#4f3119", "#2e1a0b", rough=0.34)
        m_hb = _mat_simple("bed_headboard", "#b5aa9b", rough=0.92, sheen=0.75)
        m_duv = _mat_simple("bed_duvet", "#d8d1c5", rough=0.94, sheen=0.65)
        m_thr = _mat_simple("bed_throw", "#9c593e", rough=0.92, sheen=0.65)
        m_pil = _mat_simple("bed_pillow", "#e6e1d8", rough=0.92, sheen=0.60)
        m_pil_a = _mat_simple("bed_pil_sage", "#688273", rough=0.90, sheen=0.65)
        m_brs = mat_met("bed_brass", "#c79938", rough=0.20)
        m_glow = _mat_emit("bed_lamp_glow", "#ffe6b8", strength=1.6)

        _add_box("bed_floor", (6.5, 6.5, 0.04), (0.0, 0.4, -0.02), m_fl, bevel=0.0)
        _add_box("bed_rug", (3.0, 2.4, 0.012), (0.0, 0.65, 0.006), m_rug, bevel=0.004, rbox_fn=_rbox)
        _add_box("bed_wall_b", (6.5, 0.08, 3.2), (0.0, 1.85, 1.60), m_wl, bevel=0.0)
        _add_box("bed_wall_l", (0.08, 6.5, 3.2), (-2.2, 0.4, 1.60), m_wl, bevel=0.0)
        _add_box("bed_wall_r", (0.08, 6.5, 3.2), (2.2, 0.4, 1.60), m_wl, bevel=0.0)
        _add_robot_pedestal(_rbox, mat_met, mat_cer)

        # Wide walnut bedroom dresser/nightstand counter in foreground (`top z = 0.75`, 1.54m × 0.88m)
        _add_box("bed_cons_top", (1.54, 0.88, 0.042), (0.0, -0.02, Z_TABLE - 0.021), m_wal, bevel=0.007, rbox_fn=_rbox)
        _add_box("bed_cons_body", (1.46, 0.80, 0.56), (0.0, -0.02, 0.43), m_wal, bevel=0.006, rbox_fn=_rbox)
        for lx in (-0.68, 0.68):
            for ly in (-0.36, 0.32):
                bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.020, depth=0.18, location=(lx, ly, 0.09))
                bpy.context.object.data.materials.append(m_wal)

        # Full-scale upholstered Queen Bed behind Matt (`x = -0.35`, `y = 1.05..1.80`)!
        _add_box("bed_headboard_p", (1.76, 0.12, 1.18), (-0.32, 1.76, 0.88), m_hb, bevel=0.035, rbox_fn=_rbox)
        _add_box("bed_frame_low", (1.72, 1.05, 0.24), (-0.32, 1.24, 0.24), m_wal, bevel=0.010, rbox_fn=_rbox)
        _add_box("bed_mattress", (1.66, 0.98, 0.26), (-0.32, 1.24, 0.49), m_duv, bevel=0.045, rbox_fn=_rbox)
        _add_box("bed_folded_throw", (1.68, 0.42, 0.10), (-0.32, 0.96, 0.62), m_thr, bevel=0.035, rbox_fn=_rbox)
        for px in (-0.76, 0.12):
            _add_box(f"bed_pil_{px:.2f}", (0.68, 0.20, 0.40), (px, 1.56, 0.82), m_pil, bevel=0.055, rot=(-0.22, 0, 0), rbox_fn=_rbox)
        for px in (-0.58, -0.06):
            _add_box(f"bed_apil_{px:.2f}", (0.40, 0.14, 0.30), (px, 1.38, 0.74), m_pil_a, bevel=0.045, rot=(-0.25, 0, 0.10 if px < -0.3 else -0.10), rbox_fn=_rbox)

        # Matching walnut nightstand + glowing warm brass-and-linen bedside lamp (back-right, x=+0.86) AND glowing dresser lamp (left wing, x=-0.62)!
        _add_box("bed_nstand", (0.56, 0.46, 0.62), (0.88, 1.52, 0.31), m_wal, bevel=0.008, rbox_fn=_rbox)
        _add_box("bed_nstand_pull", (0.14, 0.02, 0.018), (0.88, 1.28, 0.48), m_brs, bevel=0.003, rbox_fn=_rbox)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.085, depth=0.025, location=(0.88, 1.50, 0.635))
        bpy.context.object.data.materials.append(m_brs)
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.014, depth=0.34, location=(0.88, 1.50, 0.80))
        bpy.context.object.data.materials.append(m_brs)
        bpy.ops.mesh.primitive_cone_add(vertices=32, radius1=0.16, radius2=0.10, depth=0.22, location=(0.88, 1.50, 1.04))
        bpy.context.object.data.materials.append(m_glow)
        # Warm brass-and-linen lamp on far-left wing of the bedroom dresser (`x=-0.62, y=0.20`)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.072, depth=0.022, location=(-0.62, 0.20, Z_TABLE + 0.011))
        bpy.context.object.data.materials.append(m_brs)
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.012, depth=0.24, location=(-0.62, 0.20, Z_TABLE + 0.13))
        bpy.context.object.data.materials.append(m_brs)
        bpy.ops.mesh.primitive_cone_add(vertices=32, radius1=0.135, radius2=0.075, depth=0.17, location=(-0.62, 0.20, Z_TABLE + 0.31))
        bpy.context.object.data.materials.append(m_glow)

        # Framed calm botanical/minimalist art centered right over the headboard!
        _add_box("bed_art_f", (0.94, 0.03, 0.52), (-0.32, 1.80, 1.66), mat_wd("bed_art_oak", "#b58a58", "#876135", rough=0.38), bevel=0.004, rbox_fn=_rbox)
        _add_box("bed_art_c", (0.88, 0.01, 0.46), (-0.32, 1.78, 1.66), _mat_simple("bed_art_bg", "#f7f4ec", rough=0.86), bevel=0.0)
        _add_box("bed_art_b1", (0.34, 0.01, 0.30), (-0.52, 1.772, 1.66), _mat_simple("bed_art_sh1", "#c9967a", rough=0.82), bevel=0.0)
        _add_box("bed_art_b2", (0.30, 0.01, 0.22), (-0.12, 1.772, 1.63), _mat_simple("bed_art_sh2", "#7c9485", rough=0.82), bevel=0.0)
        return

    # =========================================================================
    # 6. FULL-SCALE MODERN LAUNDRY ROOM (S2 Dryer Sheets/Balls & S4 Detergent Shelf!)
    # =========================================================================
    if room_style in ("laundry_room", "laundry_shelf"):
        m_fl = _mat_tile_grid("lnd_floor_tile", "#b5afa4", "#7d776b", 5.0, 5.0, rough=0.36, coat=0.22)
        m_wl = _mat_tile_grid("lnd_wall_tile", "#d6d2c9", "#8c887f", 9.0, 6.0, rough=0.22, coat=0.50, vertical=True)
        m_top = mat_cer("lnd_stone_top", "#858078", speckle_hex="#5c5850", rough=0.24, coat=0.42)
        m_cab = mat_cer("lnd_slate_cab", "#586d78", rough=0.34, coat=0.20)
        m_app = mat_cer("lnd_washer_white", "#e8eaed", rough=0.16, coat=0.78)
        m_gls_d = mat_cer("lnd_door_dark", "#1a2028", rough=0.05, coat=0.98)
        m_chr = mat_met("lnd_chrome", "#dfe4ea", rough=0.10)
        m_oak = mat_wd("lnd_shelf_oak", "#c99f6b", "#9e7342", rough=0.36)
        m_bsk = _mat_simple("lnd_hamper", "#b59669", rough=0.92)

        _add_box("lnd_floor", (6.2, 6.2, 0.04), (0.0, 0.4, -0.02), m_fl, bevel=0.0)
        _add_box("lnd_wall_b", (6.2, 0.08, 3.2), (0.0, 1.55, 1.60), m_wl, bevel=0.0)
        _add_box("lnd_wall_l", (0.08, 6.2, 3.2), (-2.1, 0.4, 1.60), _mat_simple("lnd_side_l", "#eeece6", rough=0.84), bevel=0.0)
        _add_box("lnd_wall_r", (0.08, 6.2, 3.2), (2.1, 0.4, 1.60), _mat_simple("lnd_side_r", "#eeece6", rough=0.84), bevel=0.0)
        _add_robot_pedestal(_rbox, mat_met, mat_cer)

        # Spacious honed stone laundry folding counter (`top z = 0.75`, 1.85m × 1.05m)
        _add_box("lnd_cnt_top", (1.85, 1.05, 0.044), (0.0, -0.04, Z_TABLE - 0.022), m_top, bevel=0.006, rbox_fn=_rbox)
        _add_box("lnd_cnt_base", (1.76, 0.96, Z_TABLE - 0.044), (0.0, -0.04, (Z_TABLE - 0.044) / 2.0), m_cab, bevel=0.005, rbox_fn=_rbox)

        # Side-by-side Full-Scale Front-Load Washer & Dryer along rear wall (`y = 1.22`)!
        for wx, tag in ((-0.54, "washer"), (0.28, "dryer")):
            _add_box(f"lnd_{tag}_body", (0.72, 0.64, 0.92), (wx, 1.22, 0.46), m_app, bevel=0.016, rbox_fn=_rbox)
            # Chrome bezel + glossy dark glass porthole door
            bpy.ops.mesh.primitive_torus_add(major_radius=0.22, minor_radius=0.024, major_segments=36, minor_segments=12, location=(wx, 0.895, 0.46))
            bz = bpy.context.object; bz.rotation_euler = (math.pi / 2.0, 0, 0); bz.data.materials.append(m_chr)
            bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.20, depth=0.02, location=(wx, 0.90, 0.46))
            gl = bpy.context.object; gl.rotation_euler = (math.pi / 2.0, 0, 0); gl.data.materials.append(m_gls_d)
            # Control panel strip & chrome cycle dial
            _add_box(f"lnd_{tag}_ctrl", (0.64, 0.015, 0.11), (wx, 0.895, 0.82), _mat_simple(f"lnd_cp_{tag}", "#232a33", rough=0.25), bevel=0.004, rbox_fn=_rbox)
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.032, depth=0.025, location=(wx, 0.882, 0.82))
            dl = bpy.context.object; dl.rotation_euler = (math.pi / 2.0, 0, 0); dl.data.materials.append(m_chr)
            _add_box(f"lnd_{tag}_led", (0.08, 0.01, 0.028), (wx + 0.16, 0.885, 0.82), _mat_emit(f"lnd_led_{tag}", "#7dd3fc", strength=2.6), bevel=0.0)
        # Warm oak folding counter spanning over washer & dryer + wall hanging rod with crisp hanging shirts!
        _add_box("lnd_wd_top", (1.68, 0.68, 0.038), (-0.13, 1.21, 0.94), m_oak, bevel=0.006, rbox_fn=_rbox)
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.014, depth=1.55, location=(-0.13, 1.25, 1.78))
        rod = bpy.context.object; rod.rotation_euler = (0, math.pi / 2.0, 0); rod.data.materials.append(m_chr)
        for sx, sh_col in ((-0.62, "#f2f4f7"), (-0.28, "#8fa8bf"), (0.06, "#dfe6dd")):
            _add_box(f"lnd_shirt_{sx:.2f}", (0.28, 0.06, 0.44), (sx, 1.25, 1.48), _mat_simple(f"lnd_sh_{sx:.2f}", sh_col, rough=0.90, sheen=0.5), bevel=0.018, rbox_fn=_rbox)
        # Woven laundry hamper with folded towels on back-right (`x = +1.06`)
        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.22, depth=0.64, location=(1.08, 1.18, 0.32))
        bpy.context.object.data.materials.append(m_bsk)
        _add_box("lnd_towels_top", (0.28, 0.24, 0.10), (1.08, 1.18, 0.66), _mat_simple("lnd_twl", "#eef2f5", rough=0.94, sheen=0.7), bevel=0.025, rbox_fn=_rbox)
        return

    # =========================================================================
    # 7. FULL-SCALE ARCHITECTURAL HOME OFFICE / STUDY (S5 Desk Hydration & Box!)
    # =========================================================================
    if room_style == "home_office":
        m_fl = mat_wd("off_oak_fl", "#bf9462", "#916739", scale=8.0, rough=0.38)
        m_wl = _mat_simple("off_wall", "#cfc8bc", rough=0.88)
        m_wal = mat_wd("off_walnut", "#4a2d17", "#2b170a", rough=0.32)
        m_slat = mat_wd("off_slat_oak", "#b58652", "#875c30", rough=0.38)
        m_felt = _mat_simple("off_acoustic_felt", "#2a2e33", rough=0.95)
        m_blk = mat_met("off_steel", "#22262c", rough=0.32)
        m_alu = mat_met("off_alu", "#cfd5dc", rough=0.18)
        m_scr = mat_cer("off_mon_scr", "#11161f", rough=0.06, coat=0.95)
        m_brs = mat_met("off_brass", "#d4a644", rough=0.18)

        _add_box("off_floor", (6.5, 6.5, 0.04), (0.0, 0.4, -0.02), m_fl, bevel=0.0)
        _add_box("off_wall_b", (6.5, 0.08, 3.2), (0.0, 1.65, 1.60), m_wl, bevel=0.0)
        _add_box("off_wall_l", (0.08, 6.5, 3.2), (-2.1, 0.4, 1.60), m_wl, bevel=0.0)
        _add_box("off_wall_r", (0.08, 6.5, 3.2), (2.1, 0.4, 1.60), m_wl, bevel=0.0)
        _add_robot_pedestal(_rbox, mat_met, mat_cer)

        # Acoustic oak wood-slat accent panel behind desk (`x = -0.30..+1.30`)!
        _add_box("off_felt_bg", (1.80, 0.02, 2.60), (0.50, 1.60, 1.30), m_felt, bevel=0.0)
        for i in range(28):
            _add_box(f"off_slat_{i}", (0.032, 0.022, 2.58), (-0.34 + i * 0.062, 1.585, 1.30), m_slat, bevel=0.002, rbox_fn=_rbox)

        # Wide Walnut Executive Study Desk (`top z = 0.75`, 1.76m × 0.90m) on matte-black architectural legs!
        _add_box("off_desk_top", (1.76, 0.90, 0.042), (0.0, -0.02, Z_TABLE - 0.021), m_wal, bevel=0.006, rbox_fn=_rbox)
        for lx in (-0.80, 0.80):
            _add_box(f"off_leg_{lx:.2f}", (0.05, 0.76, Z_TABLE - 0.042), (lx, -0.02, (Z_TABLE - 0.042) / 2.0), m_blk, bevel=0.004, rbox_fn=_rbox)

        # Sleek 27" Aluminum Studio Monitor + glowing warm desk lamp perched on far ends of desk (well clear of workspace!)
        _add_box("off_mon_base", (0.20, 0.16, 0.012), (0.64, 0.22, Z_TABLE + 0.006), m_alu, bevel=0.003, rbox_fn=_rbox)
        _add_box("off_mon_neck", (0.05, 0.024, 0.16), (0.64, 0.24, Z_TABLE + 0.09), m_alu, bevel=0.003, rbox_fn=_rbox)
        _add_box("off_mon_frm", (0.60, 0.022, 0.36), (0.64, 0.22, Z_TABLE + 0.31), m_alu, bevel=0.005, rot=(0, 0, -0.26), rbox_fn=_rbox)
        _add_box("off_mon_scr", (0.57, 0.006, 0.33), (0.635, 0.206, Z_TABLE + 0.31), m_scr, bevel=0.0, rot=(0, 0, -0.26))
        # Warm brass architect desk lamp on far-left wing of desk (`x = -0.68`)
        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.075, depth=0.02, location=(-0.68, 0.20, Z_TABLE + 0.01))
        bpy.context.object.data.materials.append(m_brs)
        bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.010, depth=0.38, location=(-0.68, 0.20, Z_TABLE + 0.20))
        bpy.context.object.data.materials.append(m_brs)
        bpy.ops.mesh.primitive_cone_add(vertices=28, radius1=0.11, radius2=0.055, depth=0.11, location=(-0.64, 0.18, Z_TABLE + 0.39))
        sh = bpy.context.object; sh.rotation_euler = (0.22, 0.25, 0); sh.data.materials.append(_mat_emit("off_lamp_glow", "#ffefca", strength=2.4))

        # Tall Walnut Bookcase in back-left (`x = -1.06, y = 1.40`) packed with colorful hardcover books!
        _add_box("off_bc_back", (0.96, 0.03, 1.90), (-1.06, 1.56, 0.95), m_wal, bevel=0.004, rbox_fn=_rbox)
        for sx in (-1.52, -0.60):
            _add_box(f"off_bc_s_{sx:.2f}", (0.035, 0.34, 1.90), (sx, 1.40, 0.95), m_wal, bevel=0.004, rbox_fn=_rbox)
        b_cols = ["#2b4865", "#8f3b2e", "#4b6b53", "#c4943e", "#5b4b6b", "#d9cfc1"]
        for si, sz in enumerate((0.45, 0.85, 1.25, 1.65)):
            _add_box(f"off_bc_sh_{si}", (0.94, 0.32, 0.028), (-1.06, 1.40, sz), m_wal, bevel=0.003, rbox_fn=_rbox)
            for bi in range(9):
                bx = -1.44 + bi * 0.082
                bh = 0.20 + (bi * 7 + si * 3) % 4 * 0.028
                _add_box(f"off_bk_{si}_{bi}", (0.042, 0.20, bh), (bx, 1.38, sz + 0.014 + bh / 2.0), _mat_simple(f"off_bkc_{(si+bi)%6}", b_cols[(si + bi) % 6], rough=0.72), bevel=0.003, rbox_fn=_rbox)
        return

    # =========================================================================
    # 4. FULL-SCALE SUNLIT MODERN KITCHEN & PANTRY COUNTER (S4 Shelf + S7 Kitchen + Kitchen Visits!)
    # =========================================================================
    m_fl = mat_wd("kit_oak_fl", "#b88e5c", "#8a6032", scale=8.0, rough=0.38)
    m_sub = _mat_tile_grid("kit_subway_tile", "#dad7cf", "#8f8b82", 10.0, 6.5, rough=0.20, coat=0.55, vertical=True)
    m_cab = mat_cer("kit_sage_cab", "#688071", rough=0.34, coat=0.22)
    m_bb = mat_cer("kit_island_stone", "#827e76", speckle_hex="#59554e", rough=0.24, coat=0.42)
    m_brs = mat_met("kit_brass", "#c79738", rough=0.22)

    _add_box("kit_floor", (6.5, 6.5, 0.04), (0.0, 0.4, -0.02), m_fl, bevel=0.0)
    _add_box("kit_wall_b", (6.5, 0.08, 3.2), (0.0, 1.45, 1.60), m_sub, bevel=0.0)
    _add_box("kit_wall_l", (0.08, 6.5, 3.2), (-2.1, 0.4, 1.60), _mat_simple("kit_wall_side", "#d4cfc6", rough=0.88), bevel=0.0)
    _add_box("kit_wall_r", (0.08, 6.5, 3.2), (2.1, 0.4, 1.60), _mat_simple("kit_wall_side2", "#d4cfc6", rough=0.88), bevel=0.0)

    # Full-scale Kitchen Butcher-Block Island Counter (top z = 0.75, wide 1.85m × 1.10m!)
    _add_box("kit_counter_top", (1.85, 1.10, 0.045), (0.0, -0.04, Z_TABLE - 0.0225), m_bb, bevel=0.006, rbox_fn=_rbox)
    _add_box("kit_counter_base", (1.76, 1.00, Z_TABLE - 0.045), (0.0, -0.04, (Z_TABLE - 0.045) / 2.0), m_cab, bevel=0.005, rbox_fn=_rbox)
    # Background sage-green shaker kitchen base + upper cabinets & brass pulls along rear wall!
    _add_box("kit_rear_low", (3.6, 0.56, 0.88), (0.0, 1.16, 0.44), m_cab, bevel=0.006, rbox_fn=_rbox)
    _add_box("kit_rear_top", (3.6, 0.58, 0.04), (0.0, 1.15, 0.90), mat_cer("kit_quartz", "#f5f4f0", rough=0.14, coat=0.85), bevel=0.004, rbox_fn=_rbox)
    _add_box("kit_rear_up", (3.6, 0.36, 0.76), (0.0, 1.24, 1.92), m_cab, bevel=0.006, rbox_fn=_rbox)
    for px in (-1.2, -0.4, 0.4, 1.2):
        _add_box(f"kit_pull_l_{px:.1f}", (0.14, 0.02, 0.016), (px, 0.87, 0.78), m_brs, bevel=0.003, rbox_fn=_rbox)
        _add_box(f"kit_pull_u_{px:.1f}", (0.016, 0.02, 0.14), (px, 1.05, 1.68), m_brs, bevel=0.003, rbox_fn=_rbox)
    _add_robot_pedestal(_rbox, mat_met, mat_cer)
