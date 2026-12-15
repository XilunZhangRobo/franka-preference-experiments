"""Bespoke Blender 4.3 Cycles PBR Sculpted Assets & Crisp Printed Packaging Labels
for the Zero-Overlap Dairy-Free / Lactose-Intolerance Study:
  - Teaching 1: Morning Coffee (Whole Milk carton vs. Oat Milk carton)
  - Teaching 2: Afternoon Crackers (Cheddar Cheese wedge vs. Hummus bowl)
  - Teaching 3: Breakfast Granola & Berries (Greek Yogurt tub vs. Coconut Yogurt tub)
  - Target Task: Belgian Waffle Brunch (Whipped Cream can vs. Maple Syrup jug;
                 Vanilla Ice Cream bowl vs. Berry Sorbet bowl)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Matrix, Vector
from PIL import Image, ImageDraw, ImageFont

LABEL_CACHE_DIR = Path("/tmp/franka_dairy_labels_v1")


def _font(size: int, bold: bool = True):
    cands = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for c in cands:
        if Path(c).is_file():
            return ImageFont.truetype(c, size)
    return ImageFont.load_default()


def _make_label_png(
    key: str,
    title_top: str,
    title_bot: str,
    *,
    bg: str,
    band: str,
    fg: str,
    accent: str,
    subtitle: str = "",
) -> Path:
    """Generate a high-contrast, VLM-friendly studio product label PNG for UV-mapped packaging."""
    LABEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = LABEL_CACHE_DIR / f"{key}_v2.png"
    w, h = 512, 512
    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)
    # Clean crisp top & bottom color-coded border bars (compact so text gets max real estate!)
    d.rectangle((0, 0, w, 54), fill=band)
    d.rectangle((0, h - 42, w, h), fill=band)
    d.rectangle((0, 54, w, 64), fill=accent)
    d.rectangle((0, h - 50, w, h - 42), fill=accent)

    def _fit_font(text: str, max_px: int, max_w: int = 468):
        sz = max_px
        while sz >= 40:
            fnt = _font(sz, bold=True)
            bx0, by0, bx1, by1 = d.textbbox((0, 0), text, font=fnt)
            if (bx1 - bx0) <= max_w:
                return fnt
            sz -= 6
        return _font(40, bold=True)

    if title_top and title_bot:
        f_top = _fit_font(title_top, 118)
        f_bot = _fit_font(title_bot, 108)
        rows = [(title_top, f_top, 185, fg), (title_bot, f_bot, 325, fg)]
    else:
        txt = title_top or title_bot
        rows = [(txt, _fit_font(txt, 132), 255, fg)]

    for text, fnt, y_c, col in rows:
        bx0, by0, bx1, by1 = d.textbbox((0, 0), text, font=fnt)
        tw, th = bx1 - bx0, by1 - by0
        d.text(((w - tw) / 2, y_c - th / 2 - by0 * 0.35), text, fill=col, font=fnt)

    img.save(path)
    return path


def _make_lid_png(key: str, line1: str, line2: str, *, bg: str, fg: str, ring: str) -> Path:
    """Generate a high-contrast circular lid label PNG so top-down/3/4 views read effortlessly."""
    LABEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = LABEL_CACHE_DIR / f"{key}_lid_v2.png"
    s = 512
    img = Image.new("RGB", (s, s), bg)
    d = ImageDraw.Draw(img)
    d.ellipse((18, 18, s - 18, s - 18), outline=ring, width=22, fill=bg)

    def _fit(txt: str, max_px: int):
        sz = max_px
        while sz >= 36:
            fnt = _font(sz, bold=True)
            bx0, _, bx1, _ = d.textbbox((0, 0), txt, font=fnt)
            if (bx1 - bx0) <= 370:
                return fnt
            sz -= 6
        return _font(36, bold=True)

    for txt, yc, mx in ((line1, 195, 92), (line2, 305, 84)):
        fnt = _fit(txt, mx)
        bx0, by0, bx1, by1 = d.textbbox((0, 0), txt, font=fnt)
        d.text(((s - (bx1 - bx0)) / 2, yc - (by1 - by0) / 2 - by0 * 0.3), txt, fill=fg, font=fnt)
    img.save(path)
    return path


def _top_disc_label(
    name: str,
    radius: float,
    z: float,
    rot_z: float,
    parent: bpy.types.Object,
    mat: bpy.types.Material,
    link_fn: Any,
    segs: int = 36,
) -> bpy.types.Object:
    """Flat circular UV-mapped label disc (e.g., printed yogurt tub lid facing camera)."""
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    ring_v = []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        ring_v.append(bm.verts.new((radius * math.cos(a), radius * math.sin(a), z)))
    f = bm.faces.new(ring_v)
    for loop, i in zip(f.loops, range(segs)):
        a = 2.0 * math.pi * i / segs
        loop[uv].uv = (0.5 + 0.49 * math.cos(a), 0.5 + 0.49 * math.sin(a))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    obj.rotation_euler = (0.0, 0.0, rot_z)
    link_fn(obj, parent, mat)
    return obj


def _mat_label(
    name: str,
    png_path: Path,
    *,
    rough: float = 0.36,
    coat: float = 0.25,
) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(png_path), check_existing=True)
    bsdf.inputs["Roughness"].default_value = rough
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _label_plate(
    name: str,
    width: float,
    height: float,
    loc: tuple[float, float, float],
    rot_z: float,
    parent: bpy.types.Object,
    mat: bpy.types.Material,
    link_fn: Any,
    rot_x: float = math.pi / 2.0,
) -> bpy.types.Object:
    """Create a crisp UV-mapped flat label quad facing outward from a carton/box."""
    bm = bmesh.new()
    hw, hh = width * 0.5, height * 0.5
    v0 = bm.verts.new((-hw, -hh, 0.0))
    v1 = bm.verts.new((hw, -hh, 0.0))
    v2 = bm.verts.new((hw, hh, 0.0))
    v3 = bm.verts.new((-hw, hh, 0.0))
    f = bm.faces.new((v0, v1, v2, v3))
    uv = bm.loops.layers.uv.new("UVMap")
    for loop, uv_co in zip(f.loops, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        loop[uv].uv = uv_co
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    obj.location = loc
    obj.rotation_euler = (rot_x, 0.0, rot_z)
    link_fn(obj, parent, mat)
    return obj


def _curved_label_wrap(
    name: str,
    radius: float | tuple[float, float],
    z0: float,
    z1: float,
    ang_center: float,
    ang_span: float,
    parent: bpy.types.Object,
    mat: bpy.types.Material,
    link_fn: Any,
    segs: int = 20,
) -> bpy.types.Object:
    """Create a curved UV-mapped conical/cylindrical label wrap hugging tapered tubs & bowls cleanly."""
    r0, r1 = radius if isinstance(radius, tuple) else (radius, radius)
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    bot_v = []
    top_v = []
    for i in range(segs + 1):
        u = i / segs
        a = ang_center - ang_span * 0.5 + u * ang_span
        bot_v.append(bm.verts.new((r0 * math.cos(a), r0 * math.sin(a), z0)))
        top_v.append(bm.verts.new((r1 * math.cos(a), r1 * math.sin(a), z1)))
    for i in range(segs):
        f = bm.faces.new((bot_v[i], bot_v[i + 1], top_v[i + 1], top_v[i]))
        u0, u1 = i / segs, (i + 1) / segs
        for loop, uv_co in zip(f.loops, ((u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0))):
            loop[uv].uv = uv_co
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    link_fn(obj, parent, mat)
    return obj


def _bumpy_scoop(name: str, radius: float, loc: tuple[float, float, float], seed: int) -> bpy.types.Object:
    """Sculpt an organic ice-cream / sorbet scoop with natural ridges & skirt ruffle."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=radius)
    for v in bm.verts:
        x, y, z = v.co
        ang = math.atan2(y, x)
        # Flatten bottom slightly and add ruffled ice-cream scoop rim around equator
        if z < -radius * 0.25:
            z = -radius * 0.25 + (z + radius * 0.25) * 0.35
        n1 = math.sin(5.0 * ang + seed * 1.3) * math.cos(4.0 * z / radius) * 0.065
        n2 = math.sin(11.0 * x / radius + seed) * math.sin(9.0 * y / radius - seed) * 0.045
        skirt = 0.14 * math.exp(-((z + radius * 0.12) / (radius * 0.18)) ** 2) * (0.6 + 0.4 * math.sin(9.0 * ang + seed))
        s = 1.0 + n1 + n2 + skirt
        v.co = Vector((x * s, y * s, z * (1.0 + n2)))
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, me)
    obj.location = loc
    return obj


def build_dairy_prop(name: str, parent: bpy.types.Object, helpers: dict[str, Any]) -> bool:
    """Build photorealistic Cycles PBR geometry for Dairy-Free Study props. Returns True if handled."""
    _link = helpers["link"]
    _lathe = helpers["lathe"]
    _rbox = helpers["rbox"]
    mat_cer = helpers["mat_ceramic"]
    mat_met = helpers["mat_metal"]
    mat_gls = helpers["mat_glass"]
    mat_liq = helpers["mat_liquid"]
    mat_wd = helpers["mat_wood"]

    # -----------------------------------------------------------------------
    # 1. BELGIAN WAFFLE BRUNCH TARGET SCENE (`ep_waffle_brunch`)
    # -----------------------------------------------------------------------
    if name == "brunch_mat":
        m_lin = mat_cer("brunch_linen", "#ebe5d8", speckle_hex="#c4b9a3", rough=0.82, coat=0.02)
        m_st = mat_cer("brunch_stitch", "#b3a388", rough=0.76, coat=0.02)
        _link(_rbox("brunch_mat_body", (0.308, 0.148, 0.0032), (0, 0, 0.0016), 0.0012), parent, m_lin)
        for tag, dims, pos in (
            ("n", (0.290, 0.0018, 0.0035), (0, 0.066, 0.00175)),
            ("s", (0.290, 0.0018, 0.0035), (0, -0.066, 0.00175)),
            ("e", (0.0018, 0.132, 0.0035), (0.144, 0, 0.00175)),
            ("w", (0.0018, 0.132, 0.0035), (-0.144, 0, 0.00175)),
        ):
            _link(_rbox(f"brunch_mat_hem_{tag}", dims, pos, 0.0004), parent, m_st)
        return True

    if name == "waffle_plate":
        # Generous 136 mm fluted warm porcelain brunch plate
        m_plate = mat_cer("waffle_porcelain", "#f8f6f0", speckle_hex="#ded8cb", rough=0.14, coat=0.82)
        m_rim = mat_cer("waffle_gold_rim", "#c9a86a", rough=0.22, coat=0.70)
        prof = [
            (0.0005, 0.001), (0.044, 0.001), (0.056, 0.006), (0.067, 0.015), (0.069, 0.0175),
            (0.0665, 0.018), (0.054, 0.0095), (0.042, 0.006), (0.0005, 0.006),
        ]
        _link(_lathe("waffle_plate_body", prof, segs=48), parent, m_plate)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.0678, minor_radius=0.0010, major_segments=48, minor_segments=8, location=(0, 0, 0.0176))
        _link(bpy.context.object, parent, m_rim)

        # Sculpted authentic golden-brown Belgian Waffle with deep grid pockets!
        m_waf = mat_cer("belgian_waffle_crust", "#c78532", speckle_hex="#8f5116", rough=0.66, coat=0.08)
        m_waf_in = mat_cer("belgian_waffle_pocket", "#dfa554", speckle_hex="#b57728", rough=0.72, coat=0.04)
        # Base warm interior disc
        bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=0.045, depth=0.011, location=(0, 0, 0.012))
        _link(bpy.context.object, parent, m_waf_in)
        # Outer crispy rounded waffle rim ring
        bpy.ops.mesh.primitive_torus_add(major_radius=0.0435, minor_radius=0.0056, major_segments=40, minor_segments=12, location=(0, 0, 0.0155))
        _link(bpy.context.object, parent, m_waf)
        # Crisp raised waffle grid bars (4x4 deep Belgian pockets!)
        for k in (-0.025, -0.0085, 0.0085, 0.025):
            span = 2.0 * math.sqrt(max(0.0001, 0.0435 ** 2 - k ** 2))
            _link(_rbox(f"waf_bar_x_{k:.3f}", (span, 0.0046, 0.0092), (0, k, 0.0175), 0.0016), parent, m_waf)
            _link(_rbox(f"waf_bar_y_{k:.3f}", (0.0046, span, 0.0092), (k, 0, 0.0175), 0.0016), parent, m_waf)

        # 2 fresh red strawberry slices & mint leaf garnish perched neatly on plate rim
        m_str = mat_cer("brunch_strawberry", "#c91c2b", speckle_hex="#f2cf7e", rough=0.30, coat=0.45)
        m_mnt = mat_cer("brunch_mint", "#2c7d36", rough=0.42, coat=0.18)
        for idx, (sx, sy, rot) in enumerate(((-0.041, 0.028, 0.4), (-0.048, 0.014, -0.3))):
            bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.0095, location=(sx, sy, 0.014))
            st = bpy.context.object
            st.name = f"waf_berry_{idx}"
            st.scale = (1.15, 0.85, 0.55)
            st.rotation_euler = (0.15, 0.1, rot)
            _link(st, parent, m_str)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.0075, location=(-0.036, 0.036, 0.018))
        lf = bpy.context.object
        lf.scale = (1.4, 0.7, 0.16)
        lf.rotation_euler = (0.2, 0.1, 0.8)
        _link(lf, parent, m_mnt)

        # DYNAMIC TOPPING 1: Glossy amber Maple Syrup pooling in pockets & glazing waffle ridges (hidden until poured!)
        m_syr = mat_liq("waffle_maple_syrup_glaze", "#7a3106", trans=0.45, rough=0.04)
        bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.040, depth=0.0038, location=(0, 0, 0.0192))
        syr_pool = bpy.context.object
        syr_pool.name = "waffle_dyn_syrup_pool"
        syr_pool.hide_render = True
        syr_pool.hide_viewport = True
        _link(syr_pool, parent, m_syr)
        for ri, (rx, ry, rw) in enumerate(((0.0, 0.0, 0.036), (0.012, -0.010, 0.024), (-0.014, 0.008, 0.022), (0.005, 0.016, 0.020))):
            bpy.ops.mesh.primitive_torus_add(major_radius=rw * 0.5, minor_radius=0.0022, major_segments=28, minor_segments=8, location=(rx, ry, 0.0225))
            sr = bpy.context.object
            sr.name = f"waffle_dyn_syrup_rib_{ri}"
            sr.scale = (1.0, 0.65, 0.55)
            sr.hide_render = True
            sr.hide_viewport = True
            _link(sr, parent, m_syr)

        # DYNAMIC TOPPING 2: Fluffy 3-tier spiraled Whipped Cream rosette crowning waffle (hidden until poured!)
        m_crm = mat_cer("waffle_whipped_cream", "#fffdf7", speckle_hex="#f2eee4", rough=0.34, coat=0.18)
        for ti, (rad, mr, zc) in enumerate(((0.021, 0.0078, 0.026), (0.014, 0.0068, 0.0335), (0.007, 0.0055, 0.040))):
            bpy.ops.mesh.primitive_torus_add(major_radius=rad, minor_radius=mr, major_segments=28, minor_segments=12, location=(0, 0, zc))
            ct = bpy.context.object
            ct.name = f"waffle_dyn_cream_tier_{ti}"
            ct.hide_render = True
            ct.hide_viewport = True
            _link(ct, parent, m_crm)
        bpy.ops.mesh.primitive_cone_add(vertices=20, radius1=0.0085, radius2=0.0012, depth=0.014, location=(0, 0, 0.047))
        pk = bpy.context.object
        pk.name = "waffle_dyn_cream_peak"
        pk.hide_render = True
        pk.hide_viewport = True
        _link(pk, parent, m_crm)
        return True

    if name == "maple_syrup_bottle":
        m_glass = mat_gls("maple_amber_glass", "#a85614", rough=0.06, trans=0.78)
        m_liq_syr = mat_liq("maple_syrup_inside", "#592004", trans=0.35, rough=0.05)
        m_cork = mat_wd("maple_cork", "#b08452", "#875f34", rough=0.72)
        prof = [
            (0.001, 0.001), (0.025, 0.001), (0.0275, 0.012), (0.0270, 0.066),
            (0.016, 0.082), (0.011, 0.094), (0.013, 0.098), (0.0095, 0.098),
            (0.0095, 0.092), (0.023, 0.066), (0.0235, 0.006), (0.001, 0.006),
        ]
        _link(_lathe("maple_bottle_glass", prof, segs=36), parent, m_glass)
        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.0225, depth=0.060, location=(0, 0, 0.036))
        _link(bpy.context.object, parent, m_liq_syr)
        bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.010, depth=0.016, location=(0, 0, 0.103))
        _link(bpy.context.object, parent, m_cork)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.0105, minor_radius=0.0026, major_segments=20, minor_segments=8, location=(0.018, 0, 0.080))
        hdl = bpy.context.object
        hdl.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
        _link(hdl, parent, m_glass)
        lbl_png = _make_label_png("maple_syrup", "MAPLE", "SYRUP", bg="#fff8e8", band="#7a3208", fg="#3b1502", accent="#c9721c")
        m_lbl = _mat_label("mat_lbl_maple_v2", lbl_png, rough=0.42, coat=0.10)
        _curved_label_wrap("maple_lbl", 0.0278, 0.012, 0.064, -math.pi * 0.34, math.pi * 0.82, parent, m_lbl, _link)
        return True

    if name == "whipped_cream_can":
        m_red = mat_cer("whip_can_red", "#c41e28", rough=0.18, coat=0.78)
        m_wht = mat_cer("whip_can_white", "#f7f6f2", rough=0.20, coat=0.65)
        m_alu = mat_met("whip_can_alu", "#d6dae0", rough=0.22)
        prof = [
            (0.001, 0.001), (0.024, 0.001), (0.0255, 0.006), (0.0255, 0.084),
            (0.021, 0.092), (0.012, 0.096), (0.001, 0.096),
        ]
        _link(_lathe("whip_can_body", prof, segs=36), parent, m_red)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.0246, minor_radius=0.0018, major_segments=32, minor_segments=8, location=(0, 0, 0.085))
        _link(bpy.context.object, parent, m_alu)
        bpy.ops.mesh.primitive_cone_add(vertices=18, radius1=0.0090, radius2=0.0040, depth=0.026, location=(0, 0, 0.108))
        noz = bpy.context.object
        noz.rotation_euler = (0.0, 0.14, 0.0)
        _link(noz, parent, m_wht)
        lbl_png = _make_label_png("whipped_cream", "WHIPPED", "CREAM", bg="#ffffff", band="#c41e28", fg="#9c0f18", accent="#1e4d8c")
        m_lbl = _mat_label("mat_lbl_whip_v2", lbl_png, rough=0.24, coat=0.45)
        _curved_label_wrap("whip_lbl", 0.0260, 0.014, 0.078, -math.pi * 0.34, math.pi * 0.85, parent, m_lbl, _link)
        return True

    if name in ("vanilla_ice_cream_bowl", "berry_sorbet_bowl"):
        is_van = name == "vanilla_ice_cream_bowl"
        m_bowl = mat_cer(f"{name}_ceramic", "#eef3f7" if is_van else "#f7eef2", rough=0.18, coat=0.65)
        # Taller gelato/pint-style dessert cup so the printed label is tall, crisp & unmistakable!
        prof = [
            (0.0005, 0.001), (0.032, 0.001), (0.036, 0.005), (0.039, 0.048),
            (0.0365, 0.048), (0.0335, 0.010), (0.028, 0.006), (0.0005, 0.006),
        ]
        _link(_lathe(f"{name}_vessel", prof, segs=40), parent, m_bowl)
        if is_van:
            m_scp = mat_cer("vanilla_icecream_mat", "#f9efd6", speckle_hex="#473320", rough=0.42, coat=0.14)
            _link(_bumpy_scoop("van_scoop_1", 0.0195, (-0.009, -0.003, 0.046), 11), parent, m_scp)
            _link(_bumpy_scoop("van_scoop_2", 0.0185, (0.010, 0.005, 0.050), 23), parent, m_scp)
            lbl_png = _make_label_png("vanilla_icecream", "VANILLA", "ICE CREAM", bg="#fffcf0", band="#1a4478", fg="#10294a", accent="#c99a3e")
            m_lbl = _mat_label("mat_lbl_van_v2", lbl_png, rough=0.35, coat=0.18)
        else:
            m_scp = mat_cer("berry_sorbet_mat", "#c91642", speckle_hex="#7d0924", rough=0.52, coat=0.10)
            m_mnt = mat_cer("sorbet_mint", "#298534", rough=0.40, coat=0.18)
            _link(_bumpy_scoop("sor_scoop_1", 0.0195, (-0.009, -0.003, 0.046), 37), parent, m_scp)
            _link(_bumpy_scoop("sor_scoop_2", 0.0185, (0.010, 0.005, 0.050), 51), parent, m_scp)
            for mi, (mx, my, mz) in enumerate(((0.004, 0.002, 0.066), (0.012, -0.004, 0.065))):
                bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.0075, location=(mx, my, mz))
                lf = bpy.context.object
                lf.scale = (1.4, 0.7, 0.16)
                lf.rotation_euler = (0.25, 0.1, 0.4 if mi == 0 else -0.6)
                _link(lf, parent, m_mnt)
            lbl_png = _make_label_png("berry_sorbet", "BERRY", "SORBET", bg="#fff5f7", band="#b5143c", fg="#7a0824", accent="#298534")
            m_lbl = _mat_label("mat_lbl_sor_v2", lbl_png, rough=0.35, coat=0.18)
        _curved_label_wrap(f"{name}_lbl", (0.0365, 0.0394), 0.007, 0.045, -math.pi * 0.34, math.pi * 0.80, parent, m_lbl, _link)
        return True

    if name == "brunch_fork":
        m_st = mat_met("brunch_fork_steel", "#d6dae0", rough=0.18)
        _link(_rbox("bfork_handle", (0.0075, 0.068, 0.0032), (0, -0.016, 0.0045), 0.0014), parent, m_st)
        _link(_rbox("bfork_neck", (0.014, 0.010, 0.0028), (0, 0.020, 0.0042), 0.0012), parent, m_st)
        for tx in (-0.0052, -0.0017, 0.0017, 0.0052):
            _link(_rbox(f"bfork_tine_{tx:.4f}", (0.0017, 0.028, 0.0020), (tx, 0.037, 0.0042), 0.0006), parent, m_st)
        return True

    # -----------------------------------------------------------------------
    # 2. TEACHING 1: MORNING COFFEE (`Whole Milk` vs. `Oat Milk`)
    # -----------------------------------------------------------------------
    if name in ("coffee_mat", "snack_mat", "breakfast_mat"):
        cols = {"coffee_mat": ("#cfa97c", "#9c7648"), "snack_mat": ("#e0d9cc", "#b3a896"), "breakfast_mat": ("#d9ded5", "#93a38c")}
        c1, c2 = cols[name]
        m_m = mat_cer(f"{name}_tex", c1, speckle_hex=c2, rough=0.80, coat=0.02)
        _link(_rbox(f"{name}_body", (0.285, 0.142, 0.0032), (0, 0, 0.0016), 0.0012), parent, m_m)
        return True

    if name == "dairy_coffee_mug":
        m_mug = mat_cer("dairy_coffee_mug", "#f5f1e8", speckle_hex="#d4cbb8", rough=0.18, coat=0.72)
        prof = [
            (0.0005, 0.001), (0.029, 0.001), (0.032, 0.008), (0.033, 0.062),
            (0.030, 0.062), (0.0285, 0.008), (0.0005, 0.008),
        ]
        _link(_lathe("dairy_mug_body", prof, segs=40), parent, m_mug)
        # Curved mug handle
        bpy.ops.mesh.primitive_torus_add(major_radius=0.017, minor_radius=0.0038, major_segments=24, minor_segments=10, location=(0.033, 0, 0.034))
        hdl = bpy.context.object
        hdl.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
        _link(hdl, parent, m_mug)
        # Dynamic coffee meniscus: starts dark black coffee, lightens to creamy latte when milk pours in!
        m_blk = mat_cer("dairy_mug_black_coffee", "#160702", rough=0.14, coat=0.45)
        bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.0290, depth=0.004, location=(0, 0, 0.050))
        men = bpy.context.object
        men.name = "dairy_mug_coffee"
        _link(men, parent, m_blk)
        return True

    if name in ("whole_milk_carton", "oat_milk_carton"):
        is_whole = name == "whole_milk_carton"
        m_body = mat_cer(f"{name}_body", "#f7f9fc" if is_whole else "#ede5d2", rough=0.42, coat=0.14)
        m_top = mat_cer(f"{name}_gable", "#1d5eb5" if is_whole else "#4a7a47", rough=0.38, coat=0.18)
        m_cap = mat_cer(f"{name}_cap", "#ffffff" if is_whole else "#345932", rough=0.28, coat=0.35)
        # Taller grocery carton (114 mm total!) so WHOLE MILK & OAT MILK are super crisp & legible!
        _link(_rbox(f"{name}_box", (0.052, 0.052, 0.092), (0, 0, 0.046), 0.0024), parent, m_body)
        bm = bmesh.new()
        hw, z0, z1 = 0.026, 0.091, 0.112
        b0 = bm.verts.new((-hw, -hw, z0))
        b1 = bm.verts.new((hw, -hw, z0))
        b2 = bm.verts.new((hw, hw, z0))
        b3 = bm.verts.new((-hw, hw, z0))
        t0 = bm.verts.new((-hw, 0.0, z1))
        t1 = bm.verts.new((hw, 0.0, z1))
        bm.faces.new((b0, b1, t1, t0))
        bm.faces.new((b2, b3, t0, t1))
        bm.faces.new((b0, t0, b3))
        bm.faces.new((b1, b2, t1))
        bm.faces.new((b3, b2, b1, b0))
        me = bpy.data.meshes.new(f"{name}_roof")
        bm.to_mesh(me)
        bm.free()
        _link(bpy.data.objects.new(f"{name}_roof", me), parent, m_top)
        _link(_rbox(f"{name}_fin", (0.051, 0.004, 0.009), (0, 0, 0.115), 0.0008), parent, m_top)
        bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.0072, depth=0.008, location=(0.0, -0.013, 0.103))
        cap = bpy.context.object
        cap.rotation_euler = (0.72, 0.0, 0.0)
        _link(cap, parent, m_cap)

        if is_whole:
            lbl_png = _make_label_png("whole_milk", "WHOLE", "MILK", bg="#ffffff", band="#1d5eb5", fg="#0d2e61", accent="#d92b2b")
            m_lbl = _mat_label("mat_lbl_whole_milk_v2", lbl_png, rough=0.38, coat=0.14)
        else:
            lbl_png = _make_label_png("oat_milk", "OAT", "MILK", bg="#faf4e6", band="#3a6b38", fg="#1a3b19", accent="#c48a2b")
            m_lbl = _mat_label("mat_lbl_oat_milk_v2", lbl_png, rough=0.44, coat=0.08)
        _label_plate(f"{name}_lbl_f", 0.049, 0.076, (0.0, -0.0264, 0.048), 0.0, parent, m_lbl, _link)
        _label_plate(f"{name}_lbl_r", 0.049, 0.076, (0.0264, 0.0, 0.048), math.pi / 2.0, parent, m_lbl, _link)
        return True

    if name in ("coffee_spoon", "breakfast_spoon"):
        m_st = mat_met(f"{name}_steel", "#d6dae0", rough=0.18)
        _link(_rbox(f"{name}_hdl", (0.006, 0.068, 0.0028), (0, -0.012, 0.0042), 0.0012), parent, m_st)
        bpy.ops.mesh.primitive_uv_sphere_add(segments=18, ring_count=10, radius=0.011, location=(0, 0.032, 0.0052))
        hd = bpy.context.object
        hd.scale = (0.82, 1.35, 0.28)
        _link(hd, parent, m_st)
        return True

    # -----------------------------------------------------------------------
    # 3. TEACHING 2: AFTERNOON CRACKERS (`Cheddar Cheese` vs. `Hummus`)
    # -----------------------------------------------------------------------
    if name == "snack_plate":
        m_plate = mat_cer("snack_plate_cer", "#f7f5ef", speckle_hex="#d6cfc0", rough=0.16, coat=0.76)
        prof = [
            (0.0005, 0.001), (0.042, 0.001), (0.054, 0.006), (0.062, 0.014),
            (0.060, 0.0145), (0.050, 0.0085), (0.038, 0.0055), (0.0005, 0.0055),
        ]
        _link(_lathe("snack_plate_body", prof, segs=44), parent, m_plate)
        # 7 crisp golden-baked square/round artisanal crackers fanned neatly on the plate
        m_crk = mat_cer("artisan_cracker", "#d9a252", speckle_hex="#9c6422", rough=0.72, coat=0.04)
        for ci, (cx, cy, cz, rot) in enumerate((
            (-0.018, -0.012, 0.0085, 0.25), (0.016, -0.014, 0.0085, -0.2),
            (-0.002, 0.015, 0.0085, 0.5), (-0.022, 0.010, 0.0125, -0.4),
            (0.020, 0.010, 0.0125, 0.35), (0.001, -0.004, 0.0130, 0.1),
            (-0.006, 0.004, 0.0170, -0.55),
        )):
            cr = _rbox(f"cracker_{ci}", (0.026, 0.026, 0.0034), (cx, cy, cz), 0.0014)
            cr.rotation_euler = (0.04 * (ci % 2), -0.04 * ((ci + 1) % 2), rot)
            _link(cr, parent, m_crk)
        return True

    if name == "cheddar_cheese":
        # Small dark-slate cheese board + unmistakable bright-orange Cheddar Cheese wedge + 2 slices!
        m_slate = mat_cer("cheese_slate_board", "#2b2f36", speckle_hex="#1c1f24", rough=0.68, coat=0.08)
        m_ched = mat_cer("sharp_cheddar", "#eb9314", speckle_hex="#c96f08", rough=0.44, coat=0.16)
        m_rind = mat_cer("cheddar_rind", "#c46c0a", rough=0.58, coat=0.08)
        _link(_rbox("cheddar_board", (0.068, 0.056, 0.005), (0, 0, 0.0025), 0.0014), parent, m_slate)

        # Classic triangular cheese wedge prism
        bm = bmesh.new()
        pts = [(-0.024, -0.016), (0.024, -0.012), (0.014, 0.020)]
        z0, z1 = 0.0052, 0.032
        bot = [bm.verts.new((x, y, z0)) for x, y in pts]
        top = [bm.verts.new((x, y, z1)) for x, y in pts]
        bm.faces.new(tuple(reversed(bot)))
        bm.faces.new(tuple(top))
        for i in range(3):
            j = (i + 1) % 3
            bm.faces.new((bot[i], bot[j], top[j], top[i]))
        me = bpy.data.meshes.new("cheddar_wedge_mesh")
        bm.to_mesh(me)
        bm.free()
        _link(bpy.data.objects.new("cheddar_wedge", me), parent, m_ched)
        # 2 crisp cheddar slices leaning right beside the wedge
        for si, (sx, sy, rot) in enumerate(((-0.018, 0.014, 0.35), (-0.010, 0.019, 0.45))):
            sl = _rbox(f"cheddar_slice_{si}", (0.020, 0.014, 0.0036), (sx, sy, 0.0072 + si * 0.0038), 0.0008)
            sl.rotation_euler = (0.0, 0.0, rot)
            _link(sl, parent, m_ched)
        # Crisp tilted CHEDDAR CHEESE front label on the cheese block facing camera
        lbl_png = _make_label_png("cheddar_cheese", "CHEDDAR", "CHEESE", bg="#fff8e3", band="#c96f06", fg="#5e2e00", accent="#eb9314")
        m_lbl = _mat_label("mat_lbl_cheddar_v2", lbl_png, rough=0.40, coat=0.10)
        _label_plate("cheddar_tag", 0.048, 0.028, (0.004, -0.021, 0.020), 0.12, parent, m_lbl, _link, rot_x=1.22)
        return True

    if name == "hummus_bowl":
        m_tc = mat_cer("hummus_terracotta", "#b85d3b", speckle_hex="#8a3e23", rough=0.46, coat=0.22)
        m_hum = mat_cer("creamy_hummus", "#e3d2a6", speckle_hex="#ccb682", rough=0.42, coat=0.22)
        m_oil = mat_liq("hummus_olive_oil", "#b8961c", trans=0.45, rough=0.05)
        m_chk = mat_cer("hummus_chickpea", "#d1af6b", rough=0.40, coat=0.20)
        m_pap = mat_cer("hummus_paprika", "#b52814", rough=0.72, coat=0.02)
        # Slightly taller deli-style terracotta hummus tub so CLASSIC HUMMUS reads unmistakably!
        prof = [
            (0.0005, 0.001), (0.030, 0.001), (0.036, 0.006), (0.039, 0.044),
            (0.0355, 0.044), (0.032, 0.014), (0.024, 0.006), (0.0005, 0.006),
        ]
        _link(_lathe("hummus_bowl_body", prof, segs=40), parent, m_tc)
        bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.035, depth=0.016, location=(0, 0, 0.033))
        _link(bpy.context.object, parent, m_hum)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.019, minor_radius=0.0034, major_segments=32, minor_segments=10, location=(0, 0, 0.0415))
        _link(bpy.context.object, parent, m_hum)
        bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.014, depth=0.0020, location=(0, 0, 0.0418))
        _link(bpy.context.object, parent, m_oil)
        for ci in range(5):
            a = ci * (2.0 * math.pi / 5.0) + 0.3
            bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.0040, location=(0.0060 * math.cos(a), 0.0060 * math.sin(a), 0.044))
            _link(bpy.context.object, parent, m_chk)
        for pi in range(8):
            a = pi * 0.78
            bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=0.0016, location=(0.019 * math.cos(a), 0.019 * math.sin(a), 0.0446))
            _link(bpy.context.object, parent, m_pap)
        lbl_png = _make_label_png("hummus_dip", "CLASSIC", "HUMMUS", bg="#faf3e0", band="#9c4829", fg="#4d1d0b", accent="#527a34")
        m_lbl = _mat_label("mat_lbl_hummus_v2", lbl_png, rough=0.40, coat=0.12)
        _curved_label_wrap("hummus_lbl", (0.0365, 0.0394), 0.007, 0.041, -math.pi * 0.34, math.pi * 0.80, parent, m_lbl, _link)
        return True

    # -----------------------------------------------------------------------
    # 4. TEACHING 3: BREAKFAST GRANOLA BOWL (`Greek Yogurt` vs. `Coconut Yogurt`)
    # -----------------------------------------------------------------------
    if name == "granola_bowl":
        m_cer = mat_cer("granola_bowl_cer", "#f6f4ee", speckle_hex="#d4cfc3", rough=0.15, coat=0.78)
        m_rim = mat_cer("granola_bowl_rim", "#446e52", rough=0.18, coat=0.75)
        m_oat = mat_cer("granola_oats", "#c2873d", speckle_hex="#824e16", rough=0.78, coat=0.04)
        m_blu = mat_cer("granola_blueberry", "#27336b", speckle_hex="#4e5c94", rough=0.36, coat=0.32)
        m_str = mat_cer("granola_strawberry", "#cc1b2a", speckle_hex="#f0cc75", rough=0.30, coat=0.42)
        prof = [
            (0.0005, 0.001), (0.028, 0.001), (0.042, 0.018), (0.052, 0.044), (0.054, 0.049),
            (0.0505, 0.049), (0.047, 0.041), (0.036, 0.016), (0.024, 0.007), (0.0005, 0.007),
        ]
        _link(_lathe("granola_bowl_body", prof, segs=44), parent, m_cer)
        bpy.ops.mesh.primitive_torus_add(major_radius=0.0522, minor_radius=0.0018, major_segments=44, minor_segments=10, location=(0, 0, 0.0488))
        _link(bpy.context.object, parent, m_rim)
        # Base bed of toasted golden granola clusters + fresh blueberries & strawberries
        bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.042, depth=0.018, location=(0, 0, 0.024))
        _link(bpy.context.object, parent, m_oat)
        for gi in range(18):
            a = gi * 2.399
            r = 0.008 + 0.028 * ((gi % 5) / 4.0)
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.0052, location=(r * math.cos(a), r * math.sin(a), 0.035 + 0.002 * (gi % 2)))
            _link(bpy.context.object, parent, m_oat)
        for bi in range(8):
            a = bi * 0.78 + 0.2
            r = 0.026 + 0.008 * (bi % 2)
            bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.0046, location=(r * math.cos(a), r * math.sin(a), 0.039))
            _link(bpy.context.object, parent, m_blu)
        for si in range(4):
            a = si * (math.pi * 0.5) + 0.5
            bpy.ops.mesh.primitive_uv_sphere_add(segments=14, ring_count=8, radius=0.0082, location=(0.026 * math.cos(a), 0.026 * math.sin(a), 0.039))
            sb = bpy.context.object
            sb.scale = (1.1, 0.85, 0.45)
            _link(sb, parent, m_str)
        # Dynamic creamy yogurt swirl dome (hidden until Greek or Coconut Yogurt is poured in!)
        m_yog = mat_cer("granola_dyn_yogurt_mat", "#fdfcf7", rough=0.26, coat=0.38)
        yog = _bumpy_scoop("granola_dyn_yogurt", 0.025, (0.0, 0.0, 0.040), 7)
        yog.scale = (1.1, 1.1, 0.55)
        yog.hide_render = True
        yog.hide_viewport = True
        _link(yog, parent, m_yog)
        return True

    if name in ("greek_yogurt_tub", "coconut_yogurt_tub"):
        is_greek = name == "greek_yogurt_tub"
        m_tub = mat_cer(f"{name}_tub", "#f8fafc" if is_greek else "#f2ecdf", rough=0.30, coat=0.30)
        m_lid = mat_cer(f"{name}_lid", "#1a4da1" if is_greek else "#3b7d56", rough=0.26, coat=0.35)
        # Taller, wider 32oz-style grocery yogurt tub (86 mm tall!) + printed wrap + printed top lid!
        prof = [
            (0.001, 0.001), (0.026, 0.001), (0.032, 0.080), (0.034, 0.083),
            (0.034, 0.087), (0.001, 0.087),
        ]
        _link(_lathe(f"{name}_body", prof, segs=36), parent, m_tub)
        bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.0344, depth=0.007, location=(0, 0, 0.085))
        _link(bpy.context.object, parent, m_lid)
        if is_greek:
            lbl_png = _make_label_png("greek_yogurt", "GREEK", "YOGURT", bg="#ffffff", band="#1a4da1", fg="#0d2e66", accent="#3582c4")
            m_lbl = _mat_label("mat_lbl_greek_v2", lbl_png, rough=0.28, coat=0.25)
            lid_png = _make_lid_png("greek_yogurt", "GREEK", "YOGURT", bg="#ffffff", fg="#0d2e66", ring="#1a4da1")
            m_lid_top = _mat_label("mat_lid_greek_v2", lid_png, rough=0.28, coat=0.25)
        else:
            lbl_png = _make_label_png("coconut_yogurt", "COCONUT", "YOGURT", bg="#faf4e6", band="#2f704a", fg="#164228", accent="#c9933b")
            m_lbl = _mat_label("mat_lbl_coco_v2", lbl_png, rough=0.34, coat=0.18)
            lid_png = _make_lid_png("coconut_yogurt", "COCONUT", "YOGURT", bg="#faf4e6", fg="#164228", ring="#2f704a")
            m_lid_top = _mat_label("mat_lid_coco_v2", lid_png, rough=0.34, coat=0.18)
        _curved_label_wrap(f"{name}_lbl", (0.0272, 0.0324), 0.010, 0.077, -math.pi * 0.34, math.pi * 0.85, parent, m_lbl, _link)
        _top_disc_label(f"{name}_lid_lbl", 0.0325, 0.0890, 0.48, parent, m_lid_top, _link)
        return True

    return False
