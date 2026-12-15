"""Photorealistic Blender 4.3 Cycles procedural 3D assets & PBR shaders for Benchmark v4.

Replaces primitive MuJoCo boxes/cylinders with sculpted, multi-part, PBR-shaded 3D household
assets (Japanese hinoki bento, pleated translucent silicone cup, glazed teriyaki fillet slices
with sesame seeds & scallions, grainy sushi-rice onigiri wrapped in nori, fanned Fuji apple
wedges, sculpted apple with leaf, Kikkoman-style glass soy dispenser, fluted porcelain ramekin,
forged cutlery, speckled stoneware mugs, flaky croissants, brushed-steel stockpot with broth,
noodles & carrots, multi-petal roses/tulips, terracotta planters with botanical leaves, brass
watering can, pillowy folded KonMari garments, polycarbonate carry-on suitcase, chess pieces, etc.)
while staying 100% locked to the exact MuJoCo 6-DoF rigid-body transforms from `trajectory.npz`.
"""

from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


# ---------------------------------------------------------------------------
# Procedural PBR Material Library (Blender 4.3 Principled BSDF + AgX)
# ---------------------------------------------------------------------------


def _srgb_to_lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _rgba(hex_or_rgb: str | tuple[float, ...], a: float = 1.0) -> tuple[float, float, float, float]:
    if isinstance(hex_or_rgb, str):
        h = hex_or_rgb.lstrip("#")
        r, g, b = int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0
    else:
        r, g, b = hex_or_rgb[:3]
    return (_srgb_to_lin(r), _srgb_to_lin(g), _srgb_to_lin(b), a)


def _new_bsdf(name: str) -> tuple[bpy.types.Material, Any, Any]:
    if name in bpy.data.materials:
        mat = bpy.data.materials[name]
        return mat, mat.node_tree, mat.node_tree.nodes.get("Principled BSDF")
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    return mat, nt, bsdf


def _set_input(node: Any, name: str, val: Any) -> None:
    if name in node.inputs:
        node.inputs[name].default_value = val


def mat_wood(name: str, col_a: str, col_b: str, *, scale: float = 4.0, rough: float = 0.34, bump: float = 0.06) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, nt, bsdf = _new_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale * 0.25, scale * 0.08, scale * 0.25)
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "X"
    wave.inputs["Scale"].default_value = 1.6
    wave.inputs["Distortion"].default_value = 11.5
    wave.inputs["Detail"].default_value = 6.0
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = _rgba(col_a)
    mix.inputs["B"].default_value = _rgba(col_b)
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = bump
    bmp.inputs["Distance"].default_value = 0.0010
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], wave.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(wave.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Roughness", rough)
    _set_input(bsdf, "Coat Weight", 0.25)
    _set_input(bsdf, "Coat Roughness", 0.22)
    return mat


def mat_ceramic(name: str, base_hex: str, *, speckle_hex: str | None = None, rough: float = 0.16, coat: float = 0.85) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, nt, bsdf = _new_bsdf(name)
    if speckle_hex:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 260.0
        noise.inputs["Detail"].default_value = 4.0
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.68
        ramp.color_ramp.elements[0].color = _rgba(base_hex)
        ramp.color_ramp.elements[1].position = 0.78
        ramp.color_ramp.elements[1].color = _rgba(speckle_hex)
        nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        _set_input(bsdf, "Base Color", _rgba(base_hex))
    _set_input(bsdf, "Roughness", rough)
    _set_input(bsdf, "Coat Weight", coat)
    _set_input(bsdf, "Coat Roughness", 0.06)
    return mat


def mat_silicone(name: str, hex_col: str) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, _, bsdf = _new_bsdf(name)
    _set_input(bsdf, "Base Color", _rgba(hex_col))
    _set_input(bsdf, "Roughness", 0.42)
    _set_input(bsdf, "Subsurface Weight", 0.55)
    _set_input(bsdf, "Subsurface Scale", 0.008)
    _set_input(bsdf, "Coat Weight", 0.12)
    return mat


def mat_teriyaki_protein() -> bpy.types.Material:
    name = "mat_teriyaki_protein"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, nt, bsdf = _new_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    # Grill sear bands + organic caramelized glaze variation
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.inputs["Scale"].default_value = 28.0
    wave.inputs["Distortion"].default_value = 2.8
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 95.0
    noise.inputs["Detail"].default_value = 6.0
    mix_f = nt.nodes.new("ShaderNodeMath")
    mix_f.operation = "MULTIPLY"
    mix_c = nt.nodes.new("ShaderNodeMix")
    mix_c.data_type = "RGBA"
    mix_c.inputs["A"].default_value = _rgba("#7a2c12")  # rich teriyaki amber
    mix_c.inputs["B"].default_value = _rgba("#2e0f06")  # charred grill sear
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.28
    bmp.inputs["Distance"].default_value = 0.002
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], mix_f.inputs[0])
    nt.links.new(noise.outputs["Fac"], mix_f.inputs[1])
    nt.links.new(mix_f.outputs["Value"], mix_c.inputs["Factor"])
    nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Roughness", 0.22)
    _set_input(bsdf, "Coat Weight", 0.95)
    _set_input(bsdf, "Coat Roughness", 0.07)
    _set_input(bsdf, "Subsurface Weight", 0.22)
    _set_input(bsdf, "Subsurface Scale", 0.005)
    return mat


def mat_onigiri_rice() -> bpy.types.Material:
    name = "mat_onigiri_rice"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, nt, bsdf = _new_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 260.0
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.55
    bmp.inputs["Distance"].default_value = 0.0025
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = _rgba("#f8f5ec")
    mix.inputs["B"].default_value = _rgba("#e6dfd0")
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    nt.links.new(vor.outputs["Distance"], bmp.inputs["Height"])
    nt.links.new(vor.outputs["Distance"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Roughness", 0.34)
    _set_input(bsdf, "Coat Weight", 0.38)
    _set_input(bsdf, "Coat Roughness", 0.14)
    _set_input(bsdf, "Subsurface Weight", 0.45)
    _set_input(bsdf, "Subsurface Scale", 0.006)
    return mat


def mat_nori() -> bpy.types.Material:
    name = "mat_nori"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, nt, bsdf = _new_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 220.0
    noise.inputs["Detail"].default_value = 8.0
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.32
    bmp.inputs["Distance"].default_value = 0.001
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Base Color", _rgba("#121f13"))
    _set_input(bsdf, "Roughness", 0.68)
    return mat


def mat_apple_skin() -> bpy.types.Material:
    name = "mat_apple_skin"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, nt, bsdf = _new_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 32.0
    noise.inputs["Detail"].default_value = 6.0
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = _rgba("#7d0b10")
    mix.inputs["B"].default_value = _rgba("#cc1f24")
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    _set_input(bsdf, "Roughness", 0.16)
    _set_input(bsdf, "Coat Weight", 0.78)
    _set_input(bsdf, "Coat Roughness", 0.08)
    _set_input(bsdf, "Subsurface Weight", 0.14)
    return mat


def mat_apple_flesh() -> bpy.types.Material:
    name = "mat_apple_flesh"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, _, bsdf = _new_bsdf(name)
    _set_input(bsdf, "Base Color", _rgba("#f7efd2"))
    _set_input(bsdf, "Roughness", 0.28)
    _set_input(bsdf, "Coat Weight", 0.45)
    _set_input(bsdf, "Coat Roughness", 0.12)
    _set_input(bsdf, "Subsurface Weight", 0.60)
    _set_input(bsdf, "Subsurface Scale", 0.008)
    return mat


def mat_metal(name: str, hex_col: str, *, rough: float = 0.22) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, _, bsdf = _new_bsdf(name)
    _set_input(bsdf, "Base Color", _rgba(hex_col))
    _set_input(bsdf, "Metallic", 0.94)
    _set_input(bsdf, "Roughness", rough)
    return mat


def mat_glass(name: str, hex_col: str = "#eef7fa", *, rough: float = 0.04, trans: float = 0.90) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, _, bsdf = _new_bsdf(name)
    _set_input(bsdf, "Base Color", _rgba(hex_col))
    _set_input(bsdf, "Roughness", rough)
    _set_input(bsdf, "Transmission Weight", trans)
    _set_input(bsdf, "IOR", 1.49)
    return mat


def mat_liquid(name: str, hex_col: str, *, trans: float = 0.35, rough: float = 0.04) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, _, bsdf = _new_bsdf(name)
    _set_input(bsdf, "Base Color", _rgba(hex_col))
    _set_input(bsdf, "Roughness", rough)
    _set_input(bsdf, "Transmission Weight", trans)
    _set_input(bsdf, "IOR", 1.333)
    _set_input(bsdf, "Coat Weight", 0.85)
    _set_input(bsdf, "Coat Roughness", 0.03)
    return mat


def mat_croissant() -> bpy.types.Material:
    name = "mat_croissant"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, nt, bsdf = _new_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 65.0
    noise.inputs["Detail"].default_value = 7.0
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = _rgba("#c97e2c")
    mix.inputs["B"].default_value = _rgba("#8a4612")
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.35
    bmp.inputs["Distance"].default_value = 0.002
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Roughness", 0.38)
    _set_input(bsdf, "Coat Weight", 0.35)
    _set_input(bsdf, "Coat Roughness", 0.22)
    _set_input(bsdf, "Subsurface Weight", 0.18)
    return mat


def mat_terracotta() -> bpy.types.Material:
    name = "mat_terracotta"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, nt, bsdf = _new_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 180.0
    noise.inputs["Detail"].default_value = 6.0
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.22
    bmp.inputs["Distance"].default_value = 0.0012
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Base Color", _rgba("#bd603c"))
    _set_input(bsdf, "Roughness", 0.78)
    return mat


def mat_fabric(name: str, hex_col: str, *, rough: float = 0.82, silk: bool = False) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, nt, bsdf = _new_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.inputs["Scale"].default_value = 140.0
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.08 if silk else 0.24
    bmp.inputs["Distance"].default_value = 0.0008
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Base Color", _rgba(hex_col))
    _set_input(bsdf, "Roughness", 0.26 if silk else rough)
    _set_input(bsdf, "Sheen Weight", 0.85 if silk else 0.55)
    _set_input(bsdf, "Sheen Roughness", 0.25 if silk else 0.65)
    return mat


def mat_petal(name: str, hex_col: str) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, _, bsdf = _new_bsdf(name)
    _set_input(bsdf, "Base Color", _rgba(hex_col))
    _set_input(bsdf, "Roughness", 0.42)
    _set_input(bsdf, "Subsurface Weight", 0.62)
    _set_input(bsdf, "Subsurface Scale", 0.006)
    return mat


def mat_emissive(name: str, hex_col: str, strength: float = 4.0) -> bpy.types.Material:
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, _, bsdf = _new_bsdf(name)
    col = _rgba(hex_col)
    _set_input(bsdf, "Base Color", col)
    _set_input(bsdf, "Emission Color", col)
    _set_input(bsdf, "Emission Strength", strength)
    _set_input(bsdf, "Roughness", 0.25)
    return mat


# ---------------------------------------------------------------------------
# Sculpted 3D Mesh Builders (Parented to a MuJoCo Body Empty!)
# ---------------------------------------------------------------------------


def _link(obj: bpy.types.Object, parent: bpy.types.Object, mat: bpy.types.Material | None = None, smooth: bool = True) -> bpy.types.Object:
    if obj.name not in bpy.context.collection.objects:
        bpy.context.collection.objects.link(obj)
    obj.parent = parent
    if mat is not None:
        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)
    if smooth and obj.type == "MESH":
        for p in obj.data.polygons:
            p.use_smooth = True
    return obj


def _lathe_mesh(name: str, profile_rz: list[tuple[float, float]], segs: int = 40, *, ruffle_amp: float = 0.0, ruffle_freq: int = 0) -> bpy.types.Object:
    """Create a smooth lathed vessel/cup/bowl/apple from (radius, z) profile points."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    rings = []
    for r_base, z in profile_rz:
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            r = r_base
            if ruffle_amp > 0.0 and ruffle_freq > 0 and r_base > 0.008:
                r += ruffle_amp * math.sin(ruffle_freq * ang) * min(1.0, z / 0.020)
            ring.append(bm.verts.new((r * math.cos(ang), r * math.sin(ang), z)))
        rings.append(ring)
    for j in range(len(rings) - 1):
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((rings[j][s], rings[j][sn], rings[j + 1][sn], rings[j + 1][s]))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    return bpy.data.objects.new(name, me)


def _rounded_box(name: str, size: tuple[float, float, float], loc: tuple[float, float, float], bevel_w: float = 0.003, segs: int = 3) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0))
    obj = bpy.context.object
    obj.name = name
    obj.data.transform(Matrix.Diagonal((size[0], size[1], size[2], 1.0)))
    obj.location = loc
    bv = obj.modifiers.new("Bevel", "BEVEL")
    bv.width = bevel_w
    bv.segments = segs
    return obj


def _ellipsoid(name: str, scale: tuple[float, float, float], loc: tuple[float, float, float], rot: tuple[float, float, float] = (0, 0, 0), segs: int = 24) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segs, ring_count=segs // 2, radius=1.0, location=(0, 0, 0))
    obj = bpy.context.object
    obj.name = name
    obj.data.transform(Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0)))
    obj.location = loc
    obj.rotation_euler = Euler(rot)
    return obj


def _cyl(name: str, r: float, h: float, loc: tuple[float, float, float], rot: tuple[float, float, float] = (0, 0, 0), segs: int = 32) -> bpy.types.Object:
    bpy.ops.mesh.primitive_cylinder_add(vertices=segs, radius=r, depth=h, location=(0, 0, 0))
    obj = bpy.context.object
    obj.name = name
    obj.location = loc
    obj.rotation_euler = Euler(rot)
    return obj


# --- Bento Lunch Photorealistic Assets ---


def build_bento_tray(parent: bpy.types.Object) -> None:
    wood_out = mat_wood("hinoki_outer", "#c79a66", "#a87946", scale=4.0, rough=0.32, bump=0.05)
    wood_in = mat_wood("hinoki_inner", "#e5c89e", "#d4b07e", scale=4.5, rough=0.38, bump=0.04)
    _link(_rounded_box("bento_floor", (0.252, 0.140, 0.006), (0, 0, 0.003), 0.0012), parent, wood_in)
    # 4 clean non-overlapping mitered Japanese hinoki rim walls (zero corner overlap!)
    for tag, sz, pos in (
        ("n", (0.268, 0.009, 0.025), (0, 0.0725, 0.0125)),
        ("s", (0.268, 0.009, 0.025), (0, -0.0725, 0.0125)),
        ("e", (0.009, 0.136, 0.025), (0.1295, 0, 0.0125)),
        ("w", (0.009, 0.136, 0.025), (-0.1295, 0, 0.0125)),
    ):
        _link(_rounded_box(f"bento_wall_{tag}", sz, pos, 0.0016), parent, wood_out)


def build_silicone_cup(parent: bpy.types.Object) -> None:
    """Real 28-pleat ruffled translucent teal silicone bento cup."""
    prof = [
        (0.000, 0.001),
        (0.026, 0.001),
        (0.030, 0.005),
        (0.034, 0.018),
        (0.035, 0.020),
        (0.032, 0.020),
        (0.028, 0.005),
        (0.024, 0.004),
        (0.000, 0.004),
    ]
    cup = _lathe_mesh("silicone_ruffled_cup", prof, segs=84, ruffle_amp=0.0024, ruffle_freq=28)
    _link(cup, parent, mat_silicone("silicone_teal", "#1e998c"))


def build_glazed_protein(parent: bpy.types.Object) -> None:
    """3 overlapping sculpted teriyaki-glazed salmon/chicken fillet slices + sesame seeds + scallions!"""
    m_ter = mat_teriyaki_protein()
    m_ses = mat_ceramic("sesame_seed", "#f5e8c4", rough=0.45, coat=0.1)
    m_sca = mat_petal("scallion_green", "#3b8f36")
    # 3 organic overlapping sliced fillets
    for idx, (ox, oy, oz, rot_z) in enumerate(((-0.011, 0.002, 0.011, 0.18), (0.000, -0.001, 0.013, 0.05), (0.012, 0.001, 0.012, -0.14))):
        sl = _ellipsoid(f"teriyaki_slice_{idx}", (0.012, 0.023, 0.011), (ox, oy, oz), (0.08, 0.22, rot_z), segs=22)
        _link(sl, parent, m_ter)
    # Toasted white sesame seeds sprinkled organically across the glossy glaze
    seeds = [
        (-0.013, 0.006, 0.0215), (-0.006, -0.007, 0.0225), (0.002, 0.009, 0.0235),
        (0.009, -0.004, 0.0225), (0.014, 0.007, 0.0215), (-0.002, 0.001, 0.0240),
        (0.006, 0.012, 0.0220), (-0.010, -0.010, 0.0210),
    ]
    for i, (sx, sy, sz) in enumerate(seeds):
        sd = _ellipsoid(f"sesame_{i}", (0.0022, 0.0011, 0.0008), (sx, sy, sz), (0, 0, i * 0.8), segs=10)
        _link(sd, parent, m_ses)
    # 4 bright chopped green scallion rings on top
    for i, (gx, gy, gz) in enumerate(((-0.004, 0.004, 0.0242), (0.005, -0.003, 0.0240), (-0.010, -0.002, 0.0222), (0.008, 0.005, 0.0228))):
        ring = _cyl(f"scallion_{i}", 0.0036, 0.0018, (gx, gy, gz), (0.15, -0.1, i), segs=16)
        _link(ring, parent, m_sca)


def build_onigiri(parent: bpy.types.Object) -> None:
    """Plump rounded triangular Japanese Onigiri with Voronoi rice grain bump + wrapped nori sheet!"""
    me = bpy.data.meshes.new("onigiri_rice_mesh")
    bm = bmesh.new()
    # Build plump 3-lobed rounded triangle prism with smooth pillowed top/bottom
    n_ang = 48
    n_z = 9
    h_tot = 0.028
    rings = []
    for iz in range(n_z):
        v = iz / (n_z - 1)  # 0..1
        z = 0.001 + v * h_tot
        # Pillowed vertical profile
        lat = math.sin(v * math.pi)
        r_env = 0.55 + 0.45 * (lat ** 0.42)
        ring = []
        for ia in range(n_ang):
            ang = 2.0 * math.pi * ia / n_ang + math.pi / 2.0
            # Rounded equilateral triangle radius modulation
            r_tri = 0.0275 * (1.0 + 0.17 * math.cos(3.0 * (ang - math.pi / 2.0))) * r_env
            ring.append(bm.verts.new((r_tri * math.cos(ang), r_tri * math.sin(ang), z)))
        rings.append(ring)
    for j in range(len(rings) - 1):
        for s in range(n_ang):
            sn = (s + 1) % n_ang
            bm.faces.new((rings[j][s], rings[j][sn], rings[j + 1][sn], rings[j + 1][s]))
    # Cap bottom & top smoothly
    bot_c = bm.verts.new((0, 0, 0.0005))
    top_c = bm.verts.new((0, 0, h_tot + 0.002))
    for s in range(n_ang):
        sn = (s + 1) % n_ang
        bm.faces.new((bot_c, rings[0][sn], rings[0][s]))
        bm.faces.new((top_c, rings[-1][s], rings[-1][sn]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    rice_obj = bpy.data.objects.new("onigiri_rice", me)
    _link(rice_obj, parent, mat_onigiri_rice())

    # Crisp toasted black nori seaweed band wrapped cleanly around the lower front & sides
    nori = _rounded_box("onigiri_nori", (0.030, 0.028, 0.0295), (0.0, -0.011, 0.015), 0.004, segs=4)
    _link(nori, parent, mat_nori())


def build_sliced_apple_wedges(parent: bpy.types.Object) -> None:
    """3 crisp fanned crescent Fuji apple wedges with creamy flesh + crimson skin arc!"""
    m_flesh = mat_apple_flesh()
    m_skin = mat_apple_skin()
    for idx, (ox, oy, yaw) in enumerate(((-0.015, -0.002, 0.22), (0.0, 0.001, 0.0), (0.015, -0.002, -0.22))):
        # Sculpt crescent wedge from flattened ellipsoid + thin crimson outer peel strip
        fl = _ellipsoid(f"apple_wedge_flesh_{idx}", (0.0075, 0.022, 0.0095), (ox, oy, 0.010), (0.0, 0.25, yaw), segs=18)
        _link(fl, parent, m_flesh)
        sk = _ellipsoid(f"apple_wedge_skin_{idx}", (0.0050, 0.0225, 0.0098), (ox + 0.0032 * math.cos(yaw), oy + 0.0032 * math.sin(yaw), 0.0105), (0.0, 0.25, yaw), segs=18)
        _link(sk, parent, m_skin)


def build_whole_apple(parent: bpy.types.Object) -> None:
    """Sculpted red Fuji apple with dimpled crown, woody stem, and green leaf!"""
    prof = [
        (0.000, 0.003), (0.011, 0.000), (0.021, 0.006), (0.0265, 0.018),
        (0.0265, 0.030), (0.021, 0.041), (0.011, 0.045), (0.003, 0.040), (0.000, 0.039),
    ]
    apple = _lathe_mesh("whole_fuji_apple", prof, segs=40)
    _link(apple, parent, mat_apple_skin())
    stem = _cyl("apple_stem", 0.0018, 0.013, (0.0, 0.0, 0.046), (0.18, 0.12, 0.0), segs=12)
    _link(stem, parent, mat_wood("stem_bark", "#593b21", "#3b2614"))
    leaf = _ellipsoid("apple_leaf", (0.009, 0.0045, 0.0012), (0.009, 0.002, 0.048), (0.2, -0.35, 0.3), segs=14)
    _link(leaf, parent, mat_petal("apple_leaf_mat", "#3d8538"))


def build_sauce_cruet(parent: bpy.types.Object, liquid_hex: str = "#1c0a03", cap_hex: str = "#b8241d") -> None:
    """Tapered glass Kikkoman-style dispenser bottle with dark liquid inside + spouted cap."""
    prof_out = [
        (0.000, 0.000), (0.021, 0.000), (0.022, 0.005), (0.019, 0.036),
        (0.012, 0.048), (0.012, 0.056), (0.010, 0.056), (0.010, 0.046), (0.017, 0.034), (0.018, 0.004), (0.000, 0.004),
    ]
    glass = _lathe_mesh("cruet_glass", prof_out, segs=36)
    _link(glass, parent, mat_glass("cruet_clear_glass", "#f5fafc", rough=0.03, trans=0.92))
    liq_prof = [(0.000, 0.0045), (0.0175, 0.0045), (0.018, 0.028), (0.015, 0.034), (0.000, 0.034)]
    _link(_lathe_mesh("cruet_liquid", liq_prof, segs=32), parent, mat_liquid("soy_liquid", liquid_hex, trans=0.18, rough=0.04))
    cap = _cyl("cruet_cap", 0.0135, 0.014, (0, 0, 0.058), segs=28)
    _link(cap, parent, mat_ceramic(f"cap_{cap_hex}", cap_hex, rough=0.22, coat=0.75))
    spout = _cyl("cruet_spout", 0.0032, 0.014, (0.012, 0, 0.062), (0, 1.05, 0), segs=16)
    _link(spout, parent, mat_ceramic(f"cap_{cap_hex}", cap_hex, rough=0.22, coat=0.75))


def build_fluted_ramekin(parent: bpy.types.Object) -> None:
    """Real fluted white porcelain dipping ramekin (low 2 mm floor so poured soy/spices are clearly visible!)."""
    prof = [
        (0.000, 0.000), (0.029, 0.000), (0.032, 0.004), (0.0335, 0.024),
        (0.034, 0.026), (0.0295, 0.026), (0.028, 0.003), (0.025, 0.002), (0.000, 0.002),
    ]
    ram = _lathe_mesh("porcelain_ramekin", prof, segs=72, ruffle_amp=0.0012, ruffle_freq=24)
    _link(ram, parent, mat_ceramic("porcelain_white", "#f7f5f0", rough=0.10, coat=0.92))


def build_fork(parent: bpy.types.Object) -> None:
    """Sculpted brushed stainless-steel 4-tine dinner fork!"""
    m_st = mat_metal("cutlery_steel", "#d6dce3", rough=0.14)
    _link(_rounded_box("fork_handle", (0.008, 0.058, 0.0035), (0, -0.020, 0.0055), 0.0015), parent, m_st)
    _link(_rounded_box("fork_neck", (0.015, 0.012, 0.0030), (0, 0.014, 0.0050), 0.0012), parent, m_st)
    for tx in (-0.0054, -0.0018, 0.0018, 0.0054):
        _link(_rounded_box(f"fork_tine_{tx:.3f}", (0.0018, 0.026, 0.0022), (tx, 0.032, 0.0058), 0.0006), parent, m_st)


def build_spoon(parent: bpy.types.Object) -> None:
    """Sculpted stainless-steel spoon with concave oval bowl!"""
    m_st = mat_metal("cutlery_steel", "#d6dce3", rough=0.14)
    _link(_rounded_box("spoon_handle", (0.007, 0.064, 0.0035), (0, -0.016, 0.0055), 0.0015), parent, m_st)
    _link(_ellipsoid("spoon_bowl", (0.011, 0.018, 0.0040), (0, 0.028, 0.0062), segs=22), parent, m_st)


def build_paring_knife(parent: bpy.types.Object) -> None:
    """Walnut-handled forged steel paring knife."""
    m_st = mat_metal("knife_steel", "#dfe4ea", rough=0.10)
    m_wd = mat_wood("knife_walnut", "#4a2e1b", "#2e1b0f", rough=0.35)
    _link(_rounded_box("knife_handle", (0.011, 0.044, 0.010), (0, -0.024, 0.006), 0.003), parent, m_wd)
    _link(_rounded_box("knife_blade", (0.0022, 0.046, 0.009), (0, 0.020, 0.0055), 0.0005), parent, m_st)


# --- Coffee, Soup, Floral, Plant, Laundry, Carry-On, Host, Dinner, Game Night Assets ---


def build_ceramic_mug(parent: bpy.types.Object) -> None:
    """Lathe-turned speckled stoneware coffee mug (starts empty; dynamic coffee meniscus rises as Chemex pours in!)."""
    prof = [
        (0.000, 0.000), (0.028, 0.000), (0.031, 0.006), (0.032, 0.068),
        (0.0325, 0.072), (0.028, 0.072), (0.027, 0.010), (0.000, 0.010),
    ]
    m_cer = mat_ceramic("stoneware_oat", "#eae3d5", speckle_hex="#8a7e6e", rough=0.18, coat=0.88)
    _link(_lathe_mesh("stoneware_mug", prof, segs=44), parent, m_cer)
    # Smooth curved C-handle along +x
    bpy.ops.mesh.primitive_torus_add(major_radius=0.018, minor_radius=0.0042, major_segments=28, minor_segments=14, location=(0.033, 0.0, 0.038), rotation=(math.pi / 2, 0, 0))
    _link(bpy.context.object, parent, m_cer)
    # Physically-driven brewed coffee meniscus (hidden when 0 coffee droplets in mug; rises & lightens with real poured particles!)
    men = _cyl("mug_dynamic_coffee", 0.0268, 0.004, (0.0, 0.0, 0.012), segs=36)
    _link(men, parent, mat_ceramic("mug_brewed_black", "#180802", rough=0.08, coat=0.92))
    men.hide_render = True
    men.hide_viewport = True


def build_creamer_pitcher(parent: bpy.types.Object) -> None:
    prof = [
        (0.000, 0.000), (0.020, 0.000), (0.023, 0.015), (0.021, 0.042),
        (0.017, 0.056), (0.019, 0.062), (0.016, 0.062), (0.014, 0.052), (0.018, 0.005), (0.000, 0.005),
    ]
    m_por = mat_ceramic("porcelain_cream", "#f6f4ee", rough=0.12, coat=0.92)
    _link(_lathe_mesh("creamer_jug", prof, segs=36), parent, m_por)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.014, minor_radius=0.0032, major_segments=22, minor_segments=12, location=(-0.020, 0.0, 0.034), rotation=(math.pi / 2, 0, 0))
    _link(bpy.context.object, parent, m_por)
    _link(_cyl("cream_surface", 0.016, 0.003, (0, 0, 0.046), segs=24), parent, mat_liquid("heavy_cream", "#fff6e0", trans=0.10, rough=0.12))


def build_croissant(parent: bpy.types.Object) -> None:
    """Sculpted curved French butter croissant built from overlapping tapered flaky pastry segments!"""
    m_cr = mat_croissant()
    segs = [
        (-0.024, -0.010, 0.008, (0.010, 0.008, 0.008), 0.55),
        (-0.014, -0.002, 0.012, (0.013, 0.013, 0.012), 0.30),
        (0.000, 0.003, 0.015, (0.016, 0.017, 0.015), 0.0),
        (0.014, -0.002, 0.012, (0.013, 0.013, 0.012), -0.30),
        (0.024, -0.010, 0.008, (0.010, 0.008, 0.008), -0.55),
    ]
    for i, (x, y, z, sc, rz) in enumerate(segs):
        _link(_ellipsoid(f"croissant_seg_{i}", sc, (x, y, z), (0, 0, rz), segs=20), parent, m_cr)


def build_stockpot(parent: bpy.types.Object) -> None:
    """Brushed stainless steel stockpot with riveted handles + simmering golden chicken noodle broth!"""
    prof = [
        (0.000, 0.000), (0.058, 0.000), (0.062, 0.006), (0.063, 0.066),
        (0.066, 0.069), (0.058, 0.069), (0.057, 0.006), (0.000, 0.006),
    ]
    m_st = mat_metal("stockpot_steel", "#cdd4dc", rough=0.18)
    _link(_lathe_mesh("steel_stockpot", prof, segs=48), parent, m_st)
    # Dual side loop handles
    for sx in (-0.066, 0.066):
        bpy.ops.mesh.primitive_torus_add(major_radius=0.012, minor_radius=0.0032, location=(sx, 0, 0.052), rotation=(0, math.pi / 2, 0))
        _link(bpy.context.object, parent, m_st)
    # Golden shimmering broth surface + floating carrot coins, egg noodles, herbs!
    _link(_cyl("pot_broth", 0.057, 0.006, (0, 0, 0.044), segs=40), parent, mat_liquid("chicken_broth", "#e3a730", trans=0.35, rough=0.04))
    m_car = mat_petal("carrot_coin", "#eb6a1a")
    m_noo = mat_petal("egg_noodle", "#f5df93")
    m_hrb = mat_petal("parsley_herb", "#2e7a2b")
    for i, (cx, cy) in enumerate(((-0.022, 0.015), (0.018, -0.020), (0.024, 0.018), (-0.015, -0.024))):
        _link(_cyl(f"carrot_{i}", 0.0075, 0.003, (cx, cy, 0.0472), (0.1, 0.05, i), segs=18), parent, m_car)
    for i, (nx, ny, rz) in enumerate(((0.0, 0.005, 0.4), (-0.020, -0.005, 1.2), (0.015, 0.005, -0.6))):
        _link(_ellipsoid(f"noodle_{i}", (0.018, 0.0045, 0.0025), (nx, ny, 0.0470), (0, 0, rz), segs=14), parent, m_noo)
    for i, (hx, hy) in enumerate(((0.005, 0.022), (-0.026, -0.002), (0.006, -0.012), (-0.005, 0.002))):
        _link(_ellipsoid(f"herb_{i}", (0.004, 0.0025, 0.001), (hx, hy, 0.0478), (0, 0, i), segs=10), parent, m_hrb)


def build_soup_bowl(parent: bpy.types.Object) -> None:
    """Artisan speckled ceramic soup bowl filled with golden chicken noodle soup!"""
    prof = [
        (0.000, 0.000), (0.020, 0.000), (0.028, 0.014), (0.033, 0.036),
        (0.034, 0.050), (0.030, 0.050), (0.028, 0.034), (0.022, 0.012), (0.000, 0.006),
    ]
    _link(_lathe_mesh("artisan_soup_bowl", prof, segs=44), parent, mat_ceramic("bowl_stoneware", "#efe9dc", speckle_hex="#7d5c40", rough=0.16, coat=0.88))
    _link(_cyl("bowl_broth", 0.028, 0.005, (0, 0, 0.034), segs=36), parent, mat_liquid("chicken_broth", "#e3a730", trans=0.35, rough=0.04))
    _link(_cyl("bowl_carrot_1", 0.006, 0.0025, (-0.009, 0.008, 0.0368), segs=16), parent, mat_petal("carrot_coin", "#eb6a1a"))
    _link(_cyl("bowl_carrot_2", 0.0055, 0.0025, (0.010, -0.007, 0.0368), segs=16), parent, mat_petal("carrot_coin", "#eb6a1a"))
    _link(_ellipsoid("bowl_noodle", (0.013, 0.0038, 0.002), (0.002, 0.003, 0.0368), (0, 0, 0.5), segs=14), parent, mat_petal("egg_noodle", "#f5df93"))


def build_flower_vase(parent: bpy.types.Object) -> None:
    """Artisan matte-stoneware Ikebana centerpiece vessel with clear water & traditional brass pin-frog (kenzan)!"""
    prof = [
        (0.000, 0.000), (0.044, 0.000), (0.062, 0.012), (0.066, 0.028),
        (0.063, 0.042), (0.060, 0.044), (0.056, 0.043), (0.057, 0.014), (0.042, 0.005), (0.000, 0.005),
    ]
    vase = _lathe_mesh("ikebana_ceramic_vase", prof, segs=64)
    _link(vase, parent, mat_ceramic("vase_stoneware_warm", "#e8e0d2", speckle_hex="#8f8270", rough=0.38, coat=0.28))
    # Clear florist water surface inside vessel
    _link(_cyl("vase_water", 0.055, 0.003, (0, 0, 0.022), segs=40), parent, mat_liquid("vase_clear_water", "#e8f6fa", trans=0.92, rough=0.02))
    # Traditional Japanese brass kenzan pin-frog resting on the vessel floor
    m_br = mat_metal("kenzan_brass", "#b89036", rough=0.28)
    _link(_cyl("kenzan_base", 0.024, 0.006, (0, 0, 0.008), segs=28), parent, m_br)
    for k in range(12):
        ang = 2.0 * math.pi * k / 12.0
        _link(_cyl(f"kenzan_pin_{k}", 0.0009, 0.009, (0.014 * math.cos(ang), 0.014 * math.sin(ang), 0.013), segs=6), parent, m_br)


def _curved_stem(name: str, pts: list[tuple[float, float, float]], radius: float, parent: bpy.types.Object, mat: bpy.types.Material) -> None:
    cd = bpy.data.curves.new(name + "_curve", type="CURVE")
    cd.dimensions = "3D"
    cd.bevel_depth = radius
    cd.bevel_resolution = 4
    cd.use_fill_caps = True
    sp = cd.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for i, (x, y, z) in enumerate(pts):
        sp.points[i].co = (x, y, z, 1.0)
    _link(bpy.data.objects.new(name, cd), parent, mat, smooth=True)


def build_flower_stem(parent: bpy.types.Object, bloom_hex: str, height: float, species: str = "rose") -> None:
    """Botanical cut flower stem: gracefully curved stem, pointed leaves & 24-petal cupped rose/ranunculus/eucalyptus!"""
    m_stem = mat_petal("botanical_stem_deep", "#2f572b")
    m_leaf = mat_petal("botanical_leaf_rich", "#376b30")
    m_euc = mat_petal("eucalyptus_sage", "#6d8c78")
    m_blm = mat_petal(f"petal_{bloom_hex}", bloom_hex)
    # Tiny subtle bronze florist pin-base (no giant green plastic puck!)
    _link(_cyl("stem_pin_base", 0.0045, 0.004, (0, 0, 0.002), segs=16), parent, mat_metal("stem_bronze_base", "#6b5a3e", rough=0.45))

    # Gracefully arched organic stem curve
    lean_x = 0.006 if height > 0.08 else -0.004
    lean_y = 0.003
    pts = [
        (0.0, 0.0, 0.003),
        (lean_x * 0.25, lean_y * 0.3, height * 0.32),
        (lean_x * 0.72, lean_y * 0.7, height * 0.68),
        (lean_x, lean_y, height - 0.008),
    ]
    _curved_stem("stem_stalk", pts, 0.0019, parent, m_stem)

    if species == "eucalyptus":
        # Authentic silver-dollar eucalyptus sprig: 10 alternating paired round sage leaves climbing the curved branch!
        for k in range(5):
            frac = 0.26 + k * 0.17
            sx = lean_x * frac
            sy = lean_y * frac
            sz = height * frac
            sc = (0.0115 - k * 0.0010, 0.0095 - k * 0.0008, 0.0009)
            for side in (-1.0, 1.0):
                ang = side * (0.45 + 0.15 * k)
                lf = _ellipsoid(f"euc_leaf_{k}_{side:.0f}", sc, (sx + side * 0.009, sy + (k % 2 - 0.5) * 0.004, sz), (0.25 * side, -0.32 * side, ang), segs=14)
                _link(lf, parent, m_euc)
        # Delicate crown leaves at tip
        _link(_ellipsoid("euc_tip", (0.007, 0.006, 0.0009), (lean_x, lean_y, height - 0.003), (0.15, -0.2, 0.4), segs=14), parent, m_euc)
        return

    # Arched tapered botanical stem leaves
    for li, (frac, side, yaw) in enumerate(((0.38, 1.0, 0.35), (0.58, -1.0, -0.45), (0.72, 0.6, 1.25))):
        lx = lean_x * frac + side * 0.010
        ly = lean_y * frac + (0.004 if li == 2 else 0.0)
        lz = height * frac
        lf = _ellipsoid(f"bot_leaf_{li}", (0.013, 0.0048, 0.0010), (lx, ly, lz), (0.22, -0.52 * side, yaw), segs=14)
        _link(lf, parent, m_leaf)

    bx, by, bz = lean_x, lean_y, height - 0.007
    # Slender green calyx sepals cupping the base of the bloom
    for k in range(5):
        ang = 2.0 * math.pi * k / 5.0
        sep = _ellipsoid(f"calyx_{k}", (0.007, 0.0022, 0.0008), (bx + 0.005 * math.cos(ang), by + 0.005 * math.sin(ang), bz - 0.003), (0, 0.95, ang), segs=10)
        _link(sep, parent, m_stem)

    if species == "hydrangea":
        # Lush clustered botanical hydrangea florets (16 delicate 4-petal mini blossoms!)
        for k in range(16):
            ang = k * 2.39996
            rad = 0.014 * math.sqrt((k + 0.5) / 16.0)
            fz = bz + 0.010 * math.cos(rad / 0.016 * 1.2)
            fx, fy = bx + rad * math.cos(ang), by + rad * math.sin(ang)
            for p in range(4):
                pa = ang + p * (math.pi / 2.0)
                fl = _ellipsoid(f"hyd_{k}_{p}", (0.0042, 0.0032, 0.0009), (fx + 0.0026 * math.cos(pa), fy + 0.0026 * math.sin(pa), fz), (0.25, 0.35, pa), segs=10)
                _link(fl, parent, m_blm)
        return

    # Authentic multi-layered cupped English garden rose / ranunculus (22 thin wafer petals in 3 spiral rings!)
    rings_spec = (
        (5, 0.0035, 0.25, 0.004, (0.0055, 0.0048, 0.0009)),   # tight inner rose bud spiral
        (7, 0.0078, 0.62, 0.002, (0.0078, 0.0068, 0.0009)),   # cupped middle whorl
        (10, 0.0128, 1.05, -0.001, (0.0095, 0.0080, 0.0009)), # gracefully unfurled outer petals
    )
    for ri, (n_pet, rad, tilt, dz, sc) in enumerate(rings_spec):
        for k in range(n_pet):
            ang = 2.0 * math.pi * k / n_pet + ri * 0.52
            px = bx + rad * math.cos(ang)
            py = by + rad * math.sin(ang)
            pet = _ellipsoid(f"rose_pet_{ri}_{k}", sc, (px, py, bz + dz), (0.12, tilt, ang), segs=14)
            _link(pet, parent, m_blm)


def build_terracotta_pot(parent: bpy.types.Object, *, with_leaves: bool = True, radius: float = 0.052, height: float = 0.056) -> None:
    """Porous terracotta planter with textured soil + perlite specks and lush multi-stem botanical foliage!"""
    r_bot = radius * 0.74
    prof = [
        (0.000, 0.000), (r_bot, 0.000), (radius * 0.94, height * 0.80), (radius, height * 0.82),
        (radius, height), (radius * 0.88, height), (radius * 0.85, height * 0.14), (0.000, height * 0.14),
    ]
    _link(_lathe_mesh("terracotta_planter", prof, segs=44), parent, mat_terracotta())
    soil_z = height * 0.48 if with_leaves else height * 0.78
    m_soil = mat_wood("dark_soil", "#3b2616", "#1f1209", scale=55.0, rough=0.95, bump=0.45)
    _link(_cyl("potting_soil", radius * 0.84, 0.008, (0, 0, soil_z), segs=32), parent, m_soil)
    # Tiny realistic white perlite mineral specks scattered across dark potting soil
    m_perl = mat_ceramic("soil_perlite", "#e8e3d5", rough=0.78, coat=0.05)
    for k in range(10):
        ang = k * 2.39996
        pr = radius * 0.62 * math.sqrt((k + 0.5) / 10.0)
        _link(_ellipsoid(f"perlite_{k}", (0.0018, 0.0014, 0.0010), (pr * math.cos(ang), pr * math.sin(ang), soil_z + 0.0044), (0, 0, ang), segs=8), parent, m_perl)

    m_leaf_dk = mat_petal("ficus_leaf_dark", "#266126")
    m_leaf_lt = mat_petal("ficus_leaf_bright", "#3d8534")
    m_stem = mat_petal("ficus_stem", "#2b5226")
    if with_leaves:
        # Multi-stem lush Pothos/Ficus clustered cleanly along the rear inner arc so front soil stays 100% open for pouring!
        stems = [
            ((-0.012, radius * 0.52), (-0.022, radius * 0.76, soil_z + 0.052), m_leaf_dk),
            ((0.000, radius * 0.58), (0.002, radius * 0.84, soil_z + 0.064), m_leaf_lt),
            ((0.014, radius * 0.50), (0.024, radius * 0.74, soil_z + 0.048), m_leaf_dk),
        ]
        for si, ((bx, by), (tx, ty, tz), lmat) in enumerate(stems):
            _curved_stem(
                f"plant_stem_{si}",
                [(bx, by, soil_z + 0.002), ((bx + tx) * 0.5, (by + ty) * 0.5, (soil_z + tz) * 0.52), (tx, ty, tz)],
                0.0019,
                parent,
                m_stem,
            )
            # 3-4 varied graceful arched leaves per stem (11 lush leaves total!)
            for li, (frac, ox, oy, sc, rot) in enumerate((
                (0.48, -0.012, -0.006, (0.014, 0.0085, 0.0012), (0.28, 0.42, 0.4)),
                (0.74, 0.013, 0.004, (0.016, 0.0095, 0.0012), (-0.22, -0.40, -0.3)),
                (1.00, 0.000, 0.008, (0.018, 0.0110, 0.0013), (-0.38, 0.12 * (si - 1), 0.15 * si)),
            )):
                px = bx + (tx - bx) * frac + ox
                py = by + (ty - by) * frac + oy
                pz = soil_z + (tz - soil_z) * frac
                _link(_ellipsoid(f"pl_lf_{si}_{li}", sc, (px, py, pz), rot, segs=16), parent, lmat if li % 2 == 0 else m_leaf_lt)
    else:
        # Bushy fresh culinary basil plant (4 stems + 16 varied cupped glossy leaves + clay saucer!)
        for s in range(4):
            sa = s * (math.pi / 2.0) + 0.35
            bx, by = 0.006 * math.cos(sa), 0.006 * math.sin(sa)
            tx, ty = 0.012 * math.cos(sa), 0.012 * math.sin(sa)
            _curved_stem(f"basil_st_{s}", [(bx, by, soil_z + 0.002), (tx, ty, soil_z + 0.028)], 0.0014, parent, m_stem)
            for k in range(4):
                ka = sa + k * 1.55
                r_off = 0.008 + (k % 2) * 0.006
                lz = soil_z + 0.011 + k * 0.0055
                _link(_ellipsoid(f"basil_lf_{s}_{k}", (0.011, 0.0072, 0.0014), (tx * 0.5 + r_off * math.cos(ka), ty * 0.5 + r_off * math.sin(ka), lz), (0.25, -0.45, ka), segs=14), parent, m_leaf_lt if k >= 2 else m_leaf_dk)


def build_watering_can(parent: bpy.types.Object) -> None:
    """Sculpted satin-brass indoor watering can with long slender spout & curved handle!"""
    m_br = mat_metal("satin_brass", "#d4a644", rough=0.22)
    prof = [(0, 0), (0.025, 0), (0.025, 0.056), (0.019, 0.064), (0.016, 0.064), (0.016, 0.056), (0.021, 0.005), (0, 0.005)]
    _link(_lathe_mesh("brass_can_body", prof, segs=36), parent, m_br)
    _link(_cyl("can_spout", 0.004, 0.046, (0.028, 0, 0.040), (0, 0.72, 0), segs=16), parent, m_br)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.018, minor_radius=0.0032, location=(-0.024, 0, 0.036), rotation=(math.pi / 2, 0, 0))
    _link(bpy.context.object, parent, m_br)
    _link(_cyl("can_water", 0.015, 0.003, (0, 0, 0.052), segs=20), parent, mat_liquid("clear_water", "#5eb8f5", trans=0.85, rough=0.02))


def build_folded_garment(parent: bpy.types.Object, hex_col: str, size: tuple[float, float, float], *, silk: bool = False) -> None:
    """Soft folded crewneck T-shirt with sculpted ribbed neckline collar & subtle tucked side folds!"""
    sx, sy, sz = size
    m_fab = mat_fabric(f"fabric_{hex_col}_{silk}", hex_col, silk=silk)
    # Soft single folded cotton block with subtle tucked sleeve ridges along the edges (NOT 2 stacked soap bars!)
    _link(_rounded_box("tee_body", (sx, sy, sz * 0.90), (0, 0, sz * 0.46), min(sx, sy, sz) * 0.22, segs=4), parent, m_fab)
    # Subtle side folded-sleeve tuck seams on bottom layer
    _link(_rounded_box("tee_fold_under", (sx * 0.92, sy * 0.96, sz * 0.34), (0, 0, sz * 0.18), min(sx, sy, sz) * 0.16, segs=3), parent, m_fab)
    # Sculpted curved ribbed crewneck collar at the +y top edge so it immediately reads as a folded shirt!
    bpy.ops.mesh.primitive_torus_add(
        major_radius=sx * 0.24,
        minor_radius=0.0028,
        major_segments=28,
        minor_segments=12,
        location=(0, sy * 0.36, sz * 0.91),
    )
    col = bpy.context.object
    col.scale = (1.0, 0.72, 0.55)
    _link(col, parent, m_fab)
    # Subtle dark neck opening shadow inside collar
    _link(_cyl("tee_neck_opening", sx * 0.19, 0.0018, (0, sy * 0.36, sz * 0.905), segs=24), parent, mat_fabric(f"neck_in_{hex_col}", "#22262e", rough=0.92))


def build_folded_sweater(parent: bpy.types.Object, hex_col: str, size: tuple[float, float, float]) -> None:
    """Chunky cable-knit folded wool sweater with ribbed roll collar & folded cuff!"""
    sx, sy, sz = size
    # High-relief knit fabric shader
    name = f"chunky_knit_{hex_col}"
    if name in bpy.data.materials:
        m_kn = bpy.data.materials[name]
    else:
        m_kn, nt, bsdf = _new_bsdf(name)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        wv = nt.nodes.new("ShaderNodeTexWave")
        wv.wave_type = "BANDS"
        wv.inputs["Scale"].default_value = 95.0
        wv.inputs["Distortion"].default_value = 4.2
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = 0.45
        bmp.inputs["Distance"].default_value = 0.0018
        nt.links.new(tc.outputs["Object"], wv.inputs["Vector"])
        nt.links.new(wv.outputs["Fac"], bmp.inputs["Height"])
        nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
        _set_input(bsdf, "Base Color", _rgba(hex_col))
        _set_input(bsdf, "Roughness", 0.92)
        _set_input(bsdf, "Sheen Weight", 0.85)
        _set_input(bsdf, "Sheen Roughness", 0.75)

    _link(_rounded_box("sw_body", (sx, sy, sz * 0.88), (0, 0, sz * 0.45), min(sx, sy, sz) * 0.28, segs=4), parent, m_kn)
    # Sculpted thick ribbed sweater collar roll along +y top edge
    bpy.ops.mesh.primitive_torus_add(
        major_radius=sx * 0.25,
        minor_radius=0.0042,
        major_segments=28,
        minor_segments=12,
        location=(0, sy * 0.30, sz * 0.88),
    )
    _link(bpy.context.object, parent, m_kn)
    # Tucked ribbed cuff band across lower front
    _link(_rounded_box("sw_cuff", (sx * 0.86, 0.012, 0.0045), (0, -sy * 0.32, sz * 0.88), 0.002), parent, m_kn)


def build_folded_silk_blouse(parent: bpy.types.Object, hex_col: str, size: tuple[float, float, float]) -> None:
    """Lustrous champagne charmeuse silk blouse with notched lapel collar & mother-of-pearl buttons!"""
    sx, sy, sz = size
    m_slk = mat_fabric(f"charmeuse_{hex_col}", hex_col, silk=True)
    m_btn = mat_ceramic("silk_pearl_btn", "#fbf8f0", rough=0.10, coat=0.95)
    _link(_rounded_box("silk_body", (sx, sy, sz * 0.88), (0, 0, sz * 0.45), min(sx, sy, sz) * 0.30, segs=4), parent, m_slk)
    # Soft notched V-lapel collar flaps
    for sgn, ang in ((-1.0, -0.42), (1.0, 0.42)):
        lp = _rounded_box(f"silk_lapel_{sgn:.0f}", (0.013, 0.018, 0.0024), (sgn * 0.010, sy * 0.26, sz * 0.90), 0.001)
        lp.rotation_euler = Euler((0.06, 0, ang))
        _link(lp, parent, m_slk)
    for ib, by in enumerate((0.002, -0.012)):
        _link(_cyl(f"silk_btn_{ib}", 0.0018, 0.0012, (0, by, sz * 0.91), segs=14), parent, m_btn)


def build_dresser_tray(parent: bpy.types.Object, size: tuple[float, float, float], name: str) -> None:
    """Heirloom mitered oak dresser drawer organizer with oatmeal linen liner & brushed brass front label pull!"""
    sx, sy, sz = size
    m_wd = mat_wood(f"dresser_{name}", "#ba8c58", "#8f6234", scale=3.5, rough=0.30, bump=0.05)
    m_lin = mat_fabric("dresser_linen_liner", "#e6dfd2", rough=0.86)
    m_br = mat_metal("dresser_brass_pull", "#d4a644", rough=0.18)
    wt = 0.0065
    # Linen-lined interior bottom pad
    _link(_rounded_box(f"{name}_fl", (sx - 2 * wt, sy - 2 * wt, 0.006), (0, 0, 0.003), 0.001), parent, m_lin)
    # 4 clean non-overlapping solid oak walls (zero corner overlap gaps!)
    for tag, dims, pos in (
        ("n", (sx, wt, sz), (0, sy / 2 - wt / 2, sz / 2)),
        ("s", (sx, wt, sz), (0, -sy / 2 + wt / 2, sz / 2)),
        ("e", (wt, sy - 2 * wt, sz), (sx / 2 - wt / 2, 0, sz / 2)),
        ("w", (wt, sy - 2 * wt, sz), (-sx / 2 + wt / 2, 0, sz / 2)),
    ):
        _link(_rounded_box(f"{name}_{tag}", dims, pos, 0.0016), parent, m_wd)
    # Brushed brass drawer label-frame pull on the front (-y) face
    _link(_rounded_box(f"{name}_pull", (0.036, 0.003, 0.011), (0, -sy / 2 - 0.001, sz * 0.56), 0.0008), parent, m_br)
    _link(_rounded_box(f"{name}_card", (0.026, 0.002, 0.0065), (0, -sy / 2 - 0.0018, sz * 0.56), 0.0003), parent, m_lin)


def build_wooden_tray(parent: bpy.types.Object, size: tuple[float, float, float], name: str, col_a: str = "#b88652", col_b: str = "#8a5c30") -> None:
    sx, sy, sz = size
    wt = 0.006
    m_wd = mat_wood(f"tray_{name}", col_a, col_b, scale=3.5, rough=0.34, bump=0.06)
    _link(_rounded_box(f"{name}_fl", (sx - 2 * wt, sy - 2 * wt, 0.006), (0, 0, 0.003), 0.0012), parent, m_wd)
    for tag, dims, pos in (
        ("n", (sx, wt, sz), (0, sy / 2 - wt / 2, sz / 2)),
        ("s", (sx, wt, sz), (0, -sy / 2 + wt / 2, sz / 2)),
        ("e", (wt, sy - 2 * wt, sz), (sx / 2 - wt / 2, 0, sz / 2)),
        ("w", (wt, sy - 2 * wt, sz), (-sx / 2 + wt / 2, 0, sz / 2)),
    ):
        _link(_rounded_box(f"{name}_{tag}", dims, pos, 0.0015), parent, m_wd)


def build_carryon_suitcase(parent: bpy.types.Object) -> None:
    """Authentic open clamshell hardshell carry-on suitcase (Rimowa/Away style) with ribbed shell,
    4 dual-spinner wheels, aluminum telescoping trolley handle, TSA latches & interior straps!"""
    m_shell = mat_ceramic("navy_polycarb_shell", "#1b2e47", rough=0.22, coat=0.72)
    m_rib = mat_ceramic("navy_polycarb_rib", "#223a59", rough=0.20, coat=0.78)
    m_alu = mat_metal("suitcase_aluminum", "#cfd6df", rough=0.18)
    m_blk = mat_ceramic("suitcase_grip_blk", "#191c21", rough=0.45, coat=0.15)
    m_in = mat_fabric("suitcase_lining", "#4f6075", rough=0.80)
    m_strap = mat_fabric("suitcase_elastic_strap", "#202733", rough=0.68)

    # Recessed interior quilted floor & perimeter zipper welt
    _link(_rounded_box("case_fl", (0.214, 0.144, 0.006), (0, 0, 0.004), 0.0015), parent, m_in)
    # 4 thick beveled polycarbonate outer shell walls
    for tag, dims, pos in (
        ("n", (0.224, 0.008, 0.036), (0, 0.074, 0.020)),
        ("s", (0.224, 0.008, 0.036), (0, -0.074, 0.020)),
        ("e", (0.008, 0.154, 0.036), (0.110, 0, 0.020)),
        ("w", (0.008, 0.154, 0.036), (-0.110, 0, 0.020)),
    ):
        _link(_rounded_box(f"case_{tag}", dims, pos, 0.0028), parent, m_shell)

    # Signature horizontal molded Rimowa polycarbonate ribs along outer walls
    for iz, rz in enumerate((0.011, 0.020, 0.029)):
        _link(_rounded_box(f"rib_s_{iz}", (0.218, 0.0025, 0.0032), (0, -0.0785, rz), 0.001), parent, m_rib)
        _link(_rounded_box(f"rib_n_{iz}", (0.218, 0.0025, 0.0032), (0, 0.0785, rz), 0.001), parent, m_rib)
        _link(_rounded_box(f"rib_e_{iz}", (0.0025, 0.148, 0.0032), (0.1145, 0, rz), 0.001), parent, m_rib)
        _link(_rounded_box(f"rib_w_{iz}", (0.0025, 0.148, 0.0032), (-0.1145, 0, rz), 0.001), parent, m_rib)

    # Brushed aluminum corner bumper guards + perimeter silver zipper trim
    for sx in (-0.110, 0.110):
        for sy in (-0.074, 0.074):
            _link(_rounded_box(f"bumper_{sx:.2f}_{sy:.2f}", (0.014, 0.014, 0.038), (sx, sy, 0.020), 0.003), parent, m_alu)
    for tag, dims, pos in (
        ("zn", (0.220, 0.003, 0.003), (0, 0.074, 0.0385)),
        ("zs", (0.220, 0.003, 0.003), (0, -0.074, 0.0385)),
        ("ze", (0.003, 0.148, 0.003), (0.110, 0, 0.0385)),
        ("zw", (0.003, 0.148, 0.003), (-0.110, 0, 0.0385)),
    ):
        _link(_rounded_box(f"zip_{tag}", dims, pos, 0.0008), parent, m_alu)

    # Twin brushed-silver TSA latch locks + side carry grip on the front (-y) wall
    for lx in (-0.056, 0.056):
        _link(_rounded_box(f"tsa_latch_{lx:.2f}", (0.018, 0.005, 0.012), (lx, -0.079, 0.024), 0.0015), parent, m_alu)
    _link(_rounded_box("side_carry_handle", (0.052, 0.007, 0.008), (0.0, -0.082, 0.020), 0.0025), parent, m_blk)

    # 4 genuine dual-spinner 360-deg caster wheels mounted along the bottom corners
    for wx in (-0.094, 0.094):
        for wy in (-0.068, 0.068):
            _link(_cyl(f"wheel_housing_{wx:.2f}_{wy:.2f}", 0.0065, 0.008, (wx, wy, 0.006), segs=16), parent, m_alu)
            _link(_cyl(f"wheel_tire_{wx:.2f}_{wy:.2f}", 0.009, 0.006, (wx, wy * 1.12, 0.009), (0, math.pi / 2, 0), segs=20), parent, m_blk)

    # Dual-tube brushed aluminum telescoping trolley handle extending along +x end
    for ty in (-0.028, 0.028):
        _link(_cyl(f"trolley_tube_{ty:.2f}", 0.0032, 0.058, (0.138, ty, 0.019), (0, math.pi / 2, 0), segs=16), parent, m_alu)
    _link(_rounded_box("trolley_grip_bar", (0.011, 0.070, 0.010), (0.168, 0.0, 0.019), 0.0035), parent, m_blk)

    # Criss-cross interior elastic compression straps + center brushed buckle (on right open half)
    _link(_rounded_box("strap_diag1", (0.092, 0.009, 0.0018), (0.044, 0.0, 0.0082), 0.0005), parent, m_strap)
    s1 = bpy.context.object
    s1.rotation_euler = Euler((0, 0, 0.62))
    _link(_rounded_box("strap_diag2", (0.092, 0.009, 0.0018), (0.044, 0.0, 0.0082), 0.0005), parent, m_strap)
    s2 = bpy.context.object
    s2.rotation_euler = Euler((0, 0, -0.62))
    _link(_rounded_box("strap_buckle", (0.014, 0.014, 0.0035), (0.044, 0.0, 0.0095), 0.0015), parent, m_alu)


def build_suitcase_lid(parent: bpy.types.Object) -> None:
    """Matching ribbed navy polycarbonate clamshell cover flap with corner bumpers & silver zipper pull."""
    m_shell = mat_ceramic("navy_polycarb_shell", "#1b2e47", rough=0.22, coat=0.72)
    m_rib = mat_ceramic("navy_polycarb_rib", "#223a59", rough=0.20, coat=0.78)
    m_alu = mat_metal("suitcase_aluminum", "#cfd6df", rough=0.18)
    _link(_rounded_box("lid_shell", (0.064, 0.130, 0.011), (0, 0, 0.0055), 0.0032), parent, m_shell)
    for iy, ry in enumerate((-0.042, -0.021, 0.0, 0.021, 0.042)):
        _link(_rounded_box(f"lid_rib_{iy}", (0.058, 0.0045, 0.0025), (0, ry, 0.0115), 0.001), parent, m_rib)
    for sx in (-0.029, 0.029):
        for sy in (-0.061, 0.061):
            _link(_rounded_box(f"lid_bump_{sx:.2f}_{sy:.2f}", (0.008, 0.008, 0.012), (sx, sy, 0.006), 0.002), parent, m_alu)
    _link(_rounded_box("lid_zip_pull", (0.006, 0.014, 0.003), (0.032, 0.0, 0.006), 0.001), parent, m_alu)


def build_collared_dress_shirt(parent: bpy.types.Object) -> None:
    """Folded sky-blue Oxford cotton button-down dress shirt with sculpted V-collar & pearl buttons!"""
    m_ox = mat_fabric("oxford_cotton_blue", "#6a8fb3", rough=0.78)
    m_ox_hi = mat_fabric("oxford_cotton_collar", "#84a8ca", rough=0.74)
    m_btn = mat_ceramic("pearl_button", "#f7f4eb", rough=0.12, coat=0.90)
    # Soft folded shirt body
    _link(_rounded_box("shirt_base", (0.056, 0.052, 0.011), (0, 0, 0.0055), 0.004, segs=4), parent, m_ox)
    _link(_rounded_box("shirt_top_fold", (0.054, 0.050, 0.011), (0, 0, 0.0155), 0.004, segs=4), parent, m_ox)
    # Front vertical button placket strip
    _link(_rounded_box("shirt_placket", (0.009, 0.042, 0.0022), (0, -0.004, 0.0215), 0.0008), parent, m_ox_hi)
    # Sculpted two-flap folded button-down collar at +y edge
    _link(_rounded_box("collar_band", (0.028, 0.009, 0.0055), (0, 0.021, 0.0225), 0.002), parent, m_ox_hi)
    for sx, ang in ((-0.011, -0.45), (0.011, 0.45)):
        fl = _rounded_box(f"collar_flap_{sx:.2f}", (0.014, 0.016, 0.0026), (sx, 0.015, 0.0235), 0.001)
        fl.rotation_euler = Euler((0.08, 0, ang))
        _link(fl, parent, m_ox_hi)
    # 3 tiny pearlescent buttons down the placket
    for ib, by in enumerate((0.005, -0.007, -0.019)):
        _link(_cyl(f"shirt_btn_{ib}", 0.0021, 0.0014, (0, by, 0.0230), segs=14), parent, m_btn)


def build_vintage_watch_box(parent: bpy.types.Object) -> None:
    """Open polished burl-walnut luxury watch case displaying a gold-bezel heirloom wristwatch on cream velvet!"""
    m_wal = mat_wood("burl_walnut_watchbox", "#5c3419", "#361c0b", scale=12.0, rough=0.18, bump=0.05)
    m_vel = mat_fabric("watch_cream_velvet", "#ede4cf", rough=0.88)
    m_gold = mat_metal("heirloom_gold", "#e3b74f", rough=0.14)
    m_dial = mat_ceramic("watch_ivory_dial", "#faf6eb", rough=0.10, coat=0.92)
    m_ltr = mat_fabric("watch_leather_strap", "#472512", rough=0.42)
    m_blk = mat_metal("watch_hands", "#1c1f24", rough=0.25)

    # Outer open walnut case walls + brass front clasp
    _link(_rounded_box("wbox_fl", (0.044, 0.044, 0.005), (0, 0, 0.0025), 0.0015), parent, m_wal)
    for tag, dims, pos in (
        ("n", (0.046, 0.0045, 0.018), (0, 0.0208, 0.009)),
        ("s", (0.046, 0.0045, 0.018), (0, -0.0208, 0.009)),
        ("e", (0.0045, 0.046, 0.018), (0.0208, 0, 0.009)),
        ("w", (0.0045, 0.046, 0.018), (-0.0208, 0, 0.009)),
    ):
        _link(_rounded_box(f"wbox_{tag}", dims, pos, 0.0014), parent, m_wal)
    _link(_rounded_box("wbox_clasp", (0.009, 0.0025, 0.0045), (0, -0.0235, 0.013), 0.0008), parent, m_gold)
    # Soft cream velvet pillow inside box
    _link(_rounded_box("wbox_pillow", (0.033, 0.032, 0.012), (0, 0, 0.010), 0.0045, segs=4), parent, m_vel)
    # Stitched espresso leather watch strap wrapping the velvet pillow
    _link(_rounded_box("watch_strap", (0.011, 0.035, 0.0145), (0, 0, 0.0108), 0.003, segs=3), parent, m_ltr)
    # Sculpted gold wristwatch case, lugs, crown, ivory dial & dark hands!
    _link(_cyl("watch_case", 0.0105, 0.0045, (0, 0, 0.0192), segs=28), parent, m_gold)
    _link(_cyl("watch_crown", 0.0022, 0.0035, (0.0115, 0, 0.0192), (0, math.pi / 2, 0), segs=12), parent, m_gold)
    _link(_cyl("watch_dial", 0.0085, 0.0012, (0, 0, 0.0214), segs=28), parent, m_dial)
    h1 = _rounded_box("watch_hand_h", (0.0012, 0.0052, 0.0008), (0.0012, 0.0022, 0.0222), 0.0002)
    h1.rotation_euler = Euler((0, 0, -0.45))
    _link(h1, parent, m_blk)
    h2 = _rounded_box("watch_hand_m", (0.0010, 0.0068, 0.0008), (-0.0022, 0.0015, 0.0223), 0.0002)
    h2.rotation_euler = Euler((0, 0, 0.95))
    _link(h2, parent, m_blk)


def build_passport_wallet(parent: bpy.types.Object) -> None:
    """Burgundy pebble-leather passport booklet with gold embossed crest & peeking white printed boarding pass!"""
    m_ltr = mat_fabric("passport_burgundy", "#7d1c22", rough=0.48)
    m_gold = mat_metal("passport_gold_foil", "#e8c254", rough=0.18)
    m_pg = mat_ceramic("passport_pages", "#f5f1e6", rough=0.65, coat=0.05)
    m_bp = mat_ceramic("boarding_pass_paper", "#faf9f5", rough=0.52, coat=0.08)
    m_air = mat_ceramic("airline_stripe_blue", "#1e5ba8", rough=0.35, coat=0.20)
    m_ink = mat_ceramic("barcode_ink", "#1e2229", rough=0.60, coat=0.0)

    # Cream page block sandwiched in stitched burgundy cover
    _link(_rounded_box("pp_pages", (0.041, 0.052, 0.0065), (0.001, 0, 0.0055), 0.001), parent, m_pg)
    _link(_rounded_box("pp_cover_bot", (0.043, 0.055, 0.0022), (0, 0, 0.0015), 0.0008), parent, m_ltr)
    _link(_rounded_box("pp_cover_top", (0.043, 0.055, 0.0022), (0, 0, 0.0098), 0.0008), parent, m_ltr)
    _link(_rounded_box("pp_spine", (0.004, 0.055, 0.0105), (-0.0205, 0, 0.0056), 0.0012), parent, m_ltr)
    # Embossed gold crest circle + passport title bar
    _link(_cyl("pp_crest", 0.0075, 0.0008, (0.001, 0.002, 0.0112), segs=24), parent, m_gold)
    _link(_rounded_box("pp_title_bar", (0.020, 0.0028, 0.0008), (0.001, 0.016, 0.0112), 0.0002), parent, m_gold)
    # Peeking crisp white airline boarding pass sticking out top-right edge!
    bp = _rounded_box("boarding_pass", (0.030, 0.046, 0.0012), (0.010, 0.016, 0.0075), 0.0004)
    bp.rotation_euler = Euler((0, 0, -0.16))
    _link(bp, parent, m_bp)
    st = _rounded_box("bp_airline_header", (0.029, 0.0065, 0.0014), (0.013, 0.034, 0.0076), 0.0002)
    st.rotation_euler = Euler((0, 0, -0.16))
    _link(st, parent, m_air)
    bc = _rounded_box("bp_barcode", (0.018, 0.0045, 0.0014), (0.011, 0.024, 0.0076), 0.0002)
    bc.rotation_euler = Euler((0, 0, -0.16))
    _link(bc, parent, m_ink)


def build_boarding_earbuds(parent: bpy.types.Object) -> None:
    """Glossy pearl-white AirPods-style wireless earbuds charging case with silver hinge & glowing green LED!"""
    m_wht = mat_ceramic("airpods_gloss_white", "#f8f9fb", rough=0.06, coat=0.95)
    m_seam = mat_metal("airpods_hinge_silver", "#c8d0d8", rough=0.14)
    m_led = mat_emissive("airpods_status_led", "#2de36a", strength=4.5)

    _link(_rounded_box("airpods_body", (0.038, 0.028, 0.017), (0, 0, 0.0085), 0.0065, segs=5), parent, m_wht)
    # Subtle lid parting seam line & silver rear hinge
    _link(_rounded_box("airpods_seam", (0.0384, 0.0284, 0.0008), (0, 0, 0.0125), 0.0002), parent, m_seam)
    _link(_rounded_box("airpods_hinge", (0.016, 0.002, 0.004), (0, 0.0138, 0.0125), 0.0008), parent, m_seam)
    # Tiny glowing emerald pairing LED dot on front face
    _link(_cyl("airpods_led", 0.0013, 0.001, (0, -0.014, 0.0095), (math.pi / 2, 0, 0), segs=12), parent, m_led)


def build_camera_body(parent: bpy.types.Object) -> None:
    """Detailed Leica/Fuji-style mirrorless camera with pentaprism viewfinder hump, knurled dials & multi-ring zoom lens!"""
    m_bd = mat_fabric("camera_leatherette", "#1a1d22", rough=0.58)
    m_mt = mat_metal("camera_aluminum", "#bfc7d0", rough=0.20)
    m_blk_m = mat_metal("camera_anodized_blk", "#23272e", rough=0.26)
    m_red = mat_ceramic("camera_shutter_red", "#cc2424", rough=0.20, coat=0.75)
    m_gl = mat_glass("camera_lens_glass", "#5ca8d6", rough=0.02, trans=0.88)

    # Leatherette chassis + sculpted ergonomic right handgrip
    _link(_rounded_box("cam_chassis", (0.048, 0.028, 0.020), (0, 0.002, 0.010), 0.003), parent, m_bd)
    _link(_rounded_box("cam_grip", (0.012, 0.032, 0.020), (-0.019, -0.001, 0.010), 0.004), parent, m_bd)
    # Brushed aluminum top plate + pentaprism EVF viewfinder hump
    _link(_rounded_box("cam_topplate", (0.048, 0.028, 0.0045), (0, 0.002, 0.0218), 0.0018), parent, m_mt)
    _link(_rounded_box("cam_evf_hump", (0.017, 0.022, 0.0075), (0.002, 0.003, 0.0265), 0.002), parent, m_mt)
    _link(_rounded_box("cam_hotshoe", (0.011, 0.011, 0.0016), (0.002, 0.003, 0.0308), 0.0004), parent, m_blk_m)
    # Knurled shutter-speed dial + red shutter button
    _link(_cyl("cam_dial_1", 0.0052, 0.0035, (-0.013, 0.002, 0.0252), segs=20), parent, m_mt)
    _link(_cyl("cam_dial_2", 0.0042, 0.0030, (0.016, 0.002, 0.0250), segs=20), parent, m_mt)
    _link(_cyl("cam_shutter_btn", 0.0026, 0.0022, (-0.018, -0.005, 0.0248), segs=16), parent, m_red)
    # Multi-ring anodized zoom lens barrel + silver aperture ring + coated front glass element
    _link(_cyl("cam_lens_mount", 0.0145, 0.004, (0.002, -0.013, 0.0115), (math.pi / 2, 0, 0), segs=32), parent, m_mt)
    _link(_cyl("cam_lens_barrel", 0.0132, 0.017, (0.002, -0.021, 0.0115), (math.pi / 2, 0, 0), segs=32), parent, m_blk_m)
    _link(_cyl("cam_aperture_ring", 0.0138, 0.0035, (0.002, -0.019, 0.0115), (math.pi / 2, 0, 0), segs=32), parent, m_mt)
    _link(_cyl("cam_lens_glass", 0.0102, 0.0025, (0.002, -0.0295, 0.0115), (math.pi / 2, 0, 0), segs=28), parent, m_gl)


# --- Flagship Authentic Chemex Pour-Over Coffee Bar Assets ---


def build_work_laptop(parent: bpy.types.Object) -> None:
    """Sleek brushed Space-Gray aluminum MacBook Pro with chiclet keyboard, trackpad & soft illuminated screen!"""
    m_alu = mat_metal("macbook_spacegray", "#8c939e", rough=0.22)
    m_key = mat_ceramic("macbook_keys", "#181a1f", rough=0.45, coat=0.10)
    m_bz = mat_ceramic("macbook_bezel", "#111317", rough=0.12, coat=0.80)
    m_scr = mat_emissive("macbook_display", "#294666", strength=0.85)
    m_code = mat_emissive("macbook_code_lines", "#a6d4ff", strength=1.4)

    # Unibody base + trackpad recess
    _link(_rounded_box("mb_base", (0.214, 0.148, 0.009), (0, 0, 0.0045), 0.0025), parent, m_alu)
    _link(_rounded_box("mb_kb_well", (0.172, 0.068, 0.0014), (0, -0.014, 0.0092), 0.0008), parent, m_key)
    # Crisp rows of tactile chiclet keycaps
    for r in range(4):
        ky = -0.036 + r * 0.0145
        for c in range(10):
            kx = -0.074 + c * 0.0164
            _link(_rounded_box(f"mb_k_{r}_{c}", (0.013, 0.011, 0.0018), (kx, ky, 0.0102), 0.0005), parent, m_key)
    _link(_rounded_box("mb_trackpad", (0.072, 0.044, 0.0010), (0, 0.044, 0.0091), 0.001), parent, mat_metal("mb_tp", "#7d848f", rough=0.18))
    _link(_rounded_box("mb_hinge", (0.155, 0.009, 0.007), (0, -0.072, 0.009), 0.002), parent, m_key)

    # Tilted ultrathin aluminum display lid + black glass bezel + soft lit editor screen
    lid = _rounded_box("mb_lid", (0.214, 0.0055, 0.132), (0, -0.074, 0.068), 0.002)
    lid.rotation_euler = Euler((0.28, 0, 0))
    _link(lid, parent, m_alu)
    bz = _rounded_box("mb_bezel", (0.208, 0.002, 0.126), (0, -0.0715, 0.068), 0.001)
    bz.rotation_euler = Euler((0.28, 0, 0))
    _link(bz, parent, m_bz)
    sc = _rounded_box("mb_screen", (0.194, 0.0015, 0.112), (0, -0.0702, 0.069), 0.0004)
    sc.rotation_euler = Euler((0.28, 0, 0))
    _link(sc, parent, m_scr)
    # Subtle glowing horizontal lines of code/document on display
    for il, (lx, lz, lw) in enumerate(((-0.045, 0.098, 0.075), (-0.032, 0.086, 0.098), (-0.052, 0.074, 0.062), (-0.025, 0.062, 0.105))):
        ln = _rounded_box(f"mb_line_{il}", (lw, 0.0012, 0.0038), (lx, -0.069 + (lz - 0.068) * 0.28, lz), 0.0002)
        ln.rotation_euler = Euler((0.28, 0, 0))
        _link(ln, parent, m_code)


def build_brew_scale(parent: bpy.types.Object) -> None:
    """Minimalist Acaia Pearl-style matte-black digital coffee brew scale with glowing white LED readout!"""
    m_blk = mat_ceramic("scale_matte_black", "#181b20", rough=0.35, coat=0.22)
    m_pad = mat_fabric("scale_silicone_pad", "#242830", rough=0.72)
    m_led = mat_emissive("scale_white_led", "#f2f7ff", strength=3.2)
    _link(_rounded_box("scale_body", (0.106, 0.106, 0.007), (0, 0, 0.0035), 0.0025), parent, m_blk)
    _link(_rounded_box("scale_pad", (0.094, 0.088, 0.0015), (0, 0.004, 0.0072), 0.002), parent, m_pad)
    # Crisp white digital timer & weight LED bars along front bezel
    _link(_rounded_box("scale_led_time", (0.020, 0.0035, 0.0008), (-0.024, -0.045, 0.0073), 0.0002), parent, m_led)
    _link(_rounded_box("scale_led_grams", (0.026, 0.0035, 0.0008), (0.022, -0.045, 0.0073), 0.0002), parent, m_led)


def build_chemex_carafe(parent: bpy.types.Object) -> None:
    """Iconic Hourglass Borosilicate Glass Chemex Carafe with Split Walnut Wood Collar, Rawhide Tie & Brewed Coffee!"""
    m_gl = mat_glass("chemex_borosilicate", "#f2f9fc", rough=0.025, trans=0.94)
    m_wal = mat_wood("chemex_walnut_collar", "#7d4c24", "#4d2b12", scale=14.0, rough=0.30, bump=0.08)
    m_cord = mat_fabric("chemex_rawhide_tie", "#3d2210", rough=0.72)
    m_cof = mat_liquid("chemex_brewed_coffee", "#261006", trans=0.14, rough=0.04)

    # True hourglass lathed double-walled glass profile (wide bottom -> pinched waist -> flared conical funnel!)
    prof = [
        (0.000, 0.002), (0.036, 0.002), (0.041, 0.012), (0.039, 0.025),
        (0.024, 0.044), (0.033, 0.062), (0.043, 0.083), (0.044, 0.085),
        (0.041, 0.085), (0.030, 0.062), (0.021, 0.044), (0.036, 0.025),
        (0.038, 0.012), (0.033, 0.005), (0.000, 0.005),
    ]
    _link(_lathe_mesh("chemex_glass_hourglass", prof, segs=48), parent, m_gl)

    # Rich amber-black brewed coffee resting in the lower glass belly
    liq_prof = [(0.000, 0.0055), (0.034, 0.0055), (0.037, 0.013), (0.035, 0.022), (0.000, 0.022)]
    _link(_lathe_mesh("chemex_coffee_pool", liq_prof, segs=36), parent, m_cof)

    # Iconic split polished walnut wood collar hugging the pinched waist (z = 32..56 mm)
    col_prof = [
        (0.033, 0.031), (0.036, 0.032), (0.0285, 0.044), (0.034, 0.056),
        (0.031, 0.057), (0.0255, 0.044), (0.032, 0.032),
    ]
    _link(_lathe_mesh("chemex_wood_collar", col_prof, segs=40), parent, m_wal)

    # Double-wrapped rawhide leather cord around the collar waist + iconic front wooden bead!
    for cz in (0.0422, 0.0458):
        bpy.ops.mesh.primitive_torus_add(major_radius=0.0292, minor_radius=0.0017, major_segments=36, minor_segments=10, location=(0, 0, cz))
        _link(bpy.context.object, parent, m_cord)
    _link(_ellipsoid("chemex_tie_bead", (0.0048, 0.0048, 0.0048), (0.0, -0.0315, 0.044), segs=16), parent, m_wal)


def build_paper_filter(parent: bpy.types.Object) -> None:
    """Authentic 44 mm tall folded conical unbleached Chemex bonded paper filter (rim rises above Chemex lip!)."""
    m_pap = mat_fabric("chemex_unbleached_paper", "#f0e5ce", rough=0.86)
    m_fold = mat_fabric("chemex_paper_fold", "#e3d5b8", rough=0.88)
    prof = [
        (0.000, 0.001), (0.006, 0.002), (0.017, 0.018), (0.024, 0.043),
        (0.0225, 0.043), (0.0155, 0.018), (0.005, 0.003), (0.000, 0.003),
    ]
    _link(_lathe_mesh("chemex_filter_cone", prof, segs=36), parent, m_pap)
    tab = _rounded_box("filter_fold_ridge", (0.0022, 0.022, 0.030), (0.014, 0.0, 0.028), 0.0006)
    tab.rotation_euler = Euler((0, 0.36, 0))
    _link(tab, parent, m_fold)


def build_coffee_trash_bin(parent: bpy.types.Object) -> None:
    """Minimalist matte-black countertop espresso/filter compost bin with brushed steel rim."""
    m_blk = mat_ceramic("trash_matte_blk", "#1e2127", rough=0.38, coat=0.20)
    m_st = mat_metal("trash_steel_rim", "#c8d0d8", rough=0.18)
    wt = 0.0045
    _link(_rounded_box("tbin_fl", (0.088, 0.088, 0.005), (0, 0, 0.0025), 0.001), parent, m_blk)
    for tag, dims, pos in (
        ("n", (0.094, wt, 0.054), (0, 0.0448, 0.027)),
        ("s", (0.094, wt, 0.054), (0, -0.0448, 0.027)),
        ("e", (wt, 0.085, 0.054), (0.0448, 0, 0.027)),
        ("w", (wt, 0.085, 0.054), (-0.0448, 0, 0.027)),
    ):
        _link(_rounded_box(f"tbin_{tag}", dims, pos, 0.0014), parent, m_blk)
    for tag, dims, pos in (
        ("rn", (0.095, 0.0052, 0.003), (0, 0.0448, 0.0545)),
        ("rs", (0.095, 0.0052, 0.003), (0, -0.0448, 0.0545)),
        ("re", (0.0052, 0.085, 0.003), (0.0448, 0, 0.0545)),
        ("rw", (0.0052, 0.085, 0.003), (-0.0448, 0, 0.0545)),
    ):
        _link(_rounded_box(f"tbin_{tag}", dims, pos, 0.0008), parent, m_st)


def build_coffee_grinder(parent: bpy.types.Object) -> None:
    """Matte-black electric burr coffee grinder (Fellow Ode / Baratza style) with smoked bean hopper filled with roasted beans!"""
    m_blk = mat_ceramic("grinder_matte_blk", "#1c1f24", rough=0.34, coat=0.25)
    m_alu = mat_metal("grinder_steel", "#c4ccd4", rough=0.18)
    m_hop = mat_glass("grinder_hopper_smoke", "#9aa3ad", rough=0.05, trans=0.78)
    m_bean = mat_ceramic("roasted_coffee_bean", "#2b160a", rough=0.28, coat=0.45)

    # Main burr chassis & base plinth
    _link(_rounded_box("grinder_base", (0.064, 0.068, 0.012), (0, 0, 0.006), 0.0025), parent, m_blk)
    _link(_rounded_box("grinder_body", (0.056, 0.058, 0.080), (0, 0.002, 0.050), 0.004), parent, m_blk)
    # Brushed aluminum grind-setting dial on front & stainless exit chute on +x side toward catch cup
    _link(_cyl("grinder_dial", 0.014, 0.007, (0, -0.029, 0.066), (math.pi / 2, 0, 0), segs=28), parent, m_alu)
    _link(_cyl("grinder_dial_cap", 0.011, 0.008, (0, -0.030, 0.066), (math.pi / 2, 0, 0), segs=28), parent, m_blk)
    chute = _rounded_box("grinder_chute", (0.024, 0.016, 0.014), (0.033, -0.006, 0.058), 0.002)
    chute.rotation_euler = Euler((0, 0.42, 0))
    _link(chute, parent, m_alu)
    # Smoked-glass conical bean hopper on top + dark lid
    hop_prof = [(0.016, 0.090), (0.028, 0.122), (0.025, 0.122), (0.014, 0.090)]
    _link(_lathe_mesh("grinder_hopper", hop_prof, segs=32), parent, m_hop)
    _link(_cyl("grinder_hopper_lid", 0.029, 0.005, (0, 0.002, 0.124), segs=32), parent, m_blk)
    # 18 glossy dark-roasted whole coffee beans visibly nestled inside the hopper!
    for i in range(18):
        ang = i * 2.39996
        rad = 0.016 * math.sqrt((i + 0.5) / 18.0)
        bz = 0.098 + (i % 3) * 0.0055
        _link(_ellipsoid(f"coffee_bean_{i}", (0.0045, 0.0030, 0.0026), (rad * math.cos(ang), 0.002 + rad * math.sin(ang), bz), (0.3, 0.4, ang), segs=10), parent, m_bean)


def build_grinder_catch_cup(parent: bpy.types.Object) -> None:
    """Matte-charcoal & brushed-steel grinder dosing cup mounded with freshly ground dark coffee!"""
    m_cup = mat_metal("catch_cup_anodized", "#2a2e36", rough=0.28)
    m_rim = mat_metal("catch_cup_rim", "#c8d0d8", rough=0.16)
    m_grd = mat_wood("fresh_coffee_grounds", "#2e170a", "#170a04", scale=140.0, rough=0.95, bump=0.55)
    prof = [
        (0.000, 0.000), (0.018, 0.000), (0.0205, 0.044), (0.022, 0.048),
        (0.0195, 0.048), (0.0175, 0.005), (0.000, 0.005),
    ]
    _link(_lathe_mesh("dosing_catch_cup", prof, segs=36), parent, m_cup)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.0208, minor_radius=0.0015, major_segments=36, minor_segments=10, location=(0, 0, 0.0475))
    _link(bpy.context.object, parent, m_rim)
    # Mounded dome of fresh medium-coarse dark espresso grounds clearly visible inside cup
    _link(_ellipsoid("grounds_mound", (0.0185, 0.0185, 0.009), (0, 0, 0.041), segs=24), parent, m_grd)


def build_gooseneck_kettle(parent: bpy.types.Object) -> None:
    """Iconic Matte-Black Fellow Stagg EKG Gooseneck Pour-Over Kettle with true S-curved spout (+x) & walnut knob!"""
    m_blk = mat_ceramic("kettle_matte_black", "#181b20", rough=0.30, coat=0.22)
    m_wal = mat_wood("kettle_walnut_knob", "#6e4220", "#452710", scale=18.0, rough=0.28, bump=0.06)
    m_st = mat_metal("kettle_steel_accent", "#cfd6de", rough=0.16)

    # Tapered minimalist cylindrical kettle body
    prof = [
        (0.000, 0.000), (0.0245, 0.000), (0.0255, 0.006), (0.0235, 0.056),
        (0.0220, 0.060), (0.0200, 0.060), (0.0200, 0.056), (0.000, 0.056),
    ]
    _link(_lathe_mesh("stagg_kettle_body", prof, segs=40), parent, m_blk)
    # Fitted recessed lid + brushed steel ring + walnut finial knob
    _link(_cyl("kettle_lid", 0.0202, 0.0035, (0, 0, 0.0605), segs=36), parent, m_blk)
    _link(_cyl("kettle_lid_ring", 0.0065, 0.002, (0, 0, 0.063), segs=24), parent, m_st)
    _link(_cyl("kettle_walnut_knob", 0.0075, 0.0075, (0, 0, 0.0665), segs=24), parent, m_wal)

    # True precision S-curved gooseneck spout along +x (aimed directly over Chemex during roll=+48 deg pour!)
    curve_data = bpy.data.curves.new("gooseneck_spout_curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.bevel_depth = 0.0034
    curve_data.bevel_resolution = 6
    curve_data.use_fill_caps = True
    spline = curve_data.splines.new("POLY")
    pts = [
        (0.021, 0.0, 0.011, 1.0),
        (0.032, 0.0, 0.014, 1.0),
        (0.037, 0.0, 0.028, 1.0),
        (0.039, 0.0, 0.045, 1.0),
        (0.044, 0.0, 0.057, 1.0),
        (0.051, 0.0, 0.061, 1.0),
    ]
    spline.points.add(len(pts) - 1)
    for idx, pt in enumerate(pts):
        spline.points[idx].co = pt
    spout_obj = bpy.data.objects.new("gooseneck_spout", curve_data)
    _link(spout_obj, parent, m_blk, smooth=True)

    # Counterbalanced ergonomic Stagg handle along -x
    _link(_rounded_box("kettle_handle_top", (0.018, 0.0065, 0.006), (-0.031, 0.0, 0.050), 0.002), parent, m_blk)
    _link(_rounded_box("kettle_handle_bar", (0.0085, 0.0075, 0.040), (-0.039, 0.0, 0.031), 0.003), parent, m_blk)


# --- Flagship Legitimate Dinner-Clear Architectural/Watercolor WIP Assets ---


def build_open_sketchbook(parent: bpy.types.Object) -> None:
    """Open hardcover architectural/watercolor sketchbook with fanned ivory pages, drafted floor-plan & crimson bookmark!"""
    m_cov = mat_fabric("sketchbook_navy_linen", "#1f324a", rough=0.82)
    m_pg = mat_ceramic("sketchbook_ivory_paper", "#faf5e8", rough=0.62, coat=0.05)
    m_ink = mat_ceramic("drafted_blueprint_ink", "#263b52", rough=0.55, coat=0.0)
    m_rib = mat_fabric("bookmark_crimson_ribbon", "#b81f28", silk=True)

    # Hardcover navy linen boards lying open flat
    _link(_rounded_box("sb_cover", (0.062, 0.048, 0.0032), (0, 0, 0.0016), 0.001), parent, m_cov)
    # Left & right thick curved page blocks arching away from center spine crease
    p_left = _rounded_box("sb_pages_left", (0.0285, 0.044, 0.010), (-0.0148, 0, 0.0078), 0.0025, segs=3)
    p_left.rotation_euler = Euler((0, 0.06, 0))
    _link(p_left, parent, m_pg)
    p_right = _rounded_box("sb_pages_right", (0.0285, 0.044, 0.010), (0.0148, 0, 0.0078), 0.0025, segs=3)
    p_right.rotation_euler = Euler((0, -0.06, 0))
    _link(p_right, parent, m_pg)
    # Drafted architectural floor-plan lines on left page + perspective elevation lines on right page!
    for idx, (lx, ly, lw, lh) in enumerate((
        (-0.015, 0.011, 0.019, 0.0014), (-0.015, -0.009, 0.019, 0.0014),
        (-0.024, 0.001, 0.0014, 0.021), (-0.006, 0.001, 0.0014, 0.021),
        (-0.015, 0.001, 0.018, 0.0012), (-0.015, -0.015, 0.014, 0.0010),
        (0.014, 0.009, 0.018, 0.0012), (0.014, 0.002, 0.014, 0.0012), (0.014, -0.006, 0.019, 0.0012),
    )):
        _link(_rounded_box(f"sb_line_{idx}", (lw, lh, 0.0006), (lx, ly, 0.0132), 0.0001), parent, m_ink)
    # Crimson satin ribbon bookmark draping neatly down right page
    bm = _rounded_box("sb_bookmark", (0.0032, 0.052, 0.0008), (0.004, -0.005, 0.0134), 0.0002)
    bm.rotation_euler = Euler((0, 0, -0.18))
    _link(bm, parent, m_rib)


def build_drafting_compass_and_pencil(parent: bpy.types.Object) -> None:
    """Hinged satin-brass architectural drafting compass paired alongside a sharpened hexagonal cedar wood pencil!"""
    m_br = mat_metal("drafting_brass", "#d4a53d", rough=0.18)
    m_st = mat_metal("compass_needle_steel", "#d0d7de", rough=0.14)
    m_ylw = mat_ceramic("pencil_cedar_yellow", "#e3a624", rough=0.35, coat=0.35)
    m_wd = mat_wood("pencil_sharpened_wood", "#dfb888", "#c49a68", rough=0.65)
    m_grp = mat_ceramic("pencil_graphite", "#24272c", rough=0.30, coat=0.20)
    m_ers = mat_silicone("pencil_pink_eraser", "#e0848a")

    # Classic hinged V-shaped brass drafting compass
    _link(_cyl("comp_handle_pin", 0.0022, 0.012, (-0.004, 0.028, 0.006), (math.pi / 2, 0, 0), segs=14), parent, m_br)
    _link(_cyl("comp_hinge", 0.0052, 0.0045, (-0.004, 0.020, 0.006), segs=20), parent, m_br)
    leg1 = _rounded_box("comp_leg_l", (0.0032, 0.048, 0.0032), (-0.011, -0.003, 0.0055), 0.0008)
    leg1.rotation_euler = Euler((0, 0, -0.15))
    _link(leg1, parent, m_br)
    leg2 = _rounded_box("comp_leg_r", (0.0032, 0.048, 0.0032), (0.003, -0.003, 0.0055), 0.0008)
    leg2.rotation_euler = Euler((0, 0, 0.15))
    _link(leg2, parent, m_br)
    _link(_cyl("comp_tip_l", 0.0010, 0.009, (-0.015, -0.029, 0.0055), (math.pi / 2, 0, -0.15), segs=10), parent, m_st)
    _link(_cyl("comp_tip_r", 0.0012, 0.009, (0.007, -0.029, 0.0055), (math.pi / 2, 0, 0.15), segs=10), parent, m_grp)

    # Hexagonal yellow drafting pencil resting neatly right beside the compass
    _link(_cyl("pencil_shaft", 0.0034, 0.054, (0.011, 0.002, 0.0042), (math.pi / 2, 0, 0), segs=6), parent, m_ylw)
    _link(_cyl("pencil_ferrule", 0.0035, 0.007, (0.011, 0.031, 0.0042), (math.pi / 2, 0, 0), segs=16), parent, m_br)
    _link(_cyl("pencil_eraser", 0.0033, 0.006, (0.011, 0.037, 0.0042), (math.pi / 2, 0, 0), segs=16), parent, m_ers)
    # Tapered wood cone + dark graphite point
    bpy.ops.mesh.primitive_cone_add(vertices=16, radius1=0.0034, radius2=0.0010, depth=0.011, location=(0.011, -0.030, 0.0042), rotation=(math.pi / 2, 0, 0))
    _link(bpy.context.object, parent, m_wd)
    bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=0.0010, radius2=0.0001, depth=0.0035, location=(0.011, -0.037, 0.0042), rotation=(math.pi / 2, 0, 0))
    _link(bpy.context.object, parent, m_grp)


def build_watercolor_tin(parent: bpy.types.Object) -> None:
    """Open matte-black enameled artist watercolor tin palette revealing 6 vivid recessed pigment pans!"""
    m_tin = mat_ceramic("watercolor_tin_blk", "#1c2026", rough=0.22, coat=0.72)
    m_wht = mat_ceramic("watercolor_enamel_wht", "#f4f2ec", rough=0.14, coat=0.88)
    _link(_rounded_box("wc_tin_outer", (0.050, 0.044, 0.014), (0, 0, 0.007), 0.0025), parent, m_tin)
    _link(_rounded_box("wc_enamel_tray", (0.045, 0.039, 0.004), (0, 0, 0.0135), 0.0012), parent, m_wht)
    # 6 vivid watercolor pigment pans arranged cleanly in 2 rows x 3 cols!
    pigments = [
        (-0.014, 0.009, "#1c4ea8", "ultramarine"),
        (0.000, 0.009, "#d9981e", "ochre"),
        (0.014, 0.009, "#c72c22", "vermilion"),
        (-0.014, -0.009, "#227848", "viridian"),
        (0.000, -0.009, "#96441f", "sienna"),
        (0.014, -0.009, "#364559", "paynes_gray"),
    ]
    for px, py, hx, nm in pigments:
        _link(_rounded_box(f"wc_pan_{nm}", (0.011, 0.013, 0.0035), (px, py, 0.0160), 0.0012), parent, mat_ceramic(f"wc_col_{nm}", hx, rough=0.38, coat=0.28))


def build_keepsake_pocket_compass(parent: bpy.types.Object) -> None:
    """Antique open-face satin-brass maritime pocket compass with suspension bow ring, ivory rose dial & red needle!"""
    m_br = mat_metal("antique_brass", "#cfa036", rough=0.20)
    m_dial = mat_ceramic("compass_ivory", "#f7f1de", rough=0.18, coat=0.75)
    m_red = mat_ceramic("compass_needle_red", "#c4211d", rough=0.22, coat=0.65)
    m_blk = mat_metal("compass_needle_blk", "#1f2329", rough=0.22)
    m_gl = mat_glass("compass_crystal", "#f2faff", rough=0.02, trans=0.92)

    prof = [(0, 0), (0.022, 0), (0.0245, 0.006), (0.0245, 0.018), (0.022, 0.021), (0.0195, 0.021), (0.0195, 0.014), (0, 0.014)]
    _link(_lathe_mesh("pocket_compass_case", prof, segs=40), parent, m_br)
    _link(_cyl("compass_dial", 0.0192, 0.0015, (0, 0, 0.0152), segs=36), parent, m_dial)
    # Cardinal markings + classic red/black compass needle + brass center pivot
    n_red = _rounded_box("compass_n_red", (0.0024, 0.012, 0.0012), (0.0025, 0.0045, 0.0168), 0.0004)
    n_red.rotation_euler = Euler((0, 0, -0.45))
    _link(n_red, parent, m_red)
    n_blk = _rounded_box("compass_n_blk", (0.0024, 0.012, 0.0012), (-0.0025, -0.0045, 0.0168), 0.0004)
    n_blk.rotation_euler = Euler((0, 0, -0.45))
    _link(n_blk, parent, m_blk)
    _link(_cyl("compass_pivot", 0.0022, 0.0025, (0, 0, 0.0172), segs=16), parent, m_br)
    _link(_cyl("compass_glass", 0.0195, 0.0014, (0, 0, 0.0196), segs=36), parent, m_gl)
    # Top knurled crown & brass suspension bow ring
    _link(_cyl("compass_crown", 0.0042, 0.006, (0, 0.026, 0.011), (math.pi / 2, 0, 0), segs=16), parent, m_br)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.0075, minor_radius=0.0015, location=(0, 0.031, 0.011))
    _link(bpy.context.object, parent, m_br)


def build_woven_organizer_basket(parent: bpy.types.Object, size: tuple[float, float, float], name: str, hex_col: str) -> None:
    """Seamless woven felt/linen desk organizer basket with stitched saddle-leather front label tab!"""
    sx, sy, sz = size
    m_fab = mat_fabric(f"basket_{name}", hex_col, rough=0.86)
    m_tab = mat_fabric("basket_leather_tab", "#945a2d", rough=0.48)
    m_riv = mat_metal("basket_brass_rivet", "#d4a644", rough=0.20)
    _link(_rounded_box(f"{name}_fl", (sx - 0.004, sy - 0.004, 0.006), (0, 0, 0.003), 0.0015), parent, m_fab)
    for tag, dims, pos in (
        ("n", (sx, 0.0065, sz), (0, sy / 2 - 0.0032, sz / 2)),
        ("s", (sx, 0.0065, sz), (0, -sy / 2 + 0.0032, sz / 2)),
        ("e", (0.0065, sy - 0.004, sz), (sx / 2 - 0.0032, 0, sz / 2)),
        ("w", (0.0065, sy - 0.004, sz), (-sx / 2 + 0.0032, 0, sz / 2)),
    ):
        _link(_rounded_box(f"{name}_{tag}", dims, pos, 0.0022), parent, m_fab)
    # Saddle-leather front label tab + twin brass rivets
    _link(_rounded_box(f"{name}_tab", (0.034, 0.0025, 0.012), (0, -sy / 2 - 0.0005, sz * 0.58), 0.0008), parent, m_tab)
    for rx in (-0.012, 0.012):
        _link(_cyl(f"{name}_riv_{rx:.2f}", 0.0014, 0.003, (rx, -sy / 2 - 0.001, sz * 0.58), (math.pi / 2, 0, 0), segs=12), parent, m_riv)


def build_artist_caddy_tray(parent: bpy.types.Object) -> None:
    """Walnut wooden artist carrying tray with brass side loop handles."""
    build_wooden_tray(parent, (0.145, 0.135, 0.018), "project_caddy", "#8a5a32", "#5c391c")
    m_br = mat_metal("caddy_brass_handle", "#d4a644", rough=0.18)
    for sx in (-0.075, 0.075):
        bpy.ops.mesh.primitive_torus_add(major_radius=0.014, minor_radius=0.0024, location=(sx, 0, 0.014), rotation=(0, math.pi / 2, 0))
        _link(bpy.context.object, parent, m_br)


# --- Bonus Prop Polish for Plant Care, Laundry, and Host Prep ---


def build_garden_trowel(parent: bpy.types.Object) -> None:
    """Authentic copper/stainless garden potting soil scoop with angled turned ash-wood handle & brass ferrule!"""
    m_wd = mat_wood("trowel_ash_wood", "#d4ad7a", "#ab7f4b", scale=4.0, rough=0.32, bump=0.06)
    m_st = mat_metal("trowel_stainless", "#c4ccd4", rough=0.22)
    m_br = mat_metal("trowel_brass_ferrule", "#d4a644", rough=0.18)
    m_sl = mat_wood("trowel_soil", "#3b2412", "#1f1107", scale=75.0, rough=0.95, bump=0.50)

    # Curved open-top potting soil scoop cup resting solidly on the table
    prof = [(0, 0), (0.018, 0), (0.0215, 0.014), (0.0225, 0.028), (0.020, 0.028), (0.018, 0.004), (0, 0.004)]
    _link(_lathe_mesh("trowel_scoop_cup", prof, segs=36), parent, m_st)
    _link(_ellipsoid("trowel_soil_mound", (0.0185, 0.0185, 0.0085), (0, 0, 0.022), segs=22), parent, m_sl)
    # Ergonomic angled ash-wood handle extending gracefully off the -x side at 48 degrees (NOT a vertical doorknob!)
    _link(_cyl("trowel_ferrule", 0.0052, 0.008, (-0.022, 0, 0.026), (0, -0.82, 0), segs=18), parent, m_br)
    _link(_cyl("trowel_handle", 0.0068, 0.036, (-0.036, 0, 0.038), (0, -0.82, 0), segs=22), parent, m_wd)
    _link(_ellipsoid("trowel_pommel", (0.0072, 0.0072, 0.0072), (-0.049, 0, 0.049), segs=16), parent, m_wd)


def build_drop_cloth_mat(parent: bpy.types.Object) -> None:
    """Natural woven oatmeal canvas gardener's repotting mat with stitched border & 4 antique-brass corner snaps!"""
    m_can = mat_fabric("canvas_potting_mat", "#e8dec8", rough=0.88)
    m_hem = mat_fabric("canvas_stitched_hem", "#d6c8ad", rough=0.90)
    m_br = mat_metal("mat_brass_snap", "#c99b3a", rough=0.24)
    _link(_rounded_box("pmat_base", (0.064, 0.064, 0.005), (0, 0, 0.0025), 0.002), parent, m_can)
    _link(_rounded_box("pmat_hem", (0.056, 0.056, 0.0056), (0, 0, 0.0028), 0.0015), parent, m_hem)
    for sx in (-0.025, 0.025):
        for sy in (-0.025, 0.025):
            _link(_cyl(f"pmat_snap_{sx:.2f}_{sy:.2f}", 0.0026, 0.0014, (sx, sy, 0.0058), segs=14), parent, m_br)


def build_sink_tray(parent: bpy.types.Object) -> None:
    """Sleek brushed stainless-steel kitchen prep/cleanup bin with zero corner gaps."""
    m_st = mat_metal("sink_caddy_steel", "#b8c0c8", rough=0.22)
    sx, sy, sz, wt = 0.155, 0.095, 0.036, 0.0055
    _link(_rounded_box("sink_fl", (sx - 2 * wt, sy - 2 * wt, 0.005), (0, 0, 0.0025), 0.001), parent, m_st)
    for tag, dims, pos in (
        ("n", (sx, wt, sz), (0, sy / 2 - wt / 2, sz / 2)),
        ("s", (sx, wt, sz), (0, -sy / 2 + wt / 2, sz / 2)),
        ("e", (wt, sy - 2 * wt, sz), (sx / 2 - wt / 2, 0, sz / 2)),
        ("w", (wt, sy - 2 * wt, sz), (-sx / 2 + wt / 2, 0, sz / 2)),
    ):
        _link(_rounded_box(f"sink_{tag}", dims, pos, 0.0015), parent, m_st)


def build_striped_crew_sock(parent: bpy.types.Object) -> None:
    """Unmistakable sculpted L-shaped knitted red-and-cream striped crew sock!"""
    m_red = mat_fabric("sock_knit_red", "#c73c3c", rough=0.88)
    m_crm = mat_fabric("sock_knit_cream", "#f2eadb", rough=0.88)
    # Ankle leg tube + ribbed cream athletic stripes + curved heel + plump foot & toe box
    _link(_rounded_box("sock_leg", (0.022, 0.032, 0.011), (-0.008, 0.012, 0.006), 0.0045, segs=4), parent, m_red)
    for iy, sy in enumerate((0.022, 0.015)):
        _link(_rounded_box(f"sock_stripe_{iy}", (0.0226, 0.0032, 0.0114), (-0.008, sy, 0.006), 0.0012), parent, m_crm)
    _link(_ellipsoid("sock_heel", (0.012, 0.011, 0.0065), (-0.009, -0.007, 0.0062), segs=18), parent, m_crm)
    foot = _rounded_box("sock_foot", (0.032, 0.019, 0.0105), (0.006, -0.011, 0.0058), 0.0045, segs=4)
    foot.rotation_euler = Euler((0, 0, -0.18))
    _link(foot, parent, m_red)
    _link(_ellipsoid("sock_toe", (0.009, 0.0095, 0.0055), (0.021, -0.014, 0.0058), segs=16), parent, m_crm)


def build_tape_dispenser(parent: bpy.types.Object) -> None:
    """Curved weighted desktop tape dispenser with translucent amber tape roll & serrated stainless cutter!"""
    m_bd = mat_ceramic("tape_disp_charcoal", "#282c34", rough=0.30, coat=0.35)
    m_tp = mat_glass("cellophane_tape_roll", "#f5e3b0", rough=0.14, trans=0.68)
    m_st = mat_metal("tape_cutter_steel", "#cfd6de", rough=0.18)
    _link(_rounded_box("td_base", (0.048, 0.022, 0.008), (0, 0, 0.004), 0.0025), parent, m_bd)
    _link(_rounded_box("td_rear_arch", (0.026, 0.020, 0.018), (-0.009, 0, 0.013), 0.005), parent, m_bd)
    _link(_rounded_box("td_nose", (0.016, 0.018, 0.011), (0.016, 0, 0.009), 0.0025), parent, m_bd)
    _link(_cyl("td_tape_roll", 0.0115, 0.013, (-0.007, 0, 0.015), (math.pi / 2, 0, 0), segs=28), parent, m_tp)
    _link(_cyl("td_core", 0.0055, 0.014, (-0.007, 0, 0.015), (math.pi / 2, 0, 0), segs=20), parent, m_bd)
    _link(_rounded_box("td_cutter", (0.003, 0.015, 0.004), (0.0235, 0, 0.014), 0.0005), parent, m_st)


def build_paper_scraps(parent: bpy.types.Object) -> None:
    """Curled overlapping kraft wrapping-paper offcuts."""
    m_kr = mat_fabric("kraft_paper_scrap", "#d4b483", rough=0.82)
    m_st = mat_fabric("cream_paper_scrap", "#efe5d2", rough=0.82)
    for i, (ox, oy, oz, rot, mat) in enumerate((
        (-0.008, -0.004, 0.003, (0.12, -0.18, 0.35), m_kr),
        (0.007, 0.004, 0.005, (-0.15, 0.22, -0.55), m_st),
        (0.000, -0.006, 0.007, (0.20, 0.10, 1.05), m_kr),
    )):
        sc = _rounded_box(f"scrap_{i}", (0.026, 0.016, 0.0014), (ox, oy, oz), 0.0004)
        sc.rotation_euler = Euler(rot)
        _link(sc, parent, mat)


def build_candlestick(parent: bpy.types.Object) -> None:
    """Turned brass heirloom candlestick with cream taper candle."""
    m_br = mat_metal("heirloom_brass", "#cfa038", rough=0.20)
    prof = [(0, 0), (0.022, 0), (0.020, 0.005), (0.008, 0.012), (0.006, 0.032), (0.014, 0.040), (0.014, 0.044), (0.009, 0.044), (0, 0.040)]
    _link(_lathe_mesh("brass_candlestick", prof, segs=36), parent, m_br)
    _link(_cyl("taper_candle", 0.008, 0.022, (0, 0, 0.052), segs=24), parent, mat_silicone("candle_wax", "#f5eedc"))


def build_crystal_bowl(parent: bpy.types.Object) -> None:
    prof = [(0, 0), (0.016, 0), (0.026, 0.016), (0.028, 0.034), (0.025, 0.034), (0.022, 0.016), (0.014, 0.005), (0, 0.005)]
    _link(_lathe_mesh("crystal_cut_bowl", prof, segs=36, ruffle_amp=0.001, ruffle_freq=16), parent, mat_glass("cut_crystal", "#eaf6fa", rough=0.03, trans=0.94))


def build_glass_carafe(parent: bpy.types.Object) -> None:
    prof = [(0, 0), (0.022, 0), (0.025, 0.022), (0.015, 0.046), (0.018, 0.062), (0.015, 0.062), (0.012, 0.044), (0.021, 0.020), (0.018, 0.004), (0, 0.004)]
    _link(_lathe_mesh("water_carafe", prof, segs=40), parent, mat_glass("carafe_glass", "#e4f4fa", rough=0.03, trans=0.92))
    liq_prof = [(0, 0.0045), (0.018, 0.0045), (0.0205, 0.020), (0.016, 0.030), (0, 0.030)]
    _link(_lathe_mesh("carafe_water", liq_prof, segs=32), parent, mat_liquid("carafe_clear_water", "#b8e4fa", trans=0.88, rough=0.02))


def build_dinner_plate(parent: bpy.types.Object) -> None:
    prof = [(0, 0), (0.024, 0), (0.036, 0.005), (0.039, 0.012), (0.037, 0.013), (0.024, 0.006), (0, 0.005)]
    _link(_lathe_mesh("ceramic_dinner_plate", prof, segs=48), parent, mat_ceramic("dinner_porcelain", "#f5f3ec", rough=0.10, coat=0.92))
    # Delicate brushed-gold rim accent ring
    bpy.ops.mesh.primitive_torus_add(major_radius=0.038, minor_radius=0.0009, major_segments=48, minor_segments=10, location=(0, 0, 0.0125))
    _link(bpy.context.object, parent, mat_metal("plate_gold_rim", "#e0b74c", rough=0.16))


def build_ribbon_bow(parent: bpy.types.Object) -> None:
    """Real draped satin champagne-gold gift-wrap bow with pinched knot, puffed loops & swallowtail trailing tails!"""
    m_rb = mat_fabric("satin_gold_ribbon", "#d9a429", silk=True)
    # Pinched satin center knot
    _link(_rounded_box("bow_knot", (0.007, 0.009, 0.0065), (0, 0, 0.0065), 0.0025), parent, m_rb)
    # Two puffed teardrop satin bow loops arching left and right
    for sgn in (-1.0, 1.0):
        lp = _ellipsoid(f"bow_loop_{sgn:.0f}", (0.013, 0.0075, 0.0055), (sgn * 0.012, 0.002, 0.0075), (0.25, -sgn * 0.25, sgn * 0.18), segs=20)
        _link(lp, parent, m_rb)
        # Trailing flat satin ribbon tails draping toward -y
        tl = _rounded_box(f"bow_tail_{sgn:.0f}", (0.0065, 0.019, 0.0012), (sgn * 0.0085, -0.011, 0.0025), 0.0004)
        tl.rotation_euler = Euler((0.12, 0, -sgn * 0.42))
        _link(tl, parent, m_rb)


def build_drink_glass(parent: bpy.types.Object, drink_hex: str = "#d97a26") -> None:
    prof = [(0, 0), (0.022, 0), (0.026, 0.072), (0.024, 0.072), (0.020, 0.006), (0, 0.006)]
    _link(_lathe_mesh("tumbler_glass", prof, segs=36), parent, mat_glass("tumbler_clear", "#eef7fa", rough=0.04, trans=0.92))
    _link(_cyl("tumbler_drink", 0.021, 0.048, (0, 0, 0.032), segs=32), parent, mat_liquid(f"drink_{drink_hex}", drink_hex, trans=0.45, rough=0.04))


def build_snack_bowl(parent: bpy.types.Object, radius: float, bowl_hex: str) -> None:
    prof = [(0, 0), (radius * 0.65, 0), (radius * 0.96, 0.018), (radius, 0.036), (radius * 0.90, 0.036), (radius * 0.84, 0.016), (radius * 0.58, 0.005), (0, 0.005)]
    _link(_lathe_mesh(f"snack_bowl_{bowl_hex}", prof, segs=36), parent, mat_ceramic(f"sbowl_{bowl_hex}", bowl_hex, rough=0.18, coat=0.85))
    # Fill with sculpted roasted almonds / trail mix nuts!
    m_nut = mat_croissant()
    n_nuts = 10 if radius > 0.034 else 6
    for i in range(n_nuts):
        ang = i * 2.39996
        rad = radius * 0.52 * math.sqrt((i + 0.5) / n_nuts)
        _link(_ellipsoid(f"nut_{i}", (0.0065, 0.0042, 0.0036), (rad * math.cos(ang), rad * math.sin(ang), 0.020 + (i % 2) * 0.003), (0.2, 0.3, ang), segs=12), parent, m_nut)


def build_chess_pieces(parent: bpy.types.Object, col_hex: str) -> None:
    """Cluster of 3 turned wooden chess pieces (king + 2 pawns) on a compact felt carrier!"""
    m_pc = mat_ceramic(f"chess_{col_hex}", col_hex, rough=0.22, coat=0.72)
    for idx, (ox, oy, h) in enumerate(((-0.011, 0, 0.034), (0.011, 0.008, 0.026), (0.010, -0.010, 0.026))):
        prof = [(0, 0), (0.008, 0), (0.006, 0.006), (0.004, h * 0.68), (0.007, h * 0.78), (0.005, h), (0, h)]
        p = _lathe_mesh(f"chess_piece_{idx}", prof, segs=24)
        p.location = (ox, oy, 0.001)
        _link(p, parent, m_pc)


# ---------------------------------------------------------------------------
# Master Prop Replacement Registry (Body Name -> Sculpted Photorealistic Builder)
# ---------------------------------------------------------------------------


def build_photoreal_prop(body_name: str, parent: bpy.types.Object) -> bool:
    """Attach sculpted Blender 4.3 PBR geometry for `body_name`. Returns True if replaced."""
    # Bento Lunch
    if body_name == "bento_tray_body":
        build_bento_tray(parent); return True
    if body_name == "silicone_cup":
        build_silicone_cup(parent); return True
    if body_name == "glazed_protein":
        build_glazed_protein(parent); return True
    if body_name == "rice_triangle":
        build_onigiri(parent); return True
    if body_name == "sliced_fruit":
        build_sliced_apple_wedges(parent); return True
    if body_name == "whole_fruit":
        build_whole_apple(parent); return True
    if body_name == "paring_knife":
        build_paring_knife(parent); return True
    if body_name == "sauce_cruet":
        build_sauce_cruet(parent, "#1c0a03", "#b8241d"); return True
    if body_name in ("side_ramekin", "side_ramekin_body"):
        build_fluted_ramekin(parent); return True
    if body_name in ("lunch_fork", "dinner_fork"):
        build_fork(parent); return True

    # Morning Coffee (Flagship Authentic Chemex Pour-Over Bar)
    if body_name == "work_laptop":
        build_work_laptop(parent); return True
    if body_name == "brew_scale":
        build_brew_scale(parent); return True
    if body_name == "chemex_carafe":
        build_chemex_carafe(parent); return True
    if body_name == "paper_filter":
        build_paper_filter(parent); return True
    if body_name == "trash_bin":
        build_coffee_trash_bin(parent); return True
    if body_name == "coffee_grinder":
        build_coffee_grinder(parent); return True
    if body_name == "grinder_catch_cup":
        build_grinder_catch_cup(parent); return True
    if body_name == "gooseneck_kettle":
        build_gooseneck_kettle(parent); return True
    if body_name == "coffee_mug":
        build_ceramic_mug(parent); return True
    if body_name == "creamer_pitcher":
        build_creamer_pitcher(parent); return True
    if body_name == "breakfast_pastry":
        build_croissant(parent); return True
    if body_name in ("coffee_spoon", "soup_spoon", "serving_ladle"):
        build_spoon(parent); return True

    # Chicken Noodle Soup
    if body_name == "stockpot":
        build_stockpot(parent); return True
    if body_name in ("sink_tray", "cleanup_bin"):
        build_sink_tray(parent); return True
    if body_name == "soup_bowl":
        build_soup_bowl(parent); return True
    if body_name == "chili_cruet":
        build_sauce_cruet(parent, "#a81911", "#d4a437"); return True
    if body_name in ("prep_bowl_1", "prep_bowl_2"):
        prof = [(0, 0), (0.017, 0), (0.025, 0.014), (0.026, 0.026), (0.023, 0.026), (0.021, 0.012), (0, 0.004)]
        _link(_lathe_mesh(f"ss_{body_name}", prof, segs=32), parent, mat_metal("prep_steel", "#cfd6de", rough=0.20))
        return True

    # Floral Centerpiece (Botanical Roses, Ranunculus, Hydrangea & Silver-Dollar Eucalyptus!)
    if body_name == "centerpiece_vase":
        build_flower_vase(parent); return True
    if body_name.startswith("stem_"):
        col_map = {
            "ivory": ("#fbf5e8", "rose"),
            "blush": ("#e8aeb5", "rose"),
            "sage": ("#6d8c78", "eucalyptus"),
            "cobalt": ("#3a63b8", "hydrangea"),
            "amber": ("#e89c24", "rose"),
            "scarlet": ("#b81c24", "rose"),
        }
        bcol, sp = next((v for k, v in col_map.items() if k in body_name), ("#fbf5e8", "rose"))
        ht = 0.104 if "tall" in body_name else 0.068
        build_flower_stem(parent, bcol, ht, species=sp); return True

    # Plant Care
    if body_name == "terracotta_pot":
        build_terracotta_pot(parent, with_leaves=True, radius=0.052, height=0.056); return True
    if body_name == "herb_pot":
        build_terracotta_pot(parent, with_leaves=False, radius=0.028, height=0.044); return True
    if body_name == "watering_can":
        build_watering_can(parent); return True
    if body_name == "soil_scoop":
        build_garden_trowel(parent); return True
    if body_name == "compost_bin":
        build_woven_organizer_basket(parent, (0.115, 0.105, 0.036), "compost_bin", "#3d473a"); return True
    if body_name == "drop_cloth_mat":
        build_drop_cloth_mat(parent); return True
    if body_name == "yellow_leaf":
        _curved_stem("wilted_petiole", [(-0.022, 0.0, 0.002), (-0.012, 0.0, 0.003)], 0.0012, parent, mat_wood("wilted_stem", "#8a6d32", "#5e481e"))
        _link(_ellipsoid("wilted_yellow_leaf", (0.018, 0.0095, 0.0018), (0.003, 0, 0.0035), (0.18, 0.14, 0.12), segs=16), parent, mat_petal("wilted_yellow", "#d4a62a"))
        return True

    # KonMari Laundry (Heirloom Oak+Linen Organizers & Sculpted Crewnecks, Cable-Knit Sweater & Silk Blouse!)
    if body_name == "left_dresser_tray":
        build_dresser_tray(parent, (0.23, 0.135, 0.034), "left_dresser"); return True
    if body_name == "right_dresser_tray":
        build_dresser_tray(parent, (0.20, 0.135, 0.034), "right_dresser"); return True
    if body_name == "shirt_white":
        build_folded_garment(parent, "#f5f4ef", (0.044, 0.052, 0.032)); return True
    if body_name == "shirt_slate":
        build_folded_garment(parent, "#637a94", (0.044, 0.052, 0.032)); return True
    if body_name == "shirt_navy":
        build_folded_garment(parent, "#1e304a", (0.044, 0.052, 0.032)); return True
    if body_name == "sweater_heavy":
        build_folded_sweater(parent, "#7d5538", (0.058, 0.058, 0.028)); return True
    if body_name == "silk_blouse":
        build_folded_silk_blouse(parent, "#f7e8dc", (0.054, 0.054, 0.016)); return True
    if body_name == "stray_sock":
        build_striped_crew_sock(parent); return True

    # Flagship Airport Carry-On Suitcase & Authentic Travel Items
    if body_name == "carryon_suitcase":
        build_carryon_suitcase(parent); return True
    if body_name == "suitcase_lid":
        build_suitcase_lid(parent); return True
    if body_name == "folded_shirt":
        build_collared_dress_shirt(parent); return True
    if body_name == "vintage_watch_box":
        build_vintage_watch_box(parent); return True
    if body_name == "camera_body":
        build_camera_body(parent); return True
    if body_name == "passport_wallet":
        build_passport_wallet(parent); return True
    if body_name == "boarding_earbuds":
        build_boarding_earbuds(parent); return True

    # Flagship Dinner Clear & Legitimate Architectural/Watercolor WIP
    if body_name == "blueprint_tile":
        build_open_sketchbook(parent); return True
    if body_name == "brass_caliper":
        build_drafting_compass_and_pencil(parent); return True
    if body_name == "project_box":
        build_watercolor_tin(parent); return True
    if body_name == "keepsake_compass":
        build_keepsake_pocket_compass(parent); return True
    if body_name == "project_caddy_tray":
        build_artist_caddy_tray(parent); return True
    if body_name == "bin_tools":
        build_woven_organizer_basket(parent, (0.135, 0.095, 0.034), "bin_tools", "#455569"); return True
    if body_name == "bin_parts":
        build_woven_organizer_basket(parent, (0.135, 0.095, 0.034), "bin_parts", "#8a6246"); return True

    # Host Prep, Dinner, Game Night
    if body_name == "tape_dispenser":
        build_tape_dispenser(parent); return True
    if body_name == "paper_scraps":
        build_paper_scraps(parent); return True
    if body_name == "hideaway_bin":
        build_woven_organizer_basket(parent, (0.140, 0.100, 0.036), "hideaway_bin", "#323740"); return True
    if body_name in ("favor_box_1", "favor_box_2", "favor_box_3"):
        fcol = {"favor_box_1": "#e8a0ab", "favor_box_2": "#9ab8e0", "favor_box_3": "#a5d4b2"}[body_name]
        m_fb = mat_ceramic(f"favor_box_{body_name}", fcol, rough=0.45, coat=0.18)
        m_in = mat_ceramic("favor_box_inner", "#faf8f3", rough=0.55, coat=0.08)
        _link(_rounded_box(f"{body_name}_fl", (0.068, 0.068, 0.005), (0, 0, 0.0025), 0.001), parent, m_in)
        for tag, dims, pos in (
            ("n", (0.072, 0.0045, 0.026), (0, 0.0338, 0.013)),
            ("s", (0.072, 0.0045, 0.026), (0, -0.0338, 0.013)),
            ("e", (0.0045, 0.068, 0.026), (0.0338, 0, 0.013)),
            ("w", (0.0045, 0.068, 0.026), (-0.0338, 0, 0.013)),
        ):
            _link(_rounded_box(f"{body_name}_{tag}", dims, pos, 0.0012), parent, m_fb)
        return True
    if body_name == "heirloom_candlestick":
        build_candlestick(parent); return True
    if body_name == "crystal_bowl":
        build_crystal_bowl(parent); return True
    if body_name == "glass_carafe":
        build_glass_carafe(parent); return True
    if body_name == "dinner_plate":
        build_dinner_plate(parent); return True
    if body_name.startswith("ribbon_"):
        build_ribbon_bow(parent); return True
    if body_name in ("drink_1", "drink_2"):
        build_drink_glass(parent, "#d97a26" if body_name == "drink_1" else "#3a8abf"); return True
    if body_name == "communal_snack_bowl":
        build_snack_bowl(parent, 0.044, "#c98548"); return True
    if body_name in ("personal_snack_1", "personal_snack_2"):
        build_snack_bowl(parent, 0.028, "#4c7ea3"); return True
    if body_name == "pieces_host":
        build_chess_pieces(parent, "#2b2b30"); return True
    if body_name == "pieces_guest":
        build_chess_pieces(parent, "#efe7d6"); return True

    # Flagship Near-Transfer Vietnamese Pho Assets
    if body_name == "pho_bowl":
        build_pho_bowl(parent); return True
    if body_name == "broth_kettle":
        build_broth_kettle(parent); return True
    if body_name == "sriracha_bottle":
        build_sriracha_bottle(parent); return True
    if body_name == "sauce_dish":
        build_sauce_dish(parent); return True
    if body_name == "black_cleanup_tray":
        build_black_cleanup_tray(parent); return True
    if body_name == "bean_sprout_tray":
        build_garnish_prep_tray(parent, "sprouts"); return True
    if body_name == "herb_prep_tray":
        build_garnish_prep_tray(parent, "herbs"); return True
    if body_name == "used_beef_tray":
        build_used_beef_tray(parent); return True
    if body_name == "noodle_wrapper":
        build_noodle_wrapper(parent); return True
    if body_name == "pho_spoon":
        build_pho_spoon(parent); return True
    if body_name == "pho_chopsticks":
        build_pho_chopsticks(parent); return True
    if body_name == "bamboo_mat":
        build_bamboo_mat(parent); return True
    if body_name == "warming_pad":
        build_warming_pad(parent); return True

    # Flagship Near-Transfer Chicken Noodle Soup Assets (visually paired with Vietnamese Pho)
    if body_name == "chicken_soup_bowl":
        build_chicken_soup_bowl_v2(parent); return True
    if body_name == "broth_saucepan":
        build_broth_saucepan(parent); return True
    if body_name == "soup_topping_dish":
        build_soup_topping_dish(parent); return True
    if body_name == "soup_sauce_dish":
        build_soup_sauce_dish(parent); return True
    if body_name == "soup_prep_1":
        build_soup_used_prep_bowl(parent, 1); return True
    if body_name == "soup_prep_2":
        build_soup_used_prep_bowl(parent, 2); return True
    if body_name == "soup_linen_mat":
        build_soup_linen_mat(parent); return True
    if body_name == "soup_cooktop":
        build_soup_cooktop(parent); return True

    # Zero-Overlap Dairy-Free / Belgian Waffle Brunch Study + CoRL 2027 6-Scenario Suite (S2–S7)
    _helpers = {
        "link": _link,
        "lathe": _lathe_mesh,
        "rbox": _rounded_box,
        "mat_ceramic": mat_ceramic,
        "mat_metal": mat_metal,
        "mat_glass": mat_glass,
        "mat_liquid": mat_liquid,
        "mat_wood": mat_wood,
    }
    from visual_prefs.v4.cycles_dairy_assets import build_dairy_prop
    if build_dairy_prop(body_name, parent, _helpers):
        return True
    from visual_prefs.v4.cycles_corl_assets import build_corl_prop
    if build_corl_prop(body_name, parent, _helpers):
        return True

    return False


# ---------------------------------------------------------------------------
# Flagship Near-Transfer Vietnamese Pho Sculpted PBR Assets (Culinary Audit v2)
# ---------------------------------------------------------------------------


def _mat_marbled_beef() -> bpy.types.Material:
    name = "pho_marbled_beef"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, nt, bsdf = _new_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    # Fibrous grain stretched along X + mottled fat marbling
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 4.5, 1.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 85.0
    noise.inputs["Detail"].default_value = 9.0
    noise.inputs["Roughness"].default_value = 0.72
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = _rgba("#4d2517")  # tender cooked brisket dark brown
    mix.inputs["B"].default_value = _rgba("#8a4635")  # partially poached rare eye-round rosy brown
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.48
    bmp.inputs["Distance"].default_value = 0.0018
    nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Roughness", 0.42)
    _set_input(bsdf, "Coat Weight", 0.36)
    _set_input(bsdf, "Coat Roughness", 0.22)
    _set_input(bsdf, "Subsurface Weight", 0.08)
    return mat


def _mat_rice_noodle() -> bpy.types.Material:
    name = "pho_banh_pho_noodle"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, _, bsdf = _new_bsdf(name)
    _set_input(bsdf, "Base Color", _rgba("#f8f5ec"))
    _set_input(bsdf, "Roughness", 0.22)
    _set_input(bsdf, "Coat Weight", 0.55)
    _set_input(bsdf, "Coat Roughness", 0.12)
    _set_input(bsdf, "Subsurface Weight", 0.42)
    _set_input(bsdf, "Subsurface Scale", 0.004)
    return mat


def _mat_sriracha_sauce() -> bpy.types.Material:
    """Rich, deep glossy chili-red Sriracha sauce (realistic gloss highlight without flat-mirror pink glare)."""
    name = "sriracha_sauce_puddle"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, nt, bsdf = _new_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 280.0
    noise.inputs["Detail"].default_value = 7.0
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = _rgba("#7d0703")
    mix.inputs["B"].default_value = _rgba("#b51107")
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.08
    bmp.inputs["Distance"].default_value = 0.0006
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Roughness", 0.16)
    _set_input(bsdf, "Coat Weight", 0.45)
    _set_input(bsdf, "Coat Roughness", 0.12)
    _set_input(bsdf, "Subsurface Weight", 0.01)
    return mat


def mat_pho_broth(spicy: bool = False) -> bpy.types.Material:
    """Shimmering rich golden-amber beef bone pho broth (or vivid Sriracha-infused spicy red broth)."""
    name = "pho_broth_rich_spicy" if spicy else "pho_broth_rich_golden"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, nt, bsdf = _new_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 145.0
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 75.0
    noise.inputs["Detail"].default_value = 5.0
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    if spicy:
        mix.inputs["A"].default_value = _rgba("#911205")  # unmistakable spicy Sriracha chili-red broth
        mix.inputs["B"].default_value = _rgba("#c92c0a")  # bright chili-oil shimmer highlights
    else:
        mix.inputs["A"].default_value = _rgba("#7d4008")  # deep caramelized star-anise & marrow golden broth
        mix.inputs["B"].default_value = _rgba("#ba6c12")  # warm clear golden highlights
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.045
    bmp.inputs["Distance"].default_value = 0.0005
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(vor.outputs["Distance"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Roughness", 0.09)
    _set_input(bsdf, "Coat Weight", 0.42)
    _set_input(bsdf, "Coat Roughness", 0.06)
    _set_input(bsdf, "IOR", 1.34)
    _set_input(bsdf, "Transmission Weight", 0.08)
    _set_input(bsdf, "Subsurface Weight", 0.14)
    return mat


def _beef_slice_mesh(name: str, rx: float, ry: float, seed: int, loc: tuple[float, float, float], rot: tuple[float, float, float]) -> bpy.types.Object:
    """Thin, organically wavy & irregular-edged slice of rare eye-round / brisket pho beef (NOT a smooth pebble!)."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    n_u, n_v = 10, 7
    top_grid = []
    bot_grid = []
    thick = 0.0014
    for iu in range(n_u):
        u = (iu / (n_u - 1)) * 2.0 - 1.0
        t_row, b_row = [], []
        for iv in range(n_v):
            v = (iv / (n_v - 1)) * 2.0 - 1.0
            # Soft rounded organic irregular perimeter
            ang = math.atan2(v, u)
            rad = math.hypot(u, v)
            scale_edge = 1.0 + 0.14 * math.sin(3.0 * ang + seed * 1.7) + 0.08 * math.cos(5.0 * ang - seed)
            x = u * rx * scale_edge * (1.0 - 0.18 * v * v)
            y = v * ry * scale_edge * (1.0 - 0.14 * u * u)
            # Natural rippled curl in Z so light catches folds like real poached thin beef
            z_wave = (
                0.0022 * math.sin(u * 2.6 + seed * 1.3) * math.cos(v * 1.9 - seed * 0.7)
                + 0.0014 * math.cos((u + v) * 3.1 + seed)
                + 0.0010 * (u * u + v * v)
            )
            edge_taper = max(0.35, 1.0 - 0.45 * min(1.0, rad))
            t_row.append(bm.verts.new((x, y, z_wave + thick * 0.5 * edge_taper)))
            b_row.append(bm.verts.new((x, y, z_wave - thick * 0.5 * edge_taper)))
        top_grid.append(t_row)
        bot_grid.append(b_row)
    for iu in range(n_u - 1):
        for iv in range(n_v - 1):
            bm.faces.new((top_grid[iu][iv], top_grid[iu + 1][iv], top_grid[iu + 1][iv + 1], top_grid[iu][iv + 1]))
            bm.faces.new((bot_grid[iu][iv], bot_grid[iu][iv + 1], bot_grid[iu + 1][iv + 1], bot_grid[iu + 1][iv]))
    # Stitch outer rim
    for iu in range(n_u - 1):
        bm.faces.new((bot_grid[iu][0], bot_grid[iu + 1][0], top_grid[iu + 1][0], top_grid[iu][0]))
        bm.faces.new((top_grid[iu][-1], top_grid[iu + 1][-1], bot_grid[iu + 1][-1], bot_grid[iu][-1]))
    for iv in range(n_v - 1):
        bm.faces.new((top_grid[0][iv], top_grid[0][iv + 1], bot_grid[0][iv + 1], bot_grid[0][iv]))
        bm.faces.new((bot_grid[-1][iv], bot_grid[-1][iv + 1], top_grid[-1][iv + 1], top_grid[-1][iv]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    obj.location = loc
    obj.rotation_euler = rot
    return obj


def _cilantro_leaf_mesh(name: str, scale: float, loc: tuple[float, float, float], rot: tuple[float, float, float]) -> bpy.types.Object:
    """Delicate ruffled 3-lobe fresh cilantro leaf (flat herbal geometry, NOT a glossy candy oval!)."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    c = bm.verts.new((0.0, 0.0, 0.0002))
    ring = []
    n_pts = 18
    for i in range(n_pts):
        th = (i / n_pts) * 2.0 * math.pi
        # Characteristic 3-lobed notched cilantro leaf contour
        r = scale * (0.68 + 0.30 * math.cos(3.0 * th) + 0.12 * math.cos(9.0 * th))
        z = 0.0004 * math.sin(3.0 * th)
        ring.append(bm.verts.new((r * math.cos(th), r * math.sin(th), z)))
    for i in range(n_pts):
        bm.faces.new((c, ring[i], ring[(i + 1) % n_pts]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    obj.location = loc
    obj.rotation_euler = rot
    return obj


def _mat_sriracha_plastic() -> bpy.types.Material:
    name = "sriracha_glossy_red"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, nt, bsdf = _new_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 180.0
    noise.inputs["Detail"].default_value = 5.0
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = _rgba("#a81008")
    mix.inputs["B"].default_value = _rgba("#cc1f10")
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    _set_input(bsdf, "Roughness", 0.11)
    _set_input(bsdf, "Coat Weight", 0.95)
    _set_input(bsdf, "Coat Roughness", 0.04)
    _set_input(bsdf, "Subsurface Weight", 0.10)
    return mat


def _curved_ribbon(name: str, pts: list[tuple[float, float, float]], width: float = 0.0028, thick: float = 0.0011) -> bpy.types.Object:
    """Create a smooth organic ribbon (flat banh pho rice noodle or curved bean sprout) along 3D polyline."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    rings = []
    for i, p in enumerate(pts):
        v = Vector(p)
        if i == 0:
            tng = (Vector(pts[1]) - v).normalized()
        elif i == len(pts) - 1:
            tng = (v - Vector(pts[i - 1])).normalized()
        else:
            tng = (Vector(pts[i + 1]) - Vector(pts[i - 1])).normalized()
        up = Vector((0, 0, 1))
        side = tng.cross(up)
        if side.length < 1e-4:
            side = Vector((1, 0, 0))
        else:
            side.normalize()
        nrm = side.cross(tng).normalized()
        hw, ht = width * 0.5, thick * 0.5
        ring = [
            bm.verts.new(v - side * hw - nrm * ht),
            bm.verts.new(v + side * hw - nrm * ht),
            bm.verts.new(v + side * hw + nrm * ht),
            bm.verts.new(v - side * hw + nrm * ht),
        ]
        rings.append(ring)
    for j in range(len(rings) - 1):
        for s in range(4):
            sn = (s + 1) % 4
            bm.faces.new((rings[j][s], rings[j][sn], rings[j + 1][sn], rings[j + 1][s]))
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    return bpy.data.objects.new(name, me)


def build_pho_bowl(parent: bpy.types.Object) -> None:
    """Restaurant-grade 112 mm flared cobalt-rimmed porcelain Vietnamese pho bowl:
    lush silky flat banh pho rice noodles on one half, fanned marbled rare beef/brisket slices on the other,
    paper-thin white onion crescents, bright green scallions, cilantro & red Thai chili floating atop rich golden-amber broth."""
    m_porc = mat_ceramic("pho_porcelain", "#f8f6f0", rough=0.08, coat=0.96)
    m_blue = mat_ceramic("pho_cobalt_band", "#163a75", rough=0.10, coat=0.95)
    m_noodle = _mat_rice_noodle()
    m_beef = _mat_marbled_beef()
    m_scallion = mat_ceramic("pho_scallion", "#2e8c33", rough=0.34, coat=0.32)
    m_cilantro = mat_ceramic("pho_cilantro", "#237328", rough=0.48, coat=0.14)
    m_onion = mat_ceramic("pho_onion", "#f7f5ee", rough=0.22, coat=0.45)
    m_chili = mat_ceramic("pho_red_chili", "#d9170d", rough=0.22, coat=0.55)

    # Tapered foot (clean Franka grip around z=14..28 mm) flaring into generous 112 mm restaurant pho bowl rim!
    prof = [
        (0.0005, 0.001),
        (0.025, 0.001),
        (0.027, 0.008),
        (0.026, 0.012),
        (0.034, 0.025),
        (0.047, 0.042),
        (0.056, 0.058),
        (0.057, 0.061),
        (0.0535, 0.061),
        (0.0518, 0.056),
        (0.043, 0.041),
        (0.030, 0.024),
        (0.020, 0.013),
        (0.0005, 0.012),
    ]
    _link(_lathe_mesh("pho_bowl_body", prof, segs=52), parent, m_porc)

    # Classic Vietnamese blue-and-white porcelain double rim stripes (outer & inner)
    for z_b, r_b, rad_m in ((0.0575, 0.0562, 0.0012), (0.0505, 0.0522, 0.0009), (0.0580, 0.0522, 0.0008)):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=r_b, minor_radius=rad_m, major_segments=52, minor_segments=10, location=(0, 0, z_b)
        )
        _link(bpy.context.object, parent, m_blue)

    # 1) Lush flowing nest of 36 SMOOTH 18-segment silky ivory banh pho rice noodles (zero polygon kinks!)
    for i in range(36):
        if i < 26:
            a0 = 1.75 + (i / 26.0) * 3.35 + 0.14 * math.sin(i * 1.9)
            r_mid = 0.008 + 0.029 * ((i * 7 % 13) / 12.0)
            z_base = 0.0385 + 0.0052 * ((i * 5 % 11) / 10.0)
        else:
            a0 = -0.9 + ((i - 26) / 10.0) * 2.4
            r_mid = 0.012 + 0.024 * ((i * 3 % 9) / 8.0)
            z_base = 0.0365 + 0.0040 * ((i * 4 % 7) / 6.0)
        pts = []
        n_seg = 18
        for s in range(n_seg):
            u = (s / (n_seg - 1)) - 0.5
            ang = a0 + u * 1.45
            rr = max(0.003, min(0.0415, r_mid + 0.0075 * math.sin(u * 4.8 + i * 1.1)))
            zz = z_base + 0.0022 * math.cos(u * 3.8 + i * 0.8)
            pts.append((rr * math.cos(ang), rr * math.sin(ang), zz))
        _link(_curved_ribbon(f"pho_noodle_{i}", pts, width=0.0033, thick=0.0010), parent, m_noodle)

    # 2) 6 organically wavy, thinly-sliced marbled rare beef (tai) & tender brisket (chin) strips draped on back-right!
    beef_specs = [
        ((0.016, 0.020, 0.0428), (0.0165, 0.0102), (0.10, -0.08, -0.55)),
        ((0.025, 0.007, 0.0432), (0.0160, 0.0098), (-0.08, 0.10, -1.15)),
        ((0.021, -0.009, 0.0429), (0.0155, 0.0096), (0.09, 0.10, -1.65)),
        ((0.003, 0.024, 0.0426), (0.0160, 0.0098), (-0.09, -0.07, -0.15)),
        ((0.009, 0.005, 0.0436), (0.0158, 0.0094), (0.07, -0.09, -0.80)),
        ((-0.007, 0.019, 0.0424), (0.0145, 0.0092), (-0.08, 0.08, 0.35)),
    ]
    for i, (loc, (rx, ry), rot) in enumerate(beef_specs):
        _link(_beef_slice_mesh(f"pho_beef_{i}", rx, ry, i + 1, loc, rot), parent, m_beef)

    # 3) Dynamically-added fresh toppings inside pho_bowl (HIDDEN at t=0 until robot pours each garnish dish into pho_bowl!)
    #    a) Peppers & Sprouts group (`pho_dyn_pepper_*`): jalapeños, red Thai chilies & white onion crescents
    m_jal = mat_ceramic("pho_jalapeno_skin", "#26822c", rough=0.24, coat=0.52)
    onion_specs = [
        (-0.004, 0.006, 0.4), (0.006, 0.011, -0.6), (0.010, -0.004, 1.4),
        (-0.010, -0.003, 0.9), (-0.001, -0.011, -0.3), (0.002, 0.001, 2.2),
        (-0.015, 0.009, -1.1), (0.014, 0.006, 0.2),
    ]
    for i, (ox, oy, oa) in enumerate(onion_specs):
        cpts = [
            (ox + 0.0085 * math.cos(oa + u), oy + 0.0085 * math.sin(oa + u), 0.0446 + 0.0004 * (i % 3))
            for u in (-0.72, -0.48, -0.24, 0.0, 0.24, 0.48, 0.72)
        ]
        o_obj = _curved_ribbon(f"pho_dyn_pepper_onion_{i}", cpts, width=0.0017, thick=0.0006)
        _link(o_obj, parent, m_onion)
        o_obj.hide_render = True
        o_obj.hide_viewport = True

    for i, (jx, jy) in enumerate(((-0.018, 0.014), (0.018, 0.010), (-0.008, -0.018), (0.012, -0.015))):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.0048, minor_radius=0.0013, major_segments=18, minor_segments=8,
            location=(jx, jy, 0.0456),
            rotation=(0.12, -0.10, i * 0.9),
        )
        j_obj = bpy.context.object
        j_obj.name = f"pho_dyn_pepper_jal_{i}"
        _link(j_obj, parent, m_jal)
        j_obj.hide_render = True
        j_obj.hide_viewport = True

    for i, (rx, ry) in enumerate(((-0.003, 0.014), (0.013, -0.004), (-0.010, -0.013), (0.004, 0.020))):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.0027, minor_radius=0.00088, major_segments=16, minor_segments=6,
            location=(rx, ry, 0.0464),
            rotation=(0.08, -0.08, i * 1.1),
        )
        r_obj = bpy.context.object
        r_obj.name = f"pho_dyn_pepper_chili_{i}"
        _link(r_obj, parent, m_chili)
        r_obj.hide_render = True
        r_obj.hide_viewport = True

    #    b) Green Onions & Fresh Herbs group (`pho_dyn_herb_*`): 16 chopped green scallion rings + 9 ruffled cilantro leaves
    scallions = [
        (-0.025, 0.004), (-0.016, 0.019), (0.001, 0.027), (0.019, 0.013),
        (0.027, -0.006), (0.014, -0.021), (-0.005, -0.025), (-0.022, -0.015),
        (-0.005, 0.007), (0.009, 0.002), (-0.012, -0.005), (0.004, -0.010),
        (-0.018, -0.004), (0.015, 0.001), (0.002, 0.015), (-0.009, 0.013),
    ]
    for i, (sx, sy) in enumerate(scallions):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=0.0026, minor_radius=0.0008, major_segments=16, minor_segments=6,
            location=(sx, sy, 0.0450 + 0.0005 * (i % 3)),
            rotation=(0.12 * ((i % 3) - 1), -0.10 * ((i % 2) * 2 - 1), i * 0.7),
        )
        s_obj = bpy.context.object
        s_obj.name = f"pho_dyn_herb_scallion_{i}"
        _link(s_obj, parent, m_scallion)
        s_obj.hide_render = True
        s_obj.hide_viewport = True

    for i, (cx, cy, ca) in enumerate((
        (-0.007, 0.012, 0.4), (0.012, 0.014, -0.8), (0.016, -0.012, 1.3), (-0.015, -0.010, 2.2),
        (0.001, 0.001, 0.9), (-0.026, 0.008, -0.4), (0.007, -0.024, 1.8), (-0.003, -0.014, -1.2), (0.020, 0.002, 0.5),
    )):
        c_obj = _cilantro_leaf_mesh(f"pho_dyn_herb_cilantro_{i}", 0.0058, (cx, cy, 0.0458 + 0.0003 * (i % 3)), (0.06, -0.06, ca))
        _link(c_obj, parent, m_cilantro)
        c_obj.hide_render = True
        c_obj.hide_viewport = True

    # Rich shimmering shallow amber broth sheen visible under dry noodles + dynamic rising golden/spicy broth meniscus!
    m_broth = mat_pho_broth(spicy=False)
    base_b = _cyl("pho_base_broth_sheen", 0.035, 0.002, (0, 0, 0.028), segs=40)
    _link(base_b, parent, m_broth)

    men = _cyl("pho_dynamic_broth", 0.0448, 0.0025, (0, 0, 0.030), segs=48)
    _link(men, parent, m_broth)
    men.hide_render = True
    men.hide_viewport = True


def build_broth_kettle(parent: bpy.types.Object) -> None:
    """Substantial warm brushed copper hot pho broth kettle with graceful S-curved spout, brass domed lid & dark walnut handle."""
    m_cop = mat_metal("pho_kettle_copper", "#c77e48", rough=0.19)
    m_dark = mat_wood("pho_kettle_wood", "#3b2212", "#221208", scale=10.0, rough=0.34)
    m_brass = mat_metal("pho_kettle_brass", "#deb868", rough=0.15)

    prof = [
        (0.0005, 0.001),
        (0.031, 0.001),
        (0.036, 0.016),
        (0.034, 0.044),
        (0.0265, 0.062),
        (0.0285, 0.069),
        (0.0240, 0.069),
        (0.0230, 0.062),
        (0.0005, 0.062),
    ]
    _link(_lathe_mesh("pho_kettle_body", prof, segs=44), parent, m_cop)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.0342, minor_radius=0.0011, major_segments=44, minor_segments=8, location=(0, 0, 0.041))
    _link(bpy.context.object, parent, m_brass)
    _link(_ellipsoid("pho_kettle_lid", (0.0230, 0.0230, 0.0065), (0, 0, 0.067), segs=24), parent, m_brass)
    _link(_ellipsoid("pho_kettle_knob", (0.0062, 0.0062, 0.0055), (0, 0, 0.075), segs=18), parent, m_dark)
    # Graceful S-curved slender pouring spout on +x
    spout_pts = [(0.029, 0.0, 0.024), (0.039, 0.0, 0.035), (0.044, 0.0, 0.050), (0.052, 0.0, 0.063)]
    _link(_curved_ribbon("pho_kettle_spout", spout_pts, width=0.0075, thick=0.0075), parent, m_cop)
    # Curved dark walnut side handle on -x
    _link(_rounded_box("pho_kettle_htop", (0.019, 0.0075, 0.0060), (-0.037, 0.0, 0.056), 0.0016), parent, m_dark)
    _link(_rounded_box("pho_kettle_hbot", (0.019, 0.0075, 0.0060), (-0.037, 0.0, 0.022), 0.0016), parent, m_dark)
    _link(_rounded_box("pho_kettle_hvert", (0.0075, 0.0085, 0.040), (-0.045, 0.0, 0.039), 0.002), parent, m_dark)


def build_sriracha_bottle(parent: bpy.types.Object) -> None:
    """Sleek Huy Fong-style Sriracha squeeze bottle: smooth glossy ruby-red plastic silhouette, flush minimal white-print stripes, ribbed emerald-green twist nozzle (NO protruding rings!)."""
    m_red = _mat_sriracha_plastic()
    m_green = mat_ceramic("sriracha_green_cap", "#147a2a", rough=0.20, coat=0.75)
    m_print = mat_ceramic("sriracha_white_print", "#f4f2ea", rough=0.45, coat=0.18)

    # Tall slender iconic squeeze bottle body
    prof = [
        (0.0005, 0.001),
        (0.0178, 0.001),
        (0.0196, 0.010),
        (0.0196, 0.054),
        (0.0155, 0.064),
        (0.0098, 0.070),
        (0.0005, 0.070),
    ]
    _link(_lathe_mesh("sriracha_body", prof, segs=40), parent, m_red)

    # Signature ribbed bright-green conical squeeze nozzle cap
    cap_prof = [
        (0.0005, 0.069),
        (0.0110, 0.069),
        (0.0112, 0.077),
        (0.0086, 0.080),
        (0.0056, 0.086),
        (0.0024, 0.096),
        (0.0005, 0.096),
    ]
    _link(_lathe_mesh("sriracha_green_nozzle", cap_prof, segs=32, ruffle_amp=0.00045, ruffle_freq=20), parent, m_green)

    # Clean, paper-thin FLUSH printed graphic text-lines (0.12 mm flush cylinder bands — sleek, modern, zero cartoon hoops!)
    for z_l, h_l, m_l in (
        (0.0475, 0.0014, m_print),
        (0.0442, 0.0010, m_green),
        (0.0360, 0.0016, m_print),
        (0.0325, 0.0009, m_print),
        (0.0230, 0.0012, m_print),
        (0.0198, 0.0010, m_green),
    ):
        _link(_cyl(f"sriracha_band_{z_l:.4f}", 0.01972, h_l, (0, 0, z_l), segs=40), parent, m_l)


def build_sauce_dish(parent: bpy.types.Object) -> None:
    """Clean white porcelain dipping saucer with cobalt rim & dynamic rising deep crimson Sriracha puddle."""
    m_porc = mat_ceramic("pho_sauce_dish_white", "#f8f6f0", rough=0.09, coat=0.95)
    m_blue = mat_ceramic("pho_cobalt_band", "#163a75", rough=0.10, coat=0.95)
    prof = [
        (0.0005, 0.001),
        (0.024, 0.001),
        (0.034, 0.012),
        (0.036, 0.025),
        (0.032, 0.025),
        (0.029, 0.011),
        (0.020, 0.006),
        (0.0005, 0.006),
    ]
    _link(_lathe_mesh("sauce_dish_body", prof, segs=40), parent, m_porc)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.0355, minor_radius=0.0009, major_segments=40, minor_segments=8, location=(0, 0, 0.0242))
    _link(bpy.context.object, parent, m_blue)
    # Deep glossy chili-red Sriracha sauce puddle (slightly curved liquid dome avoids flat overhead mirror glare!)
    m_sri = _mat_sriracha_sauce()
    pool = _ellipsoid("sauce_dish_dynamic_sriracha", (0.0265, 0.0265, 0.0038), (0, 0, 0.010), segs=36)
    _link(pool, parent, m_sri)
    pool.hide_render = True
    pool.hide_viewport = True


def build_black_cleanup_tray(parent: bpy.types.Object) -> None:
    """Sleek restaurant matte-black melamine cleanup tray (175 x 105 x 32 mm) with subtle beveled lip & rim accent."""
    m_blk = mat_ceramic("matte_black_cleanup_tray", "#191c22", rough=0.46, coat=0.22)
    m_in = mat_ceramic("matte_black_cleanup_inner", "#111318", rough=0.58, coat=0.10)
    m_lip = mat_ceramic("matte_black_cleanup_lip", "#272c34", rough=0.38, coat=0.28)
    w, d, h = 0.175, 0.105, 0.032
    t = 0.0055
    _link(_rounded_box("blk_tray_floor", (w - t, d - t, 0.005), (0, 0, 0.0025), 0.0012), parent, m_in)
    for tag, dims, pos in (
        ("n", (w, t, h), (0, (d - t) / 2, h / 2)),
        ("s", (w, t, h), (0, -(d - t) / 2, h / 2)),
        ("e", (t, d - t, h), ((w - t) / 2, 0, h / 2)),
        ("w", (t, d - t, h), (-(w - t) / 2, 0, h / 2)),
    ):
        _link(_rounded_box(f"blk_tray_{tag}", dims, pos, 0.0018), parent, m_blk)
    # Subtle raised grip lips on left & right short ends
    for sx in (-w / 2 + 0.002, w / 2 - 0.002):
        _link(_rounded_box(f"blk_tray_grip_{sx:.2f}", (0.007, 0.044, 0.004), (sx, 0, h + 0.001), 0.0015), parent, m_lip)


def build_garnish_prep_tray(parent: bpy.types.Object, kind: str) -> None:
    """OPEN shallow cream-white glazed ceramic Vietnamese pho garnish dish (NO lid!) brimming with
    fresh crunchy bean sprouts + sliced jalapeños + red chilies OR lush Thai basil sprigs + juicy lime wedges."""
    m_dish = mat_ceramic("pho_prep_ceramic_ivory", "#f3efe6", rough=0.12, coat=0.90)
    m_rim = mat_ceramic("pho_cobalt_band", "#163a75", rough=0.10, coat=0.95)

    # Open shallow glazed ceramic plate (62 x 58 mm outer footprint, open top, thin 4.5 mm base & 11 mm low rim walls!)
    _link(_rounded_box(f"prep_{kind}_base", (0.058, 0.054, 0.0045), (0, 0, 0.00225), 0.0018), parent, m_dish)
    for tag, dims, pos in (
        ("n", (0.062, 0.0042, 0.0115), (0, 0.0268, 0.0062)),
        ("s", (0.062, 0.0042, 0.0115), (0, -0.0268, 0.0062)),
        ("e", (0.0042, 0.054, 0.0115), (0.0289, 0, 0.0062)),
        ("w", (0.0042, 0.054, 0.0115), (-0.0289, 0, 0.0062)),
    ):
        _link(_rounded_box(f"prep_{kind}_{tag}", dims, pos, 0.0016), parent, m_dish)
    # Thin cobalt edge stripe along ONLY the 4 outer walls (hollow center!)
    for tag, dims, pos in (
        ("rn", (0.0625, 0.0020, 0.0016), (0, 0.0272, 0.0120)),
        ("rs", (0.0625, 0.0020, 0.0016), (0, -0.0272, 0.0120)),
        ("re", (0.0020, 0.0550, 0.0016), (0.0293, 0, 0.0120)),
        ("rw", (0.0020, 0.0550, 0.0016), (-0.0293, 0, 0.0120)),
    ):
        _link(_rounded_box(f"prep_{kind}_{tag}", dims, pos, 0.0005), parent, m_rim)

    if kind == "sprouts":
        m_sp = mat_ceramic("pho_bean_sprout_stem", "#f7f4e8", rough=0.22, coat=0.52)
        m_head = mat_ceramic("pho_bean_sprout_head", "#e6d27c", rough=0.32, coat=0.40)
        m_jal = mat_ceramic("pho_jalapeno_skin", "#26822c", rough=0.20, coat=0.68)
        m_chili = mat_ceramic("pho_red_chili", "#d9170d", rough=0.16, coat=0.80)
        # FULL fresh contents (`prep_pepper_full_*`): sliced jalapeños, red Thai chilies & bean sprouts (hidden after pouring!)
        for i in range(24):
            ang = i * 1.13 + 0.35 * math.sin(i * 2.1)
            cx = 0.013 * math.cos(i * 2.3) * ((i % 4) / 3.0)
            cy = 0.012 * math.sin(i * 1.7) * (((i + 1) % 4) / 3.0)
            z0 = 0.0068 + 0.0020 * (i % 5)
            pts = [
                (cx + (u - 0.5) * 0.025 * math.cos(ang) - 0.0038 * math.sin(u * 3.14) * math.sin(ang),
                 cy + (u - 0.5) * 0.025 * math.sin(ang) + 0.0038 * math.sin(u * 3.14) * math.cos(ang),
                 z0 + 0.0030 * math.sin(u * 3.14))
                for u in (0.0, 0.33, 0.67, 1.0)
            ]
            _link(_curved_ribbon(f"prep_pepper_full_sp_{i}", pts, width=0.0019, thick=0.0016), parent, m_sp)
            if i % 2 == 0:
                _link(_ellipsoid(f"prep_pepper_full_hd_{i}", (0.0022, 0.0015, 0.0014), pts[-1], (0, 0, ang), segs=10), parent, m_head)
        for j, (jx, jy, jz) in enumerate(((-0.014, 0.010, 0.0168), (0.014, -0.009, 0.0163), (0.004, 0.013, 0.0176), (-0.006, -0.012, 0.0160), (0.000, 0.000, 0.0180))):
            bpy.ops.mesh.primitive_torus_add(major_radius=0.0056, minor_radius=0.0015, major_segments=18, minor_segments=8, location=(jx, jy, jz), rotation=(0.18, -0.14, j))
            o = bpy.context.object
            o.name = f"prep_pepper_full_jal_{j}"
            _link(o, parent, m_jal)
        for j, (rx, ry) in enumerate(((-0.010, -0.003), (0.012, 0.008), (0.002, -0.005), (-0.004, 0.009))):
            bpy.ops.mesh.primitive_torus_add(major_radius=0.0029, minor_radius=0.0010, major_segments=14, minor_segments=6, location=(rx, ry, 0.0184), rotation=(0.1, 0.2, j))
            o = bpy.context.object
            o.name = f"prep_pepper_full_chi_{j}"
            _link(o, parent, m_chili)
        # LEFTOVER emptied dish scraps (`prep_pepper_left_*`, hidden until poured!): 2 tiny stray sprout/chili bits left on used dish!
        for li, (lx, ly, la) in enumerate(((-0.012, 0.008, 0.6), (0.011, -0.010, -1.1))):
            s_obj = _curved_ribbon(f"prep_pepper_left_sp_{li}", [(lx - 0.005 * math.cos(la), ly - 0.005 * math.sin(la), 0.0056), (lx + 0.005 * math.cos(la), ly + 0.005 * math.sin(la), 0.0058)], width=0.0015, thick=0.0012)
            _link(s_obj, parent, m_sp)
            s_obj.hide_render = True
            s_obj.hide_viewport = True
        bpy.ops.mesh.primitive_torus_add(major_radius=0.0024, minor_radius=0.0008, major_segments=12, minor_segments=6, location=(0.008, 0.007, 0.0056))
        c_left = bpy.context.object
        c_left.name = "prep_pepper_left_chi_0"
        _link(c_left, parent, m_chili)
        c_left.hide_render = True
        c_left.hide_viewport = True
    else:
        m_stem = mat_ceramic("pho_herb_stem", "#2b5e22", rough=0.42, coat=0.25)
        m_scallion = mat_ceramic("pho_scallion", "#2e8c33", rough=0.34, coat=0.32)
        m_cilantro = mat_ceramic("pho_cilantro", "#237328", rough=0.48, coat=0.14)
        # FULL fresh contents (`prep_herb_full_*`): generous mound of chopped green onions (scallions) & ruffled cilantro leaves!
        for i in range(18):
            ang = i * 1.37
            rad = 0.004 + 0.015 * ((i * 5 % 9) / 8.0)
            sx = rad * math.cos(ang)
            sy = rad * math.sin(ang)
            sz = 0.0075 + 0.0026 * (i % 4)
            bpy.ops.mesh.primitive_torus_add(
                major_radius=0.0031, minor_radius=0.00095, major_segments=16, minor_segments=6,
                location=(sx, sy, sz),
                rotation=(0.35 * ((i % 3) - 1), -0.30 * ((i % 2) * 2 - 1), ang),
            )
            o = bpy.context.object
            o.name = f"prep_herb_full_sc_{i}"
            _link(o, parent, m_scallion)
        for ci, (cx, cy, cz, ca) in enumerate((
            (-0.012, 0.009, 0.0145, 0.4), (0.011, 0.010, 0.0150, -0.7), (0.013, -0.010, 0.0142, 1.4),
            (-0.013, -0.009, 0.0148, 2.1), (0.000, 0.001, 0.0168, 0.8), (-0.003, 0.014, 0.0155, -1.2),
            (0.004, -0.014, 0.0152, 1.9), (-0.016, 0.001, 0.0140, -0.3), (0.016, 0.000, 0.0146, 0.6),
            (-0.005, -0.003, 0.0162, -1.7),
        )):
            _link(_cilantro_leaf_mesh(f"prep_herb_full_cil_{ci}", 0.0068, (cx, cy, cz), (0.18, -0.14, ca)), parent, m_cilantro)
        # LEFTOVER emptied dish scraps (`prep_herb_left_*`, hidden until poured!): 2 stray chopped green onion rings + 1 leftover stem!
        for li, (lx, ly) in enumerate(((-0.011, -0.007), (0.012, 0.009))):
            bpy.ops.mesh.primitive_torus_add(major_radius=0.0026, minor_radius=0.0008, major_segments=12, minor_segments=6, location=(lx, ly, 0.0056), rotation=(0.1, -0.1, li))
            o = bpy.context.object
            o.name = f"prep_herb_left_sc_{li}"
            _link(o, parent, m_scallion)
            o.hide_render = True
            o.hide_viewport = True
        st_left = _curved_ribbon("prep_herb_left_stem", [(-0.008, 0.008, 0.0056), (0.002, 0.004, 0.0058), (0.010, -0.002, 0.0056)], width=0.0012, thick=0.0011)
        _link(st_left, parent, m_stem)
        st_left.hide_render = True
        st_left.hide_viewport = True


def build_pho_spoon(parent: bpy.types.Object) -> None:
    """Traditional deep white porcelain Asian pho soup spoon with curved handle & cobalt motif."""
    m_porc = mat_ceramic("pho_spoon_porcelain", "#f8f6f0", rough=0.08, coat=0.96)
    m_blue = mat_ceramic("pho_cobalt_band", "#183e7a", rough=0.11, coat=0.94)
    _link(_ellipsoid("pho_sp_scoop", (0.0115, 0.023, 0.0068), (0, 0.024, 0.0072), (0.08, 0, 0), segs=24), parent, m_porc)
    _link(_rounded_box("pho_sp_handle", (0.0095, 0.056, 0.0045), (0, -0.016, 0.0105), 0.0018), parent, m_porc)
    _link(_rounded_box("pho_sp_tip", (0.010, 0.008, 0.0048), (0, -0.042, 0.011), 0.0015), parent, m_blue)


def build_pho_chopsticks(parent: bpy.types.Object) -> None:
    """Pair of tapered dark walnut wooden chopsticks resting side-by-side on a cobalt ceramic rest."""
    m_wood = mat_wood("pho_chopstick_walnut", "#4f2c16", "#2c1709", scale=14.0, rough=0.26)
    m_gold = mat_metal("pho_chop_band", "#d9b15f", rough=0.20)
    m_rest = mat_ceramic("pho_cobalt_band", "#183e7a", rough=0.11, coat=0.94)
    for idx, xoff in enumerate((-0.0048, 0.0048)):
        stick = _cyl(f"pho_chopstick_{idx}", 0.0024, 0.112, (xoff, 0.0, 0.0085), (math.pi / 2, 0.0, 0.0), segs=14)
        _link(stick, parent, m_wood)
        band = _cyl(f"pho_chopband_{idx}", 0.00255, 0.005, (xoff, -0.042, 0.0085), (math.pi / 2, 0.0, 0.0), segs=14)
        _link(band, parent, m_gold)
    _link(_rounded_box("pho_chop_rest", (0.024, 0.009, 0.006), (0.0, -0.026, 0.003), 0.0018), parent, m_rest)


def build_bamboo_mat(parent: bpy.types.Object) -> None:
    """Authentic woven Japanese/Vietnamese bamboo dining mat built from 24 real sculpted bamboo slats + dark cotton weaving cords."""
    m_b1 = mat_wood("pho_bamboo_a", "#d6b272", "#b89052", scale=26.0, rough=0.42, bump=0.06)
    m_b2 = mat_wood("pho_bamboo_b", "#c9a262", "#a88044", scale=26.0, rough=0.46, bump=0.06)
    m_cord = mat_ceramic("pho_bamboo_cord", "#2b211a", rough=0.78, coat=0.04)
    n_slats = 24
    tot_d = 0.142
    slat_d = tot_d / n_slats
    for i in range(n_slats):
        y = -tot_d * 0.5 + (i + 0.5) * slat_d
        _link(_rounded_box(f"bamboo_slat_{i}", (0.294, slat_d * 0.86, 0.0028), (0.0, y, 0.0014), 0.0005, segs=2), parent, m_b1 if i % 2 == 0 else m_b2)
    # 3 dark cotton binding threads weaving perpendicular across the slats + dark cloth side borders
    for x_c in (-0.095, 0.0, 0.095):
        _link(_rounded_box(f"bamboo_cord_{x_c:.2f}", (0.0022, tot_d, 0.0033), (x_c, 0.0, 0.00165), 0.0004), parent, m_cord)
    for sx in (-0.1485, 0.1485):
        _link(_rounded_box(f"bamboo_trim_{sx:.2f}", (0.0055, tot_d + 0.002, 0.0035), (sx, 0.0, 0.00175), 0.0006), parent, m_cord)


def build_warming_pad(parent: bpy.types.Object) -> None:
    """Sleek dark-glass broth warming pad with glowing warm-amber ring + subtle whole star anise & cinnamon spice garnish on corner."""
    m_glass = mat_ceramic("pho_pad_black_glass", "#171a20", rough=0.11, coat=0.92)
    m_ring = mat_emissive("pho_pad_amber_ring", "#ff6b1a", strength=2.6)
    m_spice = mat_wood("pho_star_anise", "#4a2414", "#2e140a", scale=45.0, rough=0.58)
    _link(_rounded_box("warm_pad_base", (0.116, 0.116, 0.007), (0, 0, 0.0035), 0.002), parent, m_glass)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.036, minor_radius=0.0014, major_segments=36, minor_segments=8, location=(0, 0, 0.0074))
    _link(bpy.context.object, parent, m_ring)
    # Tiny whole 8-point star anise pod + rolled cinnamon stick right beside the pad corner (signature pho visual cue!)
    for k in range(8):
        ang = k * (math.pi / 4.0)
        _link(_ellipsoid(f"star_anise_pt_{k}", (0.0055, 0.0018, 0.0016), (0.044 + 0.004 * math.cos(ang), -0.044 + 0.004 * math.sin(ang), 0.0092), (0, 0, ang), segs=10), parent, m_spice)
    _link(_cyl("cinnamon_stick", 0.0032, 0.032, (0.042, 0.038, 0.0102), (math.pi / 2, 0.0, 0.45), segs=14), parent, m_spice)


def _crinkled_sheet_mesh(
    name: str, w: float, d: float, amp: float, seed: int, loc: tuple[float, float, float], rot: tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> bpy.types.Object:
    """Organically crumpled thin paper/wrapper sheet (for used butcher paper & torn noodle wrapper trash)."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    nx, ny = 9, 7
    grid = []
    for ix in range(nx):
        u = ix / (nx - 1) - 0.5
        row = []
        for iy in range(ny):
            v = iy / (ny - 1) - 0.5
            x = u * w
            y = v * d
            z = (
                amp * math.sin(u * 7.5 + seed * 1.4) * math.cos(v * 6.2 - seed * 0.9)
                + 0.55 * amp * math.cos((u - v) * 9.0 + seed)
                + 0.35 * amp * (u * u + v * v)
            )
            row.append(bm.verts.new((x, y, z)))
        grid.append(row)
    for ix in range(nx - 1):
        for iy in range(ny - 1):
            bm.faces.new((grid[ix][iy], grid[ix + 1][iy], grid[ix + 1][iy + 1], grid[ix][iy + 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    obj.location = loc
    obj.rotation_euler = rot
    return obj


def build_used_beef_tray(parent: bpy.types.Object) -> None:
    """Unmistakable EMPTY cooking-trash raw-beef supermarket foam tray with crooked crumpled butcher paper pad & faint meat-juice smudge."""
    m_foam = mat_ceramic("trash_beef_foam", "#242830", rough=0.62, coat=0.06)
    m_paper = mat_ceramic("trash_butcher_paper", "#eae3d5", rough=0.78, coat=0.02)
    m_stain = mat_ceramic("trash_meat_smudge", "#a8524c", rough=0.68, coat=0.08)
    m_wrap = mat_liquid("trash_plastic_wrap", "#dce6ec", trans=0.82, rough=0.14)

    # Shallow ribbed charcoal foam supermarket tray (58 x 48 x 11 mm, open top!)
    _link(_rounded_box("beef_trash_base", (0.056, 0.046, 0.0032), (0, 0, 0.0016), 0.0014), parent, m_foam)
    for tag, dims, pos in (
        ("n", (0.058, 0.0036, 0.0105), (0, 0.0222, 0.0055)),
        ("s", (0.058, 0.0036, 0.0105), (0, -0.0222, 0.0055)),
        ("e", (0.0036, 0.045, 0.0105), (0.0272, 0, 0.0055)),
        ("w", (0.0036, 0.045, 0.0105), (-0.0272, 0, 0.0055)),
    ):
        _link(_rounded_box(f"beef_trash_{tag}", dims, pos, 0.0014), parent, m_foam)

    # Crooked crumpled absorbent white butcher-paper soaker pad inside + subtle pale pinkish meat smudge
    _link(_crinkled_sheet_mesh("beef_trash_pad", 0.044, 0.034, 0.0020, 3, (-0.001, 0.001, 0.0058), (0.02, -0.02, 0.14)), parent, m_paper)
    _link(_ellipsoid("beef_trash_smudge", (0.012, 0.008, 0.0005), (-0.003, 0.002, 0.0072), (0.0, 0.0, 0.4), segs=16), parent, m_stain)
    # Peeled-back crinkled clear plastic film corner hanging over one rim edge (instant "opened meat pack" trash cue!)
    _link(_crinkled_sheet_mesh("beef_trash_film", 0.032, 0.024, 0.0032, 7, (0.013, -0.009, 0.0115), (0.28, 0.22, -0.45)), parent, m_wrap)


def build_noodle_wrapper(parent: bpy.types.Object) -> None:
    """Unmistakable EMPTY torn kraft-paper & crimson Vietnamese rice-noodle package wrapper with crinkled inner pouch & 1 stray dry noodle."""
    m_kraft = mat_ceramic("trash_noodle_kraft", "#cfa974", rough=0.80, coat=0.02)
    m_red = mat_ceramic("trash_noodle_redband", "#ad2218", rough=0.68, coat=0.05)
    m_gold = mat_ceramic("trash_noodle_gold", "#deb352", rough=0.58, coat=0.10)
    m_pouch = mat_liquid("trash_noodle_film", "#e8eef2", trans=0.76, rough=0.18)
    m_noodle = _mat_rice_noodle()

    # Flattened/slightly crushed open kraft cardboard rice-noodle carton sleeve (56 x 45 x 12 mm)
    _link(_rounded_box("noodle_wrap_bot", (0.054, 0.044, 0.0030), (0, 0, 0.0015), 0.0010), parent, m_kraft)
    for tag, dims, pos in (
        ("n", (0.054, 0.0026, 0.0105), (0, 0.0212, 0.0058)),
        ("s", (0.054, 0.0026, 0.0105), (0, -0.0212, 0.0058)),
        ("w", (0.0026, 0.043, 0.0105), (-0.0260, 0, 0.0058)),
    ):
        _link(_rounded_box(f"noodle_wrap_{tag}", dims, pos, 0.0008), parent, m_kraft)
    # Torn open top lid crinkled & bent back slightly + red & gold Vietnamese package print stripes
    _link(_crinkled_sheet_mesh("noodle_wrap_lid", 0.040, 0.042, 0.0024, 11, (-0.007, 0.0, 0.0118), (0.04, -0.18, 0.05)), parent, m_kraft)
    _link(_rounded_box("noodle_wrap_stripe_r", (0.030, 0.010, 0.0012), (-0.007, 0.0, 0.0138), 0.0004), parent, m_red)
    _link(_rounded_box("noodle_wrap_stripe_g", (0.026, 0.003, 0.0012), (-0.007, 0.0085, 0.0136), 0.0004), parent, m_gold)
    # Crumpled empty clear plastic inner noodle bag sticking out the torn open +x end + 1 stray dry noodle!
    _link(_crinkled_sheet_mesh("noodle_wrap_bag", 0.034, 0.032, 0.0038, 19, (0.014, 0.002, 0.0092), (-0.12, 0.25, 0.35)), parent, m_pouch)
    _link(_curved_ribbon("noodle_wrap_stray", [(0.006, -0.012, 0.0046), (0.015, -0.006, 0.0052), (0.023, -0.009, 0.0048)], width=0.0024, thick=0.0009), parent, m_noodle)


# ---------------------------------------------------------------------------
# Flagship Near-Transfer Chicken Noodle Soup Sculpted PBR Assets
# ---------------------------------------------------------------------------


def mat_chicken_broth(spicy: bool = False) -> bpy.types.Material:
    """Rich shimmering golden chicken bone broth (shifts to vibrant chili-oil red-orange when chili is poured in!)."""
    name = "chk_broth_spicy" if spicy else "chk_broth_golden"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat, nt, bsdf = _new_bsdf(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 140.0
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 70.0
    noise.inputs["Detail"].default_value = 5.0
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    if spicy:
        mix.inputs["A"].default_value = _rgba("#a31a08")  # chili-oil infused spicy soup broth
        mix.inputs["B"].default_value = _rgba("#d63c12")  # chili oil droplets shimmer
    else:
        mix.inputs["A"].default_value = _rgba("#b06d10")  # rich simmered golden chicken broth
        mix.inputs["B"].default_value = _rgba("#de9e24")  # warm golden shimmer highlights
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.04
    bmp.inputs["Distance"].default_value = 0.0005
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(vor.outputs["Distance"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    _set_input(bsdf, "Roughness", 0.09)
    _set_input(bsdf, "Coat Weight", 0.42)
    _set_input(bsdf, "Coat Roughness", 0.06)
    _set_input(bsdf, "IOR", 1.34)
    _set_input(bsdf, "Transmission Weight", 0.08)
    _set_input(bsdf, "Subsurface Weight", 0.14)
    return mat


def build_chicken_soup_bowl_v2(parent: bpy.types.Object) -> None:
    """Generous 108 mm speckled stoneware chicken noodle soup bowl with curly golden egg noodles,
    diced roast chicken, carrot coins, celery, dynamic golden/spicy broth & dynamic parsley/oyster crackers."""
    m_stone = mat_ceramic("chk_bowl_stoneware", "#f2ece0", speckle_hex="#8a6c4e", rough=0.14, coat=0.88)
    m_rim = mat_ceramic("chk_bowl_terracotta", "#8f4a28", rough=0.18, coat=0.82)
    m_egg = mat_ceramic("chk_egg_noodle", "#f2d272", rough=0.22, coat=0.52)
    m_chk = mat_ceramic("chk_roast_chicken", "#ead7b8", speckle_hex="#b58d5e", rough=0.42, coat=0.25)
    m_car = mat_ceramic("chk_carrot_coin", "#e86314", rough=0.28, coat=0.45)
    m_cel = mat_ceramic("chk_celery_slice", "#7ab84a", rough=0.26, coat=0.45)
    m_pars = mat_ceramic("chk_parsley", "#237828", rough=0.46, coat=0.15)
    m_crk = mat_ceramic("chk_oyster_cracker", "#deb264", speckle_hex="#b07c34", rough=0.68, coat=0.05)

    prof = [
        (0.0005, 0.001),
        (0.024, 0.001),
        (0.027, 0.008),
        (0.034, 0.024),
        (0.046, 0.041),
        (0.054, 0.056),
        (0.055, 0.059),
        (0.0515, 0.059),
        (0.0498, 0.054),
        (0.042, 0.040),
        (0.030, 0.023),
        (0.020, 0.012),
        (0.0005, 0.011),
    ]
    _link(_lathe_mesh("chk_soup_bowl_body", prof, segs=52), parent, m_stone)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.0535, minor_radius=0.0014, major_segments=52, minor_segments=10, location=(0, 0, 0.0582))
    _link(bpy.context.object, parent, m_rim)

    # 24 wavy golden egg-noodle ribbons swirling organically across the bowl
    for i in range(24):
        a0 = i * 0.72 + 0.2 * math.sin(i * 1.6)
        r_mid = 0.009 + 0.026 * ((i * 7 % 11) / 10.0)
        z_base = 0.0365 + 0.0062 * ((i * 5 % 9) / 8.0)
        pts = []
        for s in range(14):
            u = (s / 13.0) - 0.5
            ang = a0 + u * 1.4
            rr = max(0.003, min(0.039, r_mid + 0.007 * math.sin(u * 5.8 + i)))
            zz = z_base + 0.0022 * math.cos(u * 4.5 + i * 0.7)
            pts.append((rr * math.cos(ang), rr * math.sin(ang), zz))
        _link(_curved_ribbon(f"chk_noodle_{i}", pts, width=0.0036, thick=0.0013), parent, m_egg)

    # 7 tender diced roast chicken cubes
    for i, (cx, cy, cz, ca) in enumerate((
        (-0.014, 0.014, 0.0418, 0.4), (0.015, 0.012, 0.0420, -0.6), (0.004, -0.016, 0.0416, 1.1),
        (-0.018, -0.009, 0.0415, -0.9), (0.020, -0.008, 0.0418, 0.7), (-0.002, 0.005, 0.0424, 0.2), (0.009, 0.022, 0.0414, -1.2),
    )):
        o = _rounded_box(f"chk_cube_{i}", (0.0115, 0.0092, 0.0062), (cx, cy, cz), 0.0020)
        o.rotation_euler = (0.12, -0.10, ca)
        _link(o, parent, m_chk)

    # 7 bright orange sliced carrot coins & 5 crisp green celery slices
    for i, (kx, ky, kz) in enumerate((
        (-0.022, 0.005, 0.0428), (-0.006, 0.021, 0.0430), (0.012, 0.018, 0.0426),
        (0.024, 0.001, 0.0428), (0.013, -0.017, 0.0425), (-0.010, -0.019, 0.0428), (0.003, -0.004, 0.0432),
    )):
        _link(_cyl(f"chk_carrot_{i}", 0.0054, 0.0024, (kx, ky, kz), (0.12 * ((i % 3) - 1), -0.10, i * 0.7), segs=18), parent, m_car)
    for i, (gx, gy, ga) in enumerate(((-0.014, -0.003, 0.5), (0.010, 0.005, -0.8), (-0.001, -0.014, 1.4), (0.019, -0.012, -0.3), (-0.015, 0.017, 2.0))):
        cpts = [(gx + 0.005 * math.cos(ga + u), gy + 0.005 * math.sin(ga + u), 0.0430) for u in (-0.7, 0.0, 0.7)]
        _link(_curved_ribbon(f"chk_celery_{i}", cpts, width=0.0034, thick=0.0020), parent, m_cel)

    # Dynamically-added fresh chopped parsley & golden oyster crackers (`soup_dyn_top_*`, hidden until poured in!)
    for i, (px, py, pa) in enumerate((
        (-0.016, 0.008, 0.3), (0.011, 0.013, -0.7), (0.016, -0.009, 1.2), (-0.012, -0.013, 2.1),
        (0.001, 0.002, 0.8), (-0.003, 0.016, -1.2), (0.006, -0.018, 1.6), (-0.022, -0.004, -0.4),
    )):
        p_obj = _cilantro_leaf_mesh(f"soup_dyn_top_pars_{i}", 0.0054, (px, py, 0.0454 + 0.0003 * (i % 3)), (0.06, -0.06, pa))
        _link(p_obj, parent, m_pars)
        p_obj.hide_render = True
        p_obj.hide_viewport = True
    for i, (ox, oy, oa) in enumerate(((-0.008, 0.009, 0.4), (0.013, 0.002, -0.6), (-0.003, -0.010, 1.1), (0.005, 0.015, -1.3), (-0.017, -0.009, 0.8))):
        k_obj = _cyl(f"soup_dyn_top_crk_{i}", 0.0058, 0.0036, (ox, oy, 0.0450), (0.08, -0.08, oa), segs=6)
        _link(k_obj, parent, m_crk)
        k_obj.hide_render = True
        k_obj.hide_viewport = True

    # Dynamic rising golden / spicy chicken broth meniscus!
    m_broth = mat_chicken_broth(spicy=False)
    base_b = _cyl("chk_base_broth_sheen", 0.034, 0.002, (0, 0, 0.028), segs=40)
    _link(base_b, parent, m_broth)
    men = _cyl("chicken_dynamic_broth", 0.0438, 0.0025, (0, 0, 0.030), segs=48)
    _link(men, parent, m_broth)
    men.hide_render = True
    men.hide_viewport = True


def build_broth_saucepan(parent: bpy.types.Object) -> None:
    """Gleaming brushed stainless-steel hot chicken broth saucepan with copper base ring, lid & long handle."""
    m_st = mat_metal("chk_pan_steel", "#d0d7de", rough=0.18)
    m_cop = mat_metal("chk_pan_copper", "#c77e48", rough=0.19)
    m_dark = mat_wood("chk_pan_handle", "#2e241e", "#1c1410", scale=12.0, rough=0.38)
    m_broth = mat_chicken_broth(spicy=False)
    prof = [
        (0.0005, 0.001),
        (0.031, 0.001),
        (0.034, 0.010),
        (0.034, 0.056),
        (0.037, 0.062),
        (0.0325, 0.062),
        (0.031, 0.055),
        (0.030, 0.010),
        (0.0005, 0.009),
    ]
    _link(_lathe_mesh("chk_pan_body", prof, segs=44), parent, m_st)
    _link(_cyl("chk_pan_cop_base", 0.0338, 0.009, (0, 0, 0.0055), segs=44), parent, m_cop)
    _link(_cyl("chk_pan_broth", 0.0308, 0.0025, (0, 0, 0.046), segs=36), parent, m_broth)
    # Pouring lip on +x + riveted long handle on -x
    _link(_rounded_box("chk_pan_spout", (0.014, 0.011, 0.008), (0.036, 0.0, 0.058), 0.002), parent, m_st)
    _link(_rounded_box("chk_pan_neck", (0.018, 0.009, 0.006), (-0.041, 0.0, 0.050), 0.0018), parent, m_st)
    _link(_rounded_box("chk_pan_grip", (0.038, 0.011, 0.0085), (-0.066, 0.0, 0.053), 0.003), parent, m_dark)


def build_soup_topping_dish(parent: bpy.types.Object) -> None:
    """Open white ceramic dish brimming with golden hexagonal oyster crackers & fresh chopped parsley (empties when poured!)."""
    m_dish = mat_ceramic("chk_top_dish_white", "#f4f0e7", rough=0.11, coat=0.92)
    m_rim = mat_ceramic("chk_bowl_terracotta", "#8f4a28", rough=0.18, coat=0.82)
    m_pars = mat_ceramic("chk_parsley", "#237828", rough=0.46, coat=0.15)
    m_crk = mat_ceramic("chk_oyster_cracker", "#deb264", speckle_hex="#b07c34", rough=0.68, coat=0.05)

    _link(_rounded_box("soup_top_base", (0.058, 0.054, 0.0045), (0, 0, 0.00225), 0.0018), parent, m_dish)
    for tag, dims, pos in (
        ("n", (0.062, 0.0042, 0.0115), (0, 0.0268, 0.0062)),
        ("s", (0.062, 0.0042, 0.0115), (0, -0.0268, 0.0062)),
        ("e", (0.0042, 0.054, 0.0115), (0.0289, 0, 0.0062)),
        ("w", (0.0042, 0.054, 0.0115), (-0.0289, 0, 0.0062)),
    ):
        _link(_rounded_box(f"soup_top_{tag}", dims, pos, 0.0016), parent, m_dish)
    for tag, dims, pos in (
        ("rn", (0.0625, 0.0020, 0.0016), (0, 0.0272, 0.0120)),
        ("rs", (0.0625, 0.0020, 0.0016), (0, -0.0272, 0.0120)),
        ("re", (0.0020, 0.0550, 0.0016), (0.0293, 0, 0.0120)),
        ("rw", (0.0020, 0.0550, 0.0016), (-0.0293, 0, 0.0120)),
    ):
        _link(_rounded_box(f"soup_top_{tag}", dims, pos, 0.0005), parent, m_rim)

    # Full mound (`soup_top_full_*`): 9 golden oyster crackers + 10 fresh chopped parsley leaves
    for i, (cx, cy, cz, ca) in enumerate((
        (-0.012, 0.010, 0.0085, 0.3), (0.011, 0.009, 0.0085, -0.5), (-0.011, -0.010, 0.0085, 0.8),
        (0.012, -0.009, 0.0085, -1.1), (0.000, 0.000, 0.0095, 0.2), (-0.005, 0.004, 0.0138, 0.6),
        (0.007, -0.002, 0.0135, -0.7), (-0.003, -0.008, 0.0132, 1.3), (0.001, 0.010, 0.0134, -0.2),
    )):
        _link(_cyl(f"soup_top_full_crk_{i}", 0.0064, 0.0042, (cx, cy, cz), (0.22 * ((i % 3) - 1), -0.18, ca), segs=6), parent, m_crk)
    for i, (px, py, pz, pa) in enumerate((
        (-0.014, 0.002, 0.0145, 0.4), (0.014, 0.004, 0.0148, -0.8), (0.002, -0.013, 0.0142, 1.4),
        (-0.002, 0.014, 0.0150, -1.1), (0.000, 0.001, 0.0172, 0.7), (-0.008, -0.005, 0.0160, 2.0),
        (0.009, 0.008, 0.0158, -0.4), (0.007, -0.008, 0.0155, 1.1),
    )):
        _link(_cilantro_leaf_mesh(f"soup_top_full_pars_{i}", 0.0062, (px, py, pz), (0.16, -0.12, pa)), parent, m_pars)

    # Leftover empty dish scraps (`soup_top_left_*`, hidden until poured!)
    for li, (lx, ly) in enumerate(((-0.009, 0.007), (0.010, -0.008))):
        c_l = _ellipsoid(f"soup_top_left_crk_{li}", (0.0026, 0.0022, 0.0014), (lx, ly, 0.0054), (0, 0, li), segs=8)
        _link(c_l, parent, m_crk)
        c_l.hide_render = True
        c_l.hide_viewport = True
    p_l = _cilantro_leaf_mesh("soup_top_left_pars_0", 0.0042, (0.004, 0.006, 0.0054), (0.05, -0.05, 0.7))
    _link(p_l, parent, m_pars)
    p_l.hide_render = True
    p_l.hide_viewport = True


def build_soup_sauce_dish(parent: bpy.types.Object) -> None:
    """Clean white porcelain dipping dish with terracotta rim & dynamic glossy chili-oil puddle."""
    m_porc = mat_ceramic("chk_sauce_dish_white", "#f8f6f0", rough=0.09, coat=0.95)
    m_rim = mat_ceramic("chk_bowl_terracotta", "#8f4a28", rough=0.18, coat=0.82)
    prof = [
        (0.0005, 0.001), (0.024, 0.001), (0.034, 0.012), (0.036, 0.025),
        (0.032, 0.025), (0.029, 0.011), (0.020, 0.006), (0.0005, 0.006),
    ]
    _link(_lathe_mesh("soup_sdish_body", prof, segs=40), parent, m_porc)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.0355, minor_radius=0.0009, major_segments=40, minor_segments=8, location=(0, 0, 0.0242))
    _link(bpy.context.object, parent, m_rim)
    pool = _ellipsoid("soup_dish_dynamic_chili", (0.0265, 0.0265, 0.0038), (0, 0, 0.010), segs=36)
    _link(pool, parent, _mat_sriracha_sauce())
    pool.hide_render = True
    pool.hide_viewport = True


def build_soup_used_prep_bowl(parent: bpy.types.Object, idx: int) -> None:
    """Used brushed stainless-steel kitchen prep bowl with tiny leftover carrot/celery peelings inside (clearly used cooking clutter!)."""
    m_st = mat_metal("chk_used_prep_steel", "#a6b0ba", rough=0.32)
    m_car = mat_ceramic("chk_carrot_coin", "#e86314", rough=0.35, coat=0.30)
    m_cel = mat_ceramic("chk_celery_slice", "#7ab84a", rough=0.38, coat=0.25)
    prof = [
        (0.0005, 0.001), (0.018, 0.001), (0.025, 0.010), (0.027, 0.024),
        (0.0245, 0.024), (0.022, 0.010), (0.016, 0.004), (0.0005, 0.004),
    ]
    _link(_lathe_mesh(f"soup_prep_bowl_{idx}", prof, segs=36), parent, m_st)
    # 2 tiny curled leftover peel scraps sitting on the bottom of the empty metal bowl
    if idx == 1:
        _link(_curved_ribbon("prep1_peel_a", [(-0.010, -0.005, 0.0055), (-0.002, 0.003, 0.0068), (0.009, 0.006, 0.0058)], width=0.0038, thick=0.0010), parent, m_car)
        _link(_curved_ribbon("prep1_peel_b", [(0.002, -0.011, 0.0055), (0.008, -0.004, 0.0064), (0.012, 0.002, 0.0056)], width=0.0030, thick=0.0009), parent, m_car)
    else:
        _link(_curved_ribbon("prep2_peel_a", [(-0.011, 0.004, 0.0055), (0.000, -0.003, 0.0068), (0.010, -0.008, 0.0058)], width=0.0042, thick=0.0012), parent, m_cel)
        _link(_curved_ribbon("prep2_peel_b", [(-0.006, -0.010, 0.0055), (0.003, -0.006, 0.0062), (0.009, 0.004, 0.0056)], width=0.0032, thick=0.0010), parent, m_cel)


def build_soup_linen_mat(parent: bpy.types.Object) -> None:
    """Warm textured natural oatmeal-linen dining placemat with subtle stitched border."""
    m_lin = mat_ceramic("chk_linen_mat", "#e3dac8", speckle_hex="#b5a58d", rough=0.82, coat=0.02)
    m_st = mat_ceramic("chk_linen_stitch", "#9e886c", rough=0.78, coat=0.02)
    _link(_rounded_box("soup_mat_body", (0.296, 0.142, 0.0030), (0, 0, 0.0015), 0.0012), parent, m_lin)
    for tag, dims, pos in (
        ("n", (0.278, 0.0018, 0.0033), (0, 0.062, 0.00165)),
        ("s", (0.278, 0.0018, 0.0033), (0, -0.062, 0.00165)),
        ("e", (0.0018, 0.125, 0.0033), (0.138, 0, 0.00165)),
        ("w", (0.0018, 0.125, 0.0033), (-0.138, 0, 0.00165)),
    ):
        _link(_rounded_box(f"soup_mat_hem_{tag}", dims, pos, 0.0004), parent, m_st)


def build_soup_cooktop(parent: bpy.types.Object) -> None:
    """Sleek dark-glass induction cooktop with glowing orange ring."""
    m_glass = mat_ceramic("chk_cooktop_glass", "#171a20", rough=0.11, coat=0.92)
    m_ring = mat_emissive("chk_cooktop_glow", "#ff5e14", strength=2.8)
    _link(_rounded_box("soup_cooktop_base", (0.124, 0.124, 0.008), (0, 0, 0.004), 0.002), parent, m_glass)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.041, minor_radius=0.0016, major_segments=40, minor_segments=8, location=(0, 0, 0.0084))
    _link(bpy.context.object, parent, m_ring)
