"""Photorealistic Blender 4.3 Cycles Studio Renderer for Benchmark v4 ('Living With You').

Reads exact MuJoCo v4 scenes and lossless `trajectory.npz` rollouts, preserves 100% of the
physical Franka Panda kinematics, Rocketbox skinned human avatar(s) with hair cards, and
gravity-driven poured particles, while upgrading every household prop to bespoke sculpted
Blender 4.3 PBR geometry (via `cycles_assets.py`) under AgX + OIDN architectural daylight.

Run via pinned Blender 4.3 runtime:
  uv run --no-project --python 3.11 --with bpy==4.3.0 --with 'numpy<2' \\
    --with mujoco==4.0.1 --with pillow --with imageio-ffmpeg \\
    python -m visual_prefs.v4.cycles_studio --mode hero --tasks ep_bento_lunch
"""

from __future__ import annotations

import argparse
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import bpy
import imageio_ffmpeg
import mujoco
import numpy as np
from mathutils import Matrix, Vector
from PIL import Image, ImageDraw

from visual_prefs.assets import avatar_blend
from visual_prefs.cycles import Hair, apply_uv, geometry, mesh, pose, principled
from visual_prefs.v4.cycles_assets import (
    build_photoreal_prop,
    mat_ceramic,
    mat_chicken_broth,
    mat_liquid,
    mat_pho_broth,
    mat_wood,
)

ROOT = Path(__file__).resolve().parents[2]
V4_ROOT = ROOT / "runs/bench-v4"
CYCLES_DIR = V4_ROOT / "report/cycles"


def _build_v4_sim(task_id: str, layout: int = 0):
    from visual_prefs.v4 import (
        ep_bento_lunch as bl,
        ep_carryon_pack as cp,
        ep_chicken_soup as cs,
        ep_dinner_resume as dr,
        ep_flower_arrange as fa,
        ep_game_night as gn,
        ep_host_prep as hp,
        ep_laundry_fold as lf,
        ep_morning_coffee as mc,
        ep_pho_noodle as pn,
        ep_plant_care as pc,
        ep_waffle_brunch as wb,
        dairy_teaching as dt,
        soup_teaching as st,
    )

    builders = {
        "ep_chicken_soup": cs.build_chicken_soup_env,
        "ep_dinner_resume": dr.build_dinner_resume_env,
        "ep_morning_coffee": mc.build_morning_coffee_env,
        "ep_carryon_pack": cp.build_carryon_pack_env,
        "ep_host_prep": hp.build_host_prep_env,
        "ep_flower_arrange": fa.build_flower_arrange_env,
        "ep_bento_lunch": bl.build_bento_lunch_env,
        "ep_plant_care": pc.build_plant_care_env,
        "ep_laundry_fold": lf.build_laundry_fold_env,
        "ep_game_night": gn.build_game_night_env,
        "ep_pho_noodle": pn.build_pho_noodle_env,
        "ep_waffle_brunch": wb.build_waffle_brunch_env,
        "dairy_coffee": dt.build_dairy_coffee_env,
        "dairy_snack": dt.build_dairy_snack_env,
        "dairy_yogurt": dt.build_dairy_yogurt_env,
        "soup_teaching": st.build_soup_teaching_env,
    }
    if task_id.startswith("corl_target:"):
        from visual_prefs.v4.corl_suite import build_corl_target_env
        return build_corl_target_env(task_id.split(":", 1)[1], layout)
    if task_id.startswith("corl_teach:"):
        from visual_prefs.v4.corl_suite import build_corl_teach_env
        _, sid, vi = task_id.split(":")
        return build_corl_teach_env(sid, int(vi))
    return builders[task_id](layout)


class PhotorealCyclesStudio:
    """Blender 4.3 Cycles renderer locked to a MuJoCo v4 `ContinuousTable` with sculpted PBR props."""

    def __init__(
        self,
        sim: Any,
        *,
        camera_name: str = "agent",
        size: tuple[int, int] = (960, 640),
        samples: int = 40,
        threads: int = min(40, os.cpu_count() or 8),
        temp_dir: Path,
        hero_angle: bool = False,
    ) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.sim = sim
        self.m = sim.m
        self.d = sim.d
        self.source = sim.scene
        self.scene = bpy.context.scene
        self.scene.render.engine = "CYCLES"
        self.scene.cycles.samples = samples
        self.scene.cycles.use_denoising = True
        self.scene.cycles.use_adaptive_sampling = True
        self.scene.cycles.adaptive_threshold = 0.025
        self.scene.cycles.max_bounces = 6
        self.scene.cycles.diffuse_bounces = 3
        self.scene.cycles.glossy_bounces = 4
        self.scene.cycles.transmission_bounces = 6
        self.scene.render.threads_mode = "FIXED"
        self.scene.render.threads = threads
        self.scene.render.resolution_x, self.scene.render.resolution_y = size
        self.scene.render.resolution_percentage = 100
        self.scene.render.use_persistent_data = True
        self.scene.view_settings.view_transform = "AgX"
        self.scene.view_settings.look = "AgX - Medium High Contrast"
        self.scene.view_settings.exposure = 0.15

        self.mjscene = mujoco.MjvScene(self.m, maxgeom=10000)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3] = 0
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.cam.fixedcamid = self.m.camera(camera_name).id

        bpy.ops.object.camera_add()
        self.camera = bpy.context.object
        self.scene.camera = self.camera
        self.camera.data.sensor_fit = "VERTICAL"
        self.camera.data.sensor_height = 24.0
        self.hero_angle = hero_angle
        if hero_angle:
            # Editorial close-up tabletop studio angle with subtle cinematic depth-of-field
            self.camera.data.lens = 39.5
            self.camera.data.dof.use_dof = True
            self.camera.data.dof.focus_distance = 0.92
            self.camera.data.dof.aperture_fstop = 4.8
        else:
            fov = math.radians(self.m.cam_fovy[self.cam.fixedcamid])
            self.camera.data.lens = 12.0 / math.tan(fov / 2.0)
        self.camera.data.clip_start = 0.01

        # Extract MuJoCo textures for room & avatar
        texture_paths: dict[str, Path] = {}
        for tex in self.source.asset.findall("texture"):
            filename = tex.get("file")
            if filename in self.source.files:
                p = temp_dir / Path(filename).name
                p.write_bytes(self.source.files[filename])
                texture_paths[tex.get("name")] = p

        # 1. Build photorealistic sculpted Blender hierarchies for all replaceable MuJoCo prop bodies!
        self.replaced_bodies: dict[int, bpy.types.Object] = {}
        for bid in range(self.m.nbody):
            bname = self.m.body(bid).name
            if not bname or bname == "world":
                continue
            empty = bpy.data.objects.new(f"prop_{bname}", None)
            bpy.context.collection.objects.link(empty)
            if build_photoreal_prop(bname, empty):
                self.replaced_bodies[bid] = empty
            else:
                bpy.data.objects.remove(empty, do_unlink=True)

        self.room_style = getattr(sim, "room_style", None)
        if self.room_style:
            from visual_prefs.v4.cycles_assets import _rounded_box, mat_glass, mat_metal
            from visual_prefs.v4.cycles_rooms import build_architectural_room, get_room_camera

            build_architectural_room(
                self.room_style,
                {
                    "rbox": _rounded_box,
                    "mat_ceramic": mat_ceramic,
                    "mat_metal": mat_metal,
                    "mat_glass": mat_glass,
                    "mat_wood": mat_wood,
                },
            )
            if hero_angle:
                _cp, _la, _lens = get_room_camera(self.room_style)
                self.camera.data.lens = _lens
                self.camera.data.dof.focus_distance = float((_la - _cp).length)
                self.camera.data.dof.aperture_fstop = 7.1

        # 2. Import remaining MuJoCo geoms (Franka Panda meshes, table/room, poured particles, unreplaced props)
        mats: dict[Any, bpy.types.Material] = {}
        self.objects: dict[int, bpy.types.Object] = {}
        for i in range(self.m.ngeom):
            if self.m.geom_group[i] == 3:
                continue
            bid = int(self.m.geom_bodyid[i])
            if bid in self.replaced_bodies:
                continue  # Replaced by sculpted photoreal Blender asset!
            bname_pre = self.m.body(bid).name
            if self.room_style and bname_pre in ("world", "avatar_chair"):
                continue  # Replaced by full-scale architectural Cycles room!
            matid = int(self.m.geom_matid[i])
            color = self.m.geom_rgba[i]
            if matid >= 0 and np.array_equal(color, (0.5, 0.5, 0.5, 1.0)):
                color = self.m.mat_rgba[matid]
            if color[3] <= 0:
                continue
            bname = self.m.body(bid).name
            mname = self.m.mat(matid).name if matid >= 0 else "surface"

            # Upgrade key materials (poured droplets, tabletop wood, Panda robot casing!)
            if bname.startswith("ptcl_"):
                if "watering" in bname:
                    mat = mat_liquid("ptcl_water_bead", "#68c7ff", trans=0.86, rough=0.02)
                elif "broth_kettle" in bname:
                    # Warm golden-amber steaming Vietnamese pho broth stream!
                    mat = mat_liquid("ptcl_pho_broth", "#c9831e", trans=0.45, rough=0.03)
                elif "sriracha" in bname:
                    # Glossy bright crimson Sriracha hot sauce drops!
                    mat = mat_ceramic("ptcl_sriracha_drop", "#d61e14", rough=0.10, coat=0.92)
                elif "kettle" in bname:
                    # Crystal-clear transparent hot water (NO toy blue bubbles!)
                    mat = mat_liquid("ptcl_hot_water_clear", "#f2faff", trans=0.96, rough=0.01)
                elif "chemex" in bname:
                    # Rich dark brewed pour-over coffee streaming into the empty stoneware mug!
                    mat = mat_ceramic("ptcl_brewed_coffee", "#1c0903", rough=0.06, coat=0.92)
                elif "catch_cup" in bname:
                    mat = mat_wood("ptcl_coffee_ground", "#261207", "#120702", scale=120.0, rough=0.95, bump=0.45)
                elif "sauce" in bname:
                    mat = mat_liquid("ptcl_soy_drop", "#240e04", trans=0.22, rough=0.03)
                elif "creamer" in bname:
                    mat = mat_liquid("ptcl_cream_drop", "#fff4d6", trans=0.10, rough=0.08)
                elif "chili" in bname:
                    mat = mat_ceramic("ptcl_chili_flake", "#cf2115", rough=0.32, coat=0.65)
                else:
                    mat = mat_wood("ptcl_soil_pebble", "#472d18", "#2b1a0c", scale=80.0, rough=0.92, bump=0.4)
            elif mname == "grain":
                # Use the real photographic walnut wood texture from MuJoCo with satin Cycles bump & sheen!
                material = self.source.asset.find(f"material[@name='{mname}']")
                tex = texture_paths.get(material.get("texture")) if material is not None else None
                mat = principled("photographic_walnut_table", (1.0, 1.0, 1.0, 1.0), rough=0.34, metal=0.0, texture=tex, wood=True)
            else:
                k = (mname, tuple(float(c) for c in color))
                if k not in mats:
                    material = self.source.asset.find(f"material[@name='{mname}']")
                    tex = texture_paths.get(material.get("texture")) if material is not None else None
                    metal = 0.65 if mname in ("metal", "silver") else 0.0
                    rough = 0.24 if mname in ("white", "off_white", "panda_white") else (0.34 if matid >= 0 else 0.45)
                    if matid >= 0:
                        if self.m.mat_metallic[matid] >= 0:
                            metal = float(self.m.mat_metallic[matid])
                        if self.m.mat_roughness[matid] >= 0:
                            rough = float(self.m.mat_roughness[matid])
                    mats[k] = principled(mname, color, rough, metal, tex, wood=False)
                mat = mats[k]

            obj = geometry(self.m, i)
            obj.name = f"{i:03d}_{bname}"
            obj.data.materials.append(mat)
            self.objects[i] = obj

        # 3. Real Rocketbox skinned human avatar(s) + original alpha hair cards from avatar.blend!
        self.skins: list[bpy.types.Object] = []
        self.hair: list[Any] = []
        if self.m.nskin > 0:
            rig = np.load(ROOT / "visual_prefs/data/human/avatar.npz")
            with bpy.data.libraries.load(str(avatar_blend()), link=False) as (src, out):
                out.objects = [n for n in src.objects if n == "Bip01" or n.startswith("m002_hipoly")]
            arm = next(o for o in out.objects if o.type == "ARMATURE")
            hair_source = next(o for o in out.objects if o.type == "MESH")
            pelvis = list(rig["bone_names"]).index("Bip01 Pelvis")
            root_offset = (
                np.array(arm.matrix_world @ arm.data.bones["Bip01 Pelvis"].head_local)
                - rig["rest_world"][pelvis, :3, 3]
            )
            alpha_image = next(
                im for im in bpy.data.images if im.name.startswith("m002_opacity") and im.packed_file
            )
            hair_tex = temp_dir / "hair.tga"
            hair_tex.write_bytes(alpha_image.packed_file.data)
            for i in range(self.m.nskin):
                a, n = self.m.skin_faceadr[i], self.m.skin_facenum[i]
                faces = self.m.skin_face[a : a + n][rig["material"] != 2]
                sname = self.m.skin(i).name
                if self.m.body(f"{sname}_joint_0").id >= 0:
                    self.hair.append(Hair(self.m, sname, rig, hair_source, hair_tex, root_offset))
                nvert = self.m.skin_vertnum[i]
                obj = mesh(sname, np.zeros((nvert, 3)), faces)
                obj.data.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
                u = self.m.skin_texcoord[self.m.skin_texcoordadr[i] : self.m.skin_texcoordadr[i] + nvert].copy()
                u[:, 1] = 1 - u[:, 1]
                apply_uv(obj, u[faces])
                obj.data.materials.append(
                    principled("Rocketbox_skin_cloth", (1, 1, 1, 1), 0.62, texture=texture_paths["avatar_albedo"])
                )
                self.skins.append(obj)

        # 4. Warm architectural daylight & culinary studio three-point lighting!
        # Enclosed full-scale architectural rooms get strong 3-bounce wall GI, so dial exposure
        # & fill down ~0.65 EV for crisp VLM-readable contrast (zero blown-out whites, natural daylight).
        if self.room_style:
            self.scene.view_settings.look = "AgX - Medium High Contrast"
            self.scene.view_settings.exposure = -0.65
        self.scene.world = bpy.data.worlds.new("StudioDaylight")
        self.scene.world.use_nodes = True
        sky = self.scene.world.node_tree.nodes.get("Background")
        sky.inputs["Color"].default_value = (0.76, 0.85, 1.0, 1.0)
        sky.inputs["Strength"].default_value = 0.06 if self.room_style else 0.28
        light_specs = (
            (
                ("WindowKey", (-1.35, -0.85, 2.35), 62, 1.15, (1.0, 0.93, 0.82)),
                ("CoolFill", (1.65, -0.35, 2.15), 14, 1.60, (0.82, 0.91, 1.0)),
                ("WarmRim", (0.25, 0.92, 2.05), 14, 0.75, (1.0, 0.89, 0.74)),
            )
            if self.room_style
            else (
                ("WindowKey", (-1.35, -0.85, 2.35), 115, 1.15, (1.0, 0.92, 0.80)),
                ("CoolFill", (1.65, -0.35, 2.15), 48, 1.60, (0.82, 0.91, 1.0)),
                ("WarmRim", (0.25, 0.92, 2.05), 38, 0.75, (1.0, 0.88, 0.72)),
            )
        )
        for lname, loc, power, lsize, tint in light_specs:
            bpy.ops.object.light_add(type="AREA", location=loc)
            lt = bpy.context.object
            lt.name = lname
            lt.data.energy = power
            lt.data.shape = "DISK"
            lt.data.size = lsize
            lt.data.color = tint
            lt.rotation_euler = (Vector((0.0, 0.04, 0.78)) - lt.location).to_track_quat("-Z", "Y").to_euler()

    def update_pose(self) -> None:
        m, d = self.m, self.d
        mujoco.mj_forward(m, d)
        mujoco.mjv_updateScene(m, d, self.opt, None, self.cam, mujoco.mjtCatBit.mjCAT_ALL, self.mjscene)

        # Update replaced sculpted prop bodies
        for bid, empty in self.replaced_bodies.items():
            empty.matrix_world = pose(d.xpos[bid], d.xmat[bid])

        # Update standard MuJoCo geoms (Panda robot links, particles, etc.)
        mug_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "coffee_mug")
        mug_pos = d.xpos[mug_bid].copy() if mug_bid >= 0 else None
        pho_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pho_bowl")
        pho_pos = d.xpos[pho_bid].copy() if pho_bid >= 0 else None
        sdish_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "sauce_dish")
        sdish_pos = d.xpos[sdish_bid].copy() if sdish_bid >= 0 else None
        csoup_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chicken_soup_bowl")
        csoup_pos = d.xpos[csoup_bid].copy() if csoup_bid >= 0 else None
        csdish_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "soup_sauce_dish")
        csdish_pos = d.xpos[csdish_bid].copy() if csdish_bid >= 0 else None
        waf_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "waffle_plate")
        waf_pos = d.xpos[waf_bid].copy() if waf_bid >= 0 else None
        dmug_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "dairy_coffee_mug")
        dmug_pos = d.xpos[dmug_bid].copy() if dmug_bid >= 0 else None
        gran_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "granola_bowl")
        gran_pos = d.xpos[gran_bid].copy() if gran_bid >= 0 else None
        n_mug_coffee = 0
        n_mug_cream = 0
        n_pho_broth = 0
        n_pho_sri = 0
        n_pho_herbs = 0
        n_pho_peppers = 0
        n_herbs_emitted = 0
        n_peppers_emitted = 0
        n_dish_sri = 0
        n_chk_broth = 0
        n_chk_chili = 0
        n_chk_top = 0
        n_chk_top_emitted = 0
        n_chk_dish_chili = 0
        n_waf_syrup = 0
        n_waf_cream = 0
        n_dmug_milk = 0
        n_gran_yog = 0

        geom_pose = np.column_stack((d.geom_xpos, d.geom_xmat))
        prev = getattr(self, "_prev_geom_pose", None)
        moved = None if prev is None else np.any(prev != geom_pose, axis=1)
        for i, obj in self.objects.items():
            btag = obj.name.split("_", 1)[1]
            if btag.startswith("ptcl_"):
                p_cur = d.geom_xpos[i]
                hidden = False
                if "herb_prep_tray" in btag and float(p_cur[2]) > 0.50:
                    n_herbs_emitted += 1
                if "bean_sprout_tray" in btag and float(p_cur[2]) > 0.50:
                    n_peppers_emitted += 1
                if "soup_topping_dish" in btag and float(p_cur[2]) > 0.50:
                    n_chk_top_emitted += 1
                if mug_pos is not None and ("chemex" in btag or "creamer" in btag):
                    in_mug = (
                        math.hypot(float(p_cur[0] - mug_pos[0]), float(p_cur[1] - mug_pos[1])) <= 0.038
                        and mug_pos[2] - 0.005 <= float(p_cur[2]) <= mug_pos[2] + 0.070
                    )
                    if in_mug:
                        if "chemex" in btag:
                            n_mug_coffee += 1
                        else:
                            n_mug_cream += 1
                        hidden = True
                if (not hidden) and pho_pos is not None and ("broth_kettle" in btag or "sriracha" in btag or "herb_prep_tray" in btag or "bean_sprout_tray" in btag):
                    in_pho = (
                        math.hypot(float(p_cur[0] - pho_pos[0]), float(p_cur[1] - pho_pos[1])) <= 0.042
                        and pho_pos[2] - 0.005 <= float(p_cur[2]) <= pho_pos[2] + 0.068
                    )
                    if in_pho:
                        if "broth_kettle" in btag:
                            n_pho_broth += 1
                        elif "sriracha" in btag:
                            n_pho_sri += 1
                        elif "herb_prep_tray" in btag:
                            n_pho_herbs += 1
                        else:
                            n_pho_peppers += 1
                        hidden = True
                if (not hidden) and sdish_pos is not None and "sriracha" in btag:
                    in_dish = (
                        math.hypot(float(p_cur[0] - sdish_pos[0]), float(p_cur[1] - sdish_pos[1])) <= 0.038
                        and sdish_pos[2] - 0.005 <= float(p_cur[2]) <= sdish_pos[2] + 0.040
                    )
                    if in_dish:
                        n_dish_sri += 1
                        hidden = True
                if (not hidden) and csoup_pos is not None and ("broth_saucepan" in btag or "chili_cruet" in btag or "soup_topping_dish" in btag):
                    in_chk = (
                        math.hypot(float(p_cur[0] - csoup_pos[0]), float(p_cur[1] - csoup_pos[1])) <= 0.044
                        and csoup_pos[2] - 0.005 <= float(p_cur[2]) <= csoup_pos[2] + 0.070
                    )
                    if in_chk:
                        if "broth_saucepan" in btag:
                            n_chk_broth += 1
                        elif "chili_cruet" in btag:
                            n_chk_chili += 1
                        else:
                            n_chk_top += 1
                        hidden = True
                if (not hidden) and csdish_pos is not None and "chili_cruet" in btag:
                    in_cdish = (
                        math.hypot(float(p_cur[0] - csdish_pos[0]), float(p_cur[1] - csdish_pos[1])) <= 0.038
                        and csdish_pos[2] - 0.005 <= float(p_cur[2]) <= csdish_pos[2] + 0.040
                    )
                    if in_cdish:
                        n_chk_dish_chili += 1
                        hidden = True
                if (not hidden) and waf_pos is not None and ("maple_syrup_bottle" in btag or "whipped_cream_can" in btag):
                    in_waf = (
                        math.hypot(float(p_cur[0] - waf_pos[0]), float(p_cur[1] - waf_pos[1])) <= 0.046
                        and waf_pos[2] - 0.005 <= float(p_cur[2]) <= waf_pos[2] + 0.080
                    )
                    if in_waf:
                        if "maple_syrup_bottle" in btag:
                            n_waf_syrup += 1
                        else:
                            n_waf_cream += 1
                        hidden = True
                if (not hidden) and dmug_pos is not None and ("whole_milk_carton" in btag or "oat_milk_carton" in btag):
                    in_dmug = (
                        math.hypot(float(p_cur[0] - dmug_pos[0]), float(p_cur[1] - dmug_pos[1])) <= 0.040
                        and dmug_pos[2] - 0.005 <= float(p_cur[2]) <= dmug_pos[2] + 0.080
                    )
                    if in_dmug:
                        n_dmug_milk += 1
                        hidden = True
                if (not hidden) and gran_pos is not None and ("greek_yogurt_tub" in btag or "coconut_yogurt_tub" in btag):
                    in_gran = (
                        math.hypot(float(p_cur[0] - gran_pos[0]), float(p_cur[1] - gran_pos[1])) <= 0.046
                        and gran_pos[2] - 0.005 <= float(p_cur[2]) <= gran_pos[2] + 0.080
                    )
                    if in_gran:
                        n_gran_yog += 1
                        hidden = True
                if hidden:
                    obj.hide_render = True
                    obj.hide_viewport = True
                    continue
                obj.hide_render = False
                obj.hide_viewport = False
            if moved is None or moved[i]:
                p_vec = d.geom_xpos[i].copy()
                if btag.startswith("ptcl_") and p_vec[2] > 0.70:
                    p_vec[2] += 0.003  # keep poured liquid/spice droplets cleanly visible above vessel floors
                obj.matrix_world = pose(p_vec, d.geom_xmat[i])
        self._prev_geom_pose = geom_pose

        # Physically-driven liquid surface inside stoneware coffee_mug synced to real MuJoCo poured particle counts!
        men = bpy.data.objects.get("mug_dynamic_coffee")
        if men is not None:
            tot_liq = n_mug_coffee + n_mug_cream
            if tot_liq >= 1:
                men.hide_render = False
                men.hide_viewport = False
                fill_frac = min(1.0, tot_liq / 10.0)
                men.location = (0.0, 0.0, 0.018 + 0.036 * fill_frac)
                if n_mug_cream >= 2:
                    men.data.materials[0] = mat_ceramic("mug_brewed_latte", "#7d5233", rough=0.10, coat=0.90)
                else:
                    men.data.materials[0] = mat_ceramic("mug_brewed_black", "#180802", rough=0.08, coat=0.92)
            else:
                men.hide_render = True
                men.hide_viewport = True

        # Physically-driven steaming broth surface + dynamically poured green onions & peppers inside pho_bowl!
        pmen = bpy.data.objects.get("pho_dynamic_broth")
        if pmen is not None:
            tot_pho = n_pho_broth + n_pho_sri
            if tot_pho >= 1:
                pmen.hide_render = False
                pmen.hide_viewport = False
                fill_frac = min(1.0, tot_pho / 9.0)
                pmen.location = (0.0, 0.0, 0.028 + 0.0132 * fill_frac)
                pmen.data.materials[0] = mat_pho_broth(spicy=(n_pho_sri >= 1))
            else:
                pmen.hide_render = True
                pmen.hide_viewport = True

            # Cache dynamic garnish object groups once per studio instance
            if not hasattr(self, "_pho_garnish_groups"):
                self._pho_garnish_groups = {
                    "bowl_herbs": [o for o in bpy.data.objects if o.name.startswith("pho_dyn_herb_")],
                    "bowl_peppers": [o for o in bpy.data.objects if o.name.startswith("pho_dyn_pepper_")],
                    "dish_herb_full": [o for o in bpy.data.objects if o.name.startswith("prep_herb_full_")],
                    "dish_herb_left": [o for o in bpy.data.objects if o.name.startswith("prep_herb_left_")],
                    "dish_pepper_full": [o for o in bpy.data.objects if o.name.startswith("prep_pepper_full_")],
                    "dish_pepper_left": [o for o in bpy.data.objects if o.name.startswith("prep_pepper_left_")],
                }
            g = self._pho_garnish_groups
            herbs_in = n_pho_herbs >= 2
            peppers_in = n_pho_peppers >= 2
            herbs_poured = n_herbs_emitted >= 2
            peppers_poured = n_peppers_emitted >= 2
            for o in g["bowl_herbs"]:
                o.hide_render = not herbs_in
                o.hide_viewport = not herbs_in
            for o in g["bowl_peppers"]:
                o.hide_render = not peppers_in
                o.hide_viewport = not peppers_in
            for o in g["dish_herb_full"]:
                o.hide_render = herbs_poured
                o.hide_viewport = herbs_poured
            for o in g["dish_herb_left"]:
                o.hide_render = not herbs_poured
                o.hide_viewport = not herbs_poured
            for o in g["dish_pepper_full"]:
                o.hide_render = peppers_poured
                o.hide_viewport = peppers_poured
            for o in g["dish_pepper_left"]:
                o.hide_render = not peppers_poured
                o.hide_viewport = not peppers_poured

        smen = bpy.data.objects.get("sauce_dish_dynamic_sriracha")
        if smen is not None:
            if n_dish_sri >= 1:
                smen.hide_render = False
                smen.hide_viewport = False
                fill_frac = min(1.0, n_dish_sri / 7.0)
                smen.location = (0.0, 0.0, 0.008 + 0.008 * fill_frac)
            else:
                smen.hide_render = True
                smen.hide_viewport = True

        # Physically-driven steaming broth + toppings inside Chicken Noodle Soup (`chicken_soup_bowl`) + chili side dish!
        cmen = bpy.data.objects.get("chicken_dynamic_broth")
        if cmen is not None:
            tot_chk = n_chk_broth + n_chk_chili
            if tot_chk >= 1:
                cmen.hide_render = False
                cmen.hide_viewport = False
                fill_frac = min(1.0, tot_chk / 9.0)
                cmen.location = (0.0, 0.0, 0.028 + 0.0132 * fill_frac)
                cmen.data.materials[0] = mat_chicken_broth(spicy=(n_chk_chili >= 2))
            else:
                cmen.hide_render = True
                cmen.hide_viewport = True
            if not hasattr(self, "_chk_top_groups"):
                self._chk_top_groups = {
                    "bowl_top": [o for o in bpy.data.objects if o.name.startswith("soup_dyn_top_")],
                    "dish_full": [o for o in bpy.data.objects if o.name.startswith("soup_top_full_")],
                    "dish_left": [o for o in bpy.data.objects if o.name.startswith("soup_top_left_")],
                }
            cg = self._chk_top_groups
            top_in = n_chk_top >= 2
            top_poured = n_chk_top_emitted >= 2
            for o in cg["bowl_top"]:
                o.hide_render = not top_in
                o.hide_viewport = not top_in
            for o in cg["dish_full"]:
                o.hide_render = top_poured
                o.hide_viewport = top_poured
            for o in cg["dish_left"]:
                o.hide_render = not top_poured
                o.hide_viewport = not top_poured

        csmen = bpy.data.objects.get("soup_dish_dynamic_chili")
        if csmen is not None:
            if n_chk_dish_chili >= 1:
                csmen.hide_render = False
                csmen.hide_viewport = False
                fill_frac = min(1.0, n_chk_dish_chili / 7.0)
                csmen.location = (0.0, 0.0, 0.008 + 0.008 * fill_frac)
            else:
                csmen.hide_render = True
                csmen.hide_viewport = True

        # Physically-driven Maple Syrup glaze & Whipped Cream rosette on Belgian Waffle (`waffle_plate`)!
        if waf_pos is not None:
            if not hasattr(self, "_waffle_top_groups"):
                self._waffle_top_groups = {
                    "syrup": [o for o in bpy.data.objects if o.name.startswith("waffle_dyn_syrup_")],
                    "cream": [o for o in bpy.data.objects if o.name.startswith("waffle_dyn_cream_")],
                }
            for o in self._waffle_top_groups["syrup"]:
                o.hide_render = not (n_waf_syrup >= 1)
                o.hide_viewport = not (n_waf_syrup >= 1)
            for o in self._waffle_top_groups["cream"]:
                o.hide_render = not (n_waf_cream >= 1)
                o.hide_viewport = not (n_waf_cream >= 1)

        # Physically-driven latte color transition in Dairy Teaching 1 (`dairy_coffee_mug`)
        dmen = bpy.data.objects.get("dairy_mug_coffee")
        if dmen is not None:
            if n_dmug_milk >= 1:
                dmen.data.materials[0] = mat_ceramic("dairy_mug_latte", "#875936", rough=0.10, coat=0.88)
                dmen.location = (0.0, 0.0, 0.050)
            else:
                dmen.data.materials[0] = mat_ceramic("dairy_mug_black_coffee", "#1d0c04", rough=0.08, coat=0.92)
                dmen.location = (0.0, 0.0, 0.044)

        # Physically-driven creamy yogurt dome in Dairy Teaching 3 (`granola_bowl`)
        gyog = bpy.data.objects.get("granola_dyn_yogurt")
        if gyog is not None:
            gyog.hide_render = not (n_gran_yog >= 1)
            gyog.hide_viewport = not (n_gran_yog >= 1)

        # Update skinned human avatar(s) & hair cards
        if self.skins:
            xyz = self.mjscene.skinvert.reshape(-1, 3)
            if not np.array_equal(getattr(self, "_prev_skin", None), xyz):
                for i, obj in enumerate(self.skins):
                    a = m.skin_vertadr[i]
                    obj.data.vertices.foreach_set("co", xyz[a : a + len(obj.data.vertices)].ravel())
                    obj.data.update()
                self._prev_skin = xyz.copy()
                for h in self.hair:
                    h.update(d)

        # Update camera
        if self.hero_angle:
            if self.room_style:
                from visual_prefs.v4.cycles_rooms import get_room_camera
                cam_pos, look_at, _ = get_room_camera(self.room_style)
            else:
                # Close-up culinary/editorial 3/4 view over the tabletop (clear of Panda shoulder!)
                cam_pos = Vector((0.36, -0.66, 1.30))
                look_at = Vector((0.00, 0.03, 0.79))
            self.camera.location = cam_pos
            self.camera.rotation_euler = (look_at - cam_pos).to_track_quat("-Z", "Y").to_euler()
        else:
            camid = self.cam.fixedcamid
            self.camera.matrix_world = pose(d.cam_xpos[camid], d.cam_xmat[camid])
        bpy.context.view_layer.update()

    def render_frame(self, out_path: Path) -> None:
        self.update_pose()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.scene.render.filepath = str(out_path)
        self.scene.render.image_settings.file_format = "PNG"
        self.scene.render.image_settings.color_mode = "RGB"
        bpy.ops.render.render(write_still=True)


def render_hero_still(task_id: str, out_jpg: Path, *, traj_npz: Path | None = None, samples: int = 44, size: tuple[int, int] = (960, 640), hero_angle: bool = True) -> Path:
    sim = _build_v4_sim(task_id, 0)
    try:
        if traj_npz is not None and traj_npz.is_file():
            data = np.load(traj_npz)
            sim.d.qpos[:] = data["qpos"][-1]
            if data["mocap_pos"].size:
                sim.d.mocap_pos[:] = data["mocap_pos"][-1]
                sim.d.mocap_quat[:] = data["mocap_quat"][-1]
            mujoco.mj_forward(sim.m, sim.d)
        with tempfile.TemporaryDirectory() as td:
            studio = PhotorealCyclesStudio(sim, camera_name="agent", size=size, samples=samples, temp_dir=Path(td), hero_angle=hero_angle)
            tmp_png = Path(td) / "frame.png"
            studio.render_frame(tmp_png)
            out_jpg.parent.mkdir(parents=True, exist_ok=True)
            Image.open(tmp_png).convert("RGB").save(out_jpg, quality=94)
        return out_jpg
    finally:
        sim.close()


def render_cycles_video(
    task_id: str,
    traj_npz: Path,
    out_mp4: Path,
    *,
    camera_name: str = "agent",
    hero_angle: bool = True,
    size: tuple[int, int] = (768, 512),
    samples: int = 20,
    n_frames: int = 75,
    fps: int = 20,
) -> Path:
    """Render a smooth photorealistic Blender 4.3 Cycles MP4 rollout directly from `trajectory.npz`."""
    sim = _build_v4_sim(task_id, 0)
    try:
        data = np.load(traj_npz)
        ts = data["t"]
        qpos_arr = data["qpos"]
        mpos_arr = data["mocap_pos"]
        mquat_arr = data["mocap_quat"]
        idxs = sorted(set(int(round(i)) for i in np.linspace(0, len(ts) - 1, min(len(ts), n_frames))))

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as td:
            studio = PhotorealCyclesStudio(
                sim,
                camera_name=camera_name,
                size=size,
                samples=samples,
                temp_dir=Path(td),
                hero_angle=hero_angle,
            )
            tmp_png = Path(td) / "f.png"
            writer = imageio_ffmpeg.write_frames(
                str(out_mp4), size, fps=fps, pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1
            )
            writer.send(None)
            try:
                for fi, idx in enumerate(idxs):
                    sim.d.qpos[:] = qpos_arr[idx]
                    if mpos_arr.size:
                        sim.d.mocap_pos[:] = mpos_arr[idx]
                        sim.d.mocap_quat[:] = mquat_arr[idx]
                    studio.render_frame(tmp_png)
                    im = Image.open(tmp_png).convert("RGB")
                    draw = ImageDraw.Draw(im)
                    draw.rectangle((10, 10, 210, 32), fill=(15, 20, 30))
                    draw.text((16, 15), f"Cycles PBR · t={ts[idx]:.1f}s", fill=(240, 245, 220))
                    writer.send(im.tobytes())
                    if (fi + 1) % 15 == 0 or fi + 1 == len(idxs):
                        print(f"  [{task_id}] Cycles frame {fi+1}/{len(idxs)} done", flush=True)
            finally:
                writer.close()
        return out_mp4
    finally:
        sim.close()


def render_task_batch_videos(
    task_id: str,
    jobs: list[tuple[Path, Path, str]],
    *,
    camera_name: str = "agent",
    hero_angle: bool = True,
    size: tuple[int, int] = (640, 424),
    samples: int = 16,
    n_frames: int = 44,
    fps: int = 14,
    threads: int = 22,
    force: bool = False,
) -> list[Path]:
    """Build PhotorealCyclesStudio ONCE for `task_id` and render multiple `trajectory.npz` rollouts."""
    pending = []
    done: list[Path] = []
    for traj_npz, out_mp4, label in jobs:
        if (not force) and out_mp4.is_file() and out_mp4.stat().st_size > 20_000 and out_mp4.stat().st_mtime >= traj_npz.stat().st_mtime:
            done.append(out_mp4)
        else:
            pending.append((traj_npz, out_mp4, label))
    if not pending:
        print(f"[{task_id}] All {len(done)} Cycles rollout videos cached.", flush=True)
        return done

    sim = _build_v4_sim(task_id, 0)
    try:
        with tempfile.TemporaryDirectory() as td:
            studio = PhotorealCyclesStudio(
                sim,
                camera_name=camera_name,
                size=size,
                samples=samples,
                threads=threads,
                temp_dir=Path(td),
                hero_angle=hero_angle,
            )
            tmp_png = Path(td) / "f.png"
            for ji, (traj_npz, out_mp4, label) in enumerate(pending, 1):
                data = np.load(traj_npz)
                ts = data["t"]
                qpos_arr = data["qpos"]
                mpos_arr = data["mocap_pos"]
                mquat_arr = data["mocap_quat"]
                idxs = sorted(set(int(round(i)) for i in np.linspace(0, len(ts) - 1, min(len(ts), n_frames))))
                out_mp4.parent.mkdir(parents=True, exist_ok=True)
                tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
                writer = imageio_ffmpeg.write_frames(
                    str(tmp_mp4), size, fps=fps, pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1
                )
                writer.send(None)
                try:
                    for idx in idxs:
                        sim.d.qpos[:] = qpos_arr[idx]
                        if mpos_arr.size:
                            sim.d.mocap_pos[:] = mpos_arr[idx]
                            sim.d.mocap_quat[:] = mquat_arr[idx]
                        studio.render_frame(tmp_png)
                        im = Image.open(tmp_png).convert("RGB")
                        draw = ImageDraw.Draw(im)
                        badge_txt = f"{label} · t={ts[idx]:.1f}s"
                        bw = min(size[0] - 20, max(195, 7 * len(badge_txt) + 18))
                        draw.rectangle((10, 10, 10 + bw, 32), fill=(15, 20, 30))
                        draw.text((16, 15), badge_txt, fill=(240, 245, 220))
                        writer.send(im.tobytes())
                finally:
                    writer.close()
                tmp_mp4.replace(out_mp4)
                done.append(out_mp4)
                print(f"[{task_id}] ({ji}/{len(pending)}) Rendered {out_mp4.name} ({out_mp4.stat().st_size//1024} KB)", flush=True)
        return done
    finally:
        sim.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Blender 4.3 Cycles Photorealistic Studio Renderer")
    parser.add_argument("--mode", choices=["hero", "video", "all_heroes", "all_videos", "eval_batch"], required=True)
    parser.add_argument("--task", default="ep_bento_lunch")
    parser.add_argument("--tasks", default="")
    parser.add_argument("--traj", default="")
    parser.add_argument("--out", default="")
    parser.add_argument("--samples", type=int, default=44)
    parser.add_argument("--frames", type=int, default=65)
    parser.add_argument("--fps", type=int, default=14)
    parser.add_argument("--threads", type=int, default=22)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    CYCLES_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "hero":
        out = Path(args.out) if args.out else CYCLES_DIR / f"{args.task}_hero.jpg"
        traj = Path(args.traj) if args.traj else None
        render_hero_still(args.task, out, traj_npz=traj, samples=args.samples, size=(args.width, args.height))
        print(f"Rendered Cycles hero -> {out}")
    elif args.mode == "video":
        out = Path(args.out) if args.out else CYCLES_DIR / f"{args.task}_cycles.mp4"
        render_cycles_video(
            args.task,
            Path(args.traj),
            out,
            samples=args.samples,
            n_frames=args.frames,
            size=(args.width, args.height),
        )
        print(f"Rendered Cycles video -> {out}")
    elif args.mode == "all_heroes":
        tasks = [
            "ep_chicken_soup", "ep_dinner_resume", "ep_morning_coffee", "ep_carryon_pack",
            "ep_host_prep", "ep_flower_arrange", "ep_bento_lunch", "ep_plant_care",
            "ep_laundry_fold", "ep_game_night",
        ]
        for tid in tasks:
            out = CYCLES_DIR / f"{tid}_hero.jpg"
            render_hero_still(tid, out, samples=args.samples, size=(args.width, args.height), hero_angle=(tid != "ep_game_night"))
            print(f"Rendered Cycles hero -> {out}", flush=True)
    elif args.mode == "all_videos":
        # Pick the best completing Astra rollout for every single one of the 10 viral episodes!
        picks = [
            ("ep_chicken_soup", "v4_10ep_transfer/ep_chicken_soup/L0/P_B/structured"),
            ("ep_dinner_resume", "v4_10ep_transfer/ep_dinner_resume/L0/P_A/replay"),
            ("ep_morning_coffee", "v4_10ep_transfer/ep_morning_coffee/L0/P_A/structured"),
            ("ep_carryon_pack", "v4_10ep_transfer/ep_carryon_pack/L0/P_A/structured"),
            ("ep_host_prep", "v4_10ep_transfer/ep_host_prep/L0/P_A/structured"),
            ("ep_flower_arrange", "v4_10ep_transfer/ep_flower_arrange/L0/P_A/structured"),
            ("ep_bento_lunch", "v4_10ep_transfer/ep_bento_lunch/L0/P_A/replay"),
            ("ep_plant_care", "v4_10ep_transfer/ep_plant_care/L0/P_A/replay"),
            ("ep_laundry_fold", "v4_10ep_transfer/ep_laundry_fold/L0/P_A/structured"),
            ("ep_game_night", "v4_10ep_transfer/ep_game_night/L0/P_A/structured"),
        ]
        for tid, rel in picks:
            traj = V4_ROOT / "eval_10ep" / rel / "trajectory.npz"
            out = CYCLES_DIR / f"{tid}_cycles.mp4"
            if out.is_file() and out.stat().st_size > 100_000:
                print(f"Cached {out}", flush=True)
                continue
            render_cycles_video(
                tid,
                traj,
                out,
                samples=args.samples,
                n_frames=args.frames,
                size=(args.width, args.height),
                hero_angle=(tid != "ep_game_night"),
            )
            print(f"Rendered Cycles video -> {out}", flush=True)
    elif args.mode == "eval_batch":
        import shutil
        out_dir = V4_ROOT / "report/cycles_rollouts"
        out_dir.mkdir(parents=True, exist_ok=True)
        task_list = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else [
            "ep_chicken_soup", "ep_dinner_resume", "ep_morning_coffee", "ep_carryon_pack",
            "ep_host_prep", "ep_flower_arrange", "ep_bento_lunch", "ep_plant_care",
            "ep_laundry_fold", "ep_game_night",
        ]
        short_m = {"empty": "No Note", "ordinary": "Ordinary Note", "structured": "Structured Note", "replay": "Direct Replay"}
        for tid in task_list:
            jobs: list[tuple[Path, Path, str]] = []
            # Cold-start (`empty`) runs one identical zero-shot trajectory across personas -> render once & copy!
            cold_traj = V4_ROOT / f"eval_10ep/v4_10ep_cold/{tid}/L0/P_A/empty/trajectory.npz"
            cold_out_a = out_dir / f"{tid}_P_A_empty.mp4"
            if cold_traj.is_file():
                jobs.append((cold_traj, cold_out_a, "No Note · Cold-Start"))
            for pid in ("P_A", "P_B"):
                for m in ("ordinary", "structured", "replay"):
                    tpath = V4_ROOT / f"eval_10ep/v4_10ep_transfer/{tid}/L0/{pid}/{m}/trajectory.npz"
                    if tpath.is_file():
                        jobs.append((tpath, out_dir / f"{tid}_{pid}_{m}.mp4", f"{short_m[m]} · {pid}"))
            render_task_batch_videos(
                tid,
                jobs,
                hero_angle=(tid != "ep_game_night"),
                size=(args.width, args.height),
                samples=args.samples,
                n_frames=args.frames,
                fps=args.fps,
                threads=args.threads,
                force=args.force,
            )
            # Mirror identical cold-start Cycles MP4 for P_B so all 80 (10 x 2 x 4) paths exist cleanly!
            cold_out_b = out_dir / f"{tid}_P_B_empty.mp4"
            if cold_out_a.is_file() and (not cold_out_b.is_file() or cold_out_b.stat().st_mtime < cold_out_a.stat().st_mtime):
                shutil.copyfile(cold_out_a, cold_out_b)


if __name__ == "__main__":
    main()
