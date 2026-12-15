"""Exercise the real Blender primitive in the project's optional Cycles runtime."""

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("bpy"), "requires the Blender runtime")
class BoxTextureProjectionTest(unittest.TestCase):
    def test_each_face_uses_full_texture_with_native_orientation(self):
        import bpy
        import mujoco

        from visual_prefs.cycles import geometry

        # For all six orthogonal views, a four-quadrant native MuJoCo render
        # establishes these positive local axes for a 2-D texture. A camera
        # facing an opposite face therefore sees a mirrored image.
        axes = ((1, 2), (0, 2), (0, 1))
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="box" size=".16 .002 .07"/></worldbody></mujoco>'
        )
        obj = geometry(model, 0)
        self.addCleanup(bpy.data.objects.remove, obj, do_unlink=True)
        data = obj.data
        uv = data.uv_layers.active.data
        for face in data.polygons:
            axis = max(range(3), key=lambda idx: abs(face.normal[idx]))
            horizontal, vertical = axes[axis]
            for corner in face.loop_indices:
                point = data.vertices[data.loops[corner].vertex_index].co
                with self.subTest(face=face.index, corner=corner):
                    self.assertEqual(
                        tuple(uv[corner].uv),
                        (float(point[horizontal] > 0), float(point[vertical] > 0)),
                    )
