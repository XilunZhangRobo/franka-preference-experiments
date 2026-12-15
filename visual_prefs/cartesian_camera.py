"""Back-project a rendered RGB-D pixel into the tabletop robot coordinate frame."""

from math import radians, tan

import numpy as np

from .cartesian_pilot import SIZE, Z


class DepthView:
    """One observation's depth buffers, sampled at integer RGB pixel centers."""

    def __init__(self, sim):
        self._sim = sim
        self._frames = {}
        self._width, self._height = SIZE

    def info(self):
        """Pinhole intrinsics in pixels, for the top-left-origin 640 by 480 images."""
        return {
            name: {
                "width": self._width,
                "height": self._height,
                "cx": (self._width - 1) / 2,
                "cy": (self._height - 1) / 2,
                "fx": self._focal(name),
                "fy": self._focal(name),
            }
            for name in ("metric", "agent")
        }

    def _focal(self, name):
        fovy = float(self._sim.m.camera(name).fovy.item())
        return self._height / (2 * tan(radians(fovy) / 2))

    def sample(self, camera, u, v):
        """Return visible surface [x,y,z] in mm, or None for an unseen pixel."""
        if camera not in ("metric", "agent"):
            raise ValueError("Expected metric or agent camera")
        if any(
            isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) for i in (u, v)
        ):
            raise TypeError("Pixel coordinates must be integers")
        if not (0 <= u < self._width and 0 <= v < self._height):
            return None
        if camera not in self._frames:
            renderer = self._sim.renderer
            renderer.update_scene(self._sim.d, camera=camera)
            renderer.enable_depth_rendering()
            try:
                depths = renderer.render()
            finally:
                renderer.disable_depth_rendering()
            if depths.shape != (self._height, self._width):
                raise ValueError("Expected a 640 by 480 depth render")
            cam = self._sim.d.cam(camera)
            self._frames[camera] = (
                depths,
                cam.xpos.copy(),
                cam.xmat.reshape(3, 3).copy(),
                self._focal(camera),
            )
        depths, position, axes, focal = self._frames[camera]
        depth = float(depths[v, u])
        far = self._sim.m.vis.map.zfar * self._sim.m.stat.extent
        if not np.isfinite(depth) or depth <= 0 or depth >= 0.999 * far:
            return None
        ray = np.array(
            [(u - (self._width - 1) / 2) / focal, ((self._height - 1) / 2 - v) / focal, -1]
        )
        xyz = position + depth * (axes @ ray)
        return ((xyz - (0, 0, Z)) * 1000).tolist()
