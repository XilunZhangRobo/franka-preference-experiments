"""Save the poses that drove a native trial for independent film rendering."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from .replay_identity import scene_digest


def source_identity(scene):
    digest = sha256(scene_digest(scene.root).encode())
    for name, data in sorted(scene.files.items()):
        digest.update(name.encode() + b"\0" + sha256(data).digest())
    return digest.hexdigest()


class ReviewTrack:
    def __init__(self, sim, folder):
        self.path = Path(folder) / "poses.npz"
        self.identity = source_identity(sim.scene)
        self.samples = []
        self.capture(sim)

    def capture(self, sim):
        data = sim.d
        current = (
            float(data.time),
            data.qpos.copy(),
            data.mocap_pos.copy(),
            data.mocap_quat.copy(),
            sim.m.light_active.copy(),
        )
        if self.samples and self.samples[-1][0] == current[0]:
            self.samples[-1] = current
        else:
            self.samples.append(current)

    def close(self, sim):
        self.capture(sim)
        time, qpos, mocap_pos, mocap_quat, lights = map(np.asarray, zip(*self.samples))
        np.savez_compressed(
            self.path,
            identity=self.identity,
            time=time,
            qpos=qpos,
            mocap_pos=mocap_pos,
            mocap_quat=mocap_quat,
            lights=lights,
        )
