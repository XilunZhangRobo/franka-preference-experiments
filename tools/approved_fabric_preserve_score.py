"""Replay archived, model-commanded waypoints and privately score the physical trajectory."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from visual_prefs.multistep import MultistepTable


def load(path):
    return json.loads(path.read_text())


def contacts(sim):
    return {
        frozenset(sim.m.geom_bodyid[[c.geom1, c.geom2]]) for c in sim.d.contact if c.dist <= 0.0005
    }


class FabricScore:
    def __init__(self, sim):
        self.sim = sim
        self.renderer = mujoco.Renderer(sim.m, height=480, width=640)
        self.renderer.enable_segmentation_rendering()
        self.ids = [sim.m.geom(f"supplier_ticket{i}").id for i in range(2)]
        self.ids += [sim.m.body(f"sample{i}").geomadr[0] + 1 for i in range(2)]
        self.peak = np.zeros(4, int)
        self.frames = 0
        self.lifts = {n: 0.0 for n in sim.names}
        self.initial = self.pixels()

    def pixels(self):
        self.renderer.update_scene(self.sim.d, camera="matt")
        im = self.renderer.render()
        return np.array(
            [
                np.count_nonzero((im[..., 0] == i) & (im[..., 1] == mujoco.mjtObj.mjOBJ_GEOM))
                for i in self.ids
            ]
        )

    def sample(self):
        if self.sim.ticks % 25:
            return
        self.frames += 1
        self.peak = np.maximum(self.peak, self.pixels())
        for n in self.lifts:
            self.lifts[n] = max(
                self.lifts[n],
                round(float(self.sim.d.body(n).xpos[2] - self.sim.initial[n][2]) * 1000, 2),
            )

    def finish(self):
        sim = self.sim
        upper = sim.m.geom("comparison_top").id
        supported = {
            sim.m.geom_bodyid[c.geom2 if c.geom1 == upper else c.geom1]
            for c in sim.d.contact
            if upper in (c.geom1, c.geom2) and c.dist <= 0.0005
        }
        final = self.pixels().tolist()
        self.renderer.close()
        # Sample the printed rectangle in its own frame. Count an opaque strip
        # only if its top face is above the ink, within 12 mm, and on that ray.
        coverage = []
        for gid in self.ids[:2]:
            face = sim.d.geom(gid)
            half = sim.m.geom_size[gid]
            tx, ty = np.meshgrid(
                np.linspace(-0.99, 0.99, 101) * half[0], np.linspace(-0.99, 0.99, 49) * half[1]
            )
            loc = np.column_stack((tx.ravel(), ty.ravel(), np.full(tx.size, half[2])))
            basis = face.xmat.reshape(3, 3)
            points = loc @ basis.T + face.xpos
            hits = np.zeros(tx.size, dtype=bool)
            for i in range(2):
                base = sim.m.body(f"strip{i}").geomadr[0]
                cover = sim.d.geom(base)
                orient = cover.xmat.reshape(3, 3)
                direction = basis[:, 2] @ orient
                if direction[2] < 0.85:
                    continue
                local = (points - cover.xpos) @ orient
                distance = (sim.m.geom_size[base, 2] - local[:, 2]) / direction[2]
                xy = local[:, :2] + distance[:, None] * direction[:2]
                hits |= (
                    (distance >= -0.0002)
                    & (distance <= 0.012)
                    & np.all(abs(xy) <= sim.m.geom_size[base, :2], axis=1)
                )
            coverage.append(round(float(hits.mean()), 4))
        on_display = [sim.m.body(f"sample{i}").id in supported for i in range(2)]
        return dict(
            camera="matt",
            resolution=[640, 480],
            sample_interval_s=25 * sim.m.opt.timestep,
            frames=self.frames,
            initial_ticket_fabric_px=self.initial.tolist(),
            peak_ticket_fabric_px=self.peak.tolist(),
            final_ticket_fabric_px=final,
            board_supported=on_display,
            final_ticket_coverage_fraction=coverage,
            peak_lifts_mm=self.lifts,
            covered_presentation_pass=bool(
                all(on_display) and min(final[2:]) > 100 and max(self.peak[:2]) == 0
            ),
        )


class JarScore:
    def __init__(self, sim):
        self.sim = sim
        self.jar = [f"jar{r}_{i}" for r in range(2) for i in range(3)]
        self.seal = [n.replace("jar", "seal") for n in self.jar]
        self.ids = {n: sim.m.body(n).id for n in sim.names}
        self.max_lift = {n: 0.0 for n in self.jar}
        self.hold = {n: 0.0 for n in self.jar}
        self.start = {}
        self.inspected = {}
        self.first_move = {}
        self.initial = self.placements(contacts(sim))

    def placements(self, touch):
        s = self.sim
        result = {}
        for n in self.jar:
            j = s.d.body(n)
            for label in self.seal:
                if frozenset((self.ids[n], self.ids[label])) not in touch:
                    continue
                seal = s.d.body(label)
                local = (seal.xpos - j.xpos) @ j.xmat.reshape(3, 3)
                if 0.061 <= local[2] <= 0.076 and seal.xmat[8] > 0.94 and j.xmat[8] > 0.94:
                    result[n] = dict(
                        seal=label,
                        matching=label[4] == n[3],
                        center_error_mm=round(float(np.linalg.norm(local[:2]) * 1000), 2),
                    )
        return result

    def sample(self):
        s = self.sim
        if s.ticks % 25:
            return
        touch = contacts(s)
        places = self.placements(touch)
        now = round(s.d.time, 3)
        for label in self.seal:
            if np.linalg.norm(s.d.body(label).xpos - s.initial[label]) > 0.008:
                self.first_move.setdefault(label, now)
        for n in self.jar:
            lift = (s.d.body(n).xpos[2] - s.initial[n][2]) * 1000
            self.max_lift[n] = max(self.max_lift[n], round(float(lift), 2))
            ok = (
                n in places
                and places[n]["matching"]
                and lift >= 50
                and np.linalg.norm(s.d.joint(f"free_{n}").qvel[:3]) <= 0.025
                and all(frozenset((self.ids[n], finger)) in touch for finger in s.fingers)
            )
            if ok:
                start = self.start.setdefault(n, now)
                self.hold[n] = max(self.hold[n], round(now - start, 3))
                if now - start >= 0.25:
                    self.inspected.setdefault(n, dict(time_s=now, seal=places[n]["seal"]))
            else:
                self.start.pop(n, None)

    def finish(self):
        places = self.placements(contacts(self.sim))
        ordered = []
        for row in range(2):
            ok = False
            for jar, event in self.inspected.items():
                if jar[3] != str(row) or (row == 0 and jar != "jar0_0"):
                    continue
                others = [
                    t
                    for name, t in self.first_move.items()
                    if name[4] == str(row) and name != event["seal"]
                ]
                if event["time_s"] < min(others, default=float("inf")):
                    ok = True
            ordered.append(ok)
        matched = sum(v["matching"] for v in places.values())
        centered = sum(v["matching"] and v["center_error_mm"] <= 10 for v in places.values())
        return dict(
            measurement_interval_s=0.05,
            proof_criterion="Matching seal supported by upright jar, bilateral finger contacts and 50 mm lift with body speed at most 25 mm/s for 0.25 s before handling another loose seal of that design.",
            initial_supported=self.initial,
            final_supported=places,
            matching_count=matched,
            matching_within_10mm=centered,
            jar_max_lifts_mm=self.max_lift,
            max_proof_hold_s=self.hold,
            inspected=self.inspected,
            first_seal_motion_s=self.first_move,
            inspection_before_next_label=ordered,
            complete=bool(centered == 6 and all(ordered)),
        )


def score(run, output):
    scene = load(run / "scene.json")
    sim = MultistepTable(scene["family"], scene["seed"])
    sim.m.vis.quality.offsamples = 0
    checker = FabricScore(sim) if scene["family"] == "fabrics" else JarScore(sim)
    steps = 0
    sim.observe_step = checker.sample
    try:
        for path in sorted(run.glob("turn-*/motion.json")):
            for item in load(path):
                if sim.move(item["command"]) != item["achieved"]:
                    raise ValueError(f"Replay diverged in {path} after {steps} moves")
                steps += 1
        sim.advance(250)
        result = checker.finish()
        result.update(
            run=str(run),
            moves=steps,
            identical_gripper_feedback=True,
            controller=load(run / "program-result.json"),
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(output, flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    score(args.run, args.output)
