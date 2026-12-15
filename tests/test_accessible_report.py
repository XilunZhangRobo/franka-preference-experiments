"""Checks for the data and timing errors that would misrepresent a review film."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from tools.accessible_films import sha, validate_film, verify_decoding
from tools.accessible_report import groups, stage_film, stage_for, stage_table
from tools.check_accessible_report import References


class ReviewFilmTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "poses.npz"
        self.folder = self.root / "game-teach-83-empty"
        self.folder.mkdir()
        (self.folder / "review.mp4").write_bytes(b"fixture for metadata validation")
        for frame in ("start.jpg", "end.jpg"):
            Image.new("RGB", (960, 720), "white").save(self.folder / frame)

    def manifest(self, span, speed):
        times = np.arange(0, round(span * 10) + 1) / 10 + 0.4
        identity = "a" * 64
        np.savez(self.source, time=times, identity=identity)
        targets = np.r_[np.arange(0, span, speed / 10), span] + 0.4
        indices = np.searchsorted(times, targets - 1e-7).clip(max=len(times) - 1)
        meta = dict(
            renderer="Blender Cycles",
            camera="agent",
            simulator_source=str(self.source),
            film_sha256=sha(self.folder / "review.mp4"),
            source_archive_sha256=sha(self.source),
            scene_sha256=identity,
            size=[960, 720],
            fps=10,
            samples=16,
            source_start_seconds=float(times[0]),
            source_end_seconds=float(times[-1]),
            playback_speed=speed,
            lead_seconds=0,
            frame_times=times[indices].tolist(),
        )
        (self.folder / "render.json").write_text(json.dumps(meta))
        return meta

    def test_clean_staging_keeps_only_completed_film_files(self):
        self.manifest(20, 1)
        (self.folder / "private-log.txt").write_text("not part of the four-file artifact")
        dest = self.root / "staging" / "films" / self.folder.name
        stage_film(self.folder, dest)
        self.assertEqual(
            {p.name for p in dest.iterdir()}, {"review.mp4", "render.json", "start.jpg", "end.jpg"}
        )
        validate_film(dest, self.source)
        (self.folder / "end.jpg").unlink()
        with self.assertRaises(FileNotFoundError):
            validate_film(self.folder, self.source)

    def test_twenty_second_boundary(self):
        self.manifest(20, 1)
        validate_film(self.folder, self.source)
        self.manifest(20.1, 6)
        validate_film(self.folder, self.source)
        self.manifest(20.1, 1)
        with self.assertRaisesRegex(ValueError, "uniform"):
            validate_film(self.folder, self.source)

    def test_omitted_endpoints_and_stale_movie(self):
        meta = self.manifest(24, 6)
        meta["source_end_seconds"] -= 4
        (self.folder / "render.json").write_text(json.dumps(meta))
        with self.assertRaisesRegex(ValueError, "incomplete trial"):
            validate_film(self.folder, self.source)
        self.manifest(24, 6)
        (self.folder / "review.mp4").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "digest"):
            validate_film(self.folder, self.source)

    def test_misencoded_duration(self):
        meta = self.manifest(24, 6)
        verify_decoding(meta, 960, 720, 4.1)
        with self.assertRaisesRegex(ValueError, "duration"):
            verify_decoding(meta, 960, 720, 24)

    def test_source_element_cannot_hide_unchecked_native_recording(self):
        with self.assertRaises(ValueError):
            References().feed('<video controls><source src="native.mp4"></video>')

    def test_same_scene_and_control_are_separate(self):
        rows = [
            dict(slug=k, title=k, outcome="missed", stage=stage_for("shelf", k))
            for k in (
                "books-203-teach",
                "books-203-matched",
                "books-205-matched",
                "shared-203-matched",
            )
        ]
        self.assertEqual(
            [r["stage"] for r in rows], ["teaching", "recall", "transfer", "negative-control"]
        )
        self.assertIn("Same-scene recall", groups(rows))
        self.assertIn("books-205-matched.html", stage_table([("shelf", "Books", rows)]))
        with self.assertRaisesRegex(ValueError, "missing recall"):
            stage_table([("shelf", "Books", rows[:1] + rows[2:])])
