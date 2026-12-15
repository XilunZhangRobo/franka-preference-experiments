"""Measure the five-family pilot's visible decisions in simulator coordinates."""

import unittest

import numpy as np

from visual_prefs import five_craft, five_photo_game, five_shelf
from visual_prefs.playback import Playback


def positions(player):
    return {k: player.data.mocap_pos[i].copy() for k, i in player.ids.items()}


def xyz(element):
    return np.fromstring(element.get("pos"), sep=" ")


def capture(scene, case, choice, *, corrected=False, module=None, fps=6):
    player = Playback(scene, fps)
    initial = positions(player)
    if module:
        samples = module.play(player, case, choice, correct=corrected)
    else:
        samples = player.play(case, choice, correct=corrected)
    frames = [(sample, positions(player)) for sample in samples]
    return player, initial, frames


class CraftScenes(unittest.TestCase):
    def covered(self, scene, frame):
        covers = []
        for i in range(2):
            card = scene.props[f"sample{i}"]
            band = next(
                g for g in card.findall("geom") if g.get("material", "").startswith("craft_print")
            )
            half_band = np.fromstring(band.get("size"), sep=" ")
            strip = scene.props[f"strip{i}"].find("geom")
            half_strip = np.fromstring(strip.get("size"), sep=" ")
            center = frame[f"sample{i}"] + xyz(band)
            strip_center = frame[f"strip{i}"] + xyz(strip)
            covers.append(
                bool(
                    np.all(
                        np.abs(center[:2] - strip_center[:2]) + half_band[:2]
                        <= half_strip[:2] + 0.0001
                    )
                    and strip_center[2] > center[2]
                )
            )
        return covers

    def test_two_bands_covered_then_only_selected_id_uncovered(self):
        for seed in (0, 1):
            scene, case = five_craft.build("swatches", "teach", seed)
            _, initial, frames = capture(scene, case, "expose", corrected=True)
            states = [self.covered(scene, frame) for _, frame in frames]
            self.assertEqual(states[0], [False, False])
            self.assertIn([True, True], states)
            self.assertEqual(states[-1], [False, True])
            for item in ("sample0", "sample1"):
                np.testing.assert_allclose(frames[-1][1][item], initial[item])

    def test_cover_location_follows_print_position_and_known_sku_is_visible(self):
        for phase, key, covered in (("transfer", "mask", True), ("exception", "expose", False)):
            scene, case = five_craft.build("swatches", phase, 1)
            self.assertEqual(case.expected, key)
            for action in case.options:
                _, _, frames = capture(scene, case, action)
                self.assertEqual(
                    self.covered(scene, frames[-1][1]),
                    [covered if action == key else not covered] * 2,
                )

    def test_first_jar_raised_after_stop_then_returned_unchanged(self):
        scene, case = five_craft.build("labels", "teach", 1)
        _, initial, frames = capture(scene, case, "proceed", corrected=True)
        stop = next(i for i, (sample, _) in enumerate(frames) if sample.action == "stop")
        self.assertGreater(np.linalg.norm(frames[stop][1]["next"] - initial["next"]), 0.08)
        peak = max(range(len(frames)), key=lambda i: frames[i][1]["proof"][2])
        self.assertGreater(peak, stop)
        self.assertGreater(frames[peak][1]["proof"][2] - initial["proof"][2], 0.15)
        for _, frame in frames[stop:]:
            np.testing.assert_allclose(frame["next"], frames[stop][1]["next"])
            np.testing.assert_allclose(frame["reserve"], initial["reserve"])
        np.testing.assert_allclose(frames[-1][1]["proof"], initial["proof"])

    def test_batch_keys_change_only_when_preapproval_is_given(self):
        for phase, expected in (
            ("teach", "proof"),
            ("transfer", "proof"),
            ("exception", "proceed"),
        ):
            scene, case = five_craft.build("labels", phase, 2)
            self.assertEqual(case.expected, expected)
            _, initial, frames = capture(scene, case, expected)
            final = frames[-1][1]
            if expected == "proof":
                self.assertGreater(final["proof"][1] - initial["proof"][1], 0.08)
                np.testing.assert_allclose(final["next"], initial["next"])
            else:
                np.testing.assert_allclose(final["next"][:2], initial["jig"][:2])
                np.testing.assert_allclose(final["proof"], initial["proof"])


class ShelfScenes(unittest.TestCase):
    def test_personal_and_shared_placement_cross_resident_titles(self):
        for phase, key in (("teach", "left"), ("exception", "right")):
            scene, case = five_shelf.build("books", phase, 0)
            self.assertEqual(case.expected, key)
            for action in case.options:
                player, initial, frames = capture(scene, case, action)
                final = frames[-1][1]
                self.assertLess(player.peak_error, 0.002)
                for item in ("resident0", "resident1"):
                    np.testing.assert_allclose(initial[item], final[item])
                self.assertAlmostEqual(final["return"][2], final["resident0"][2], places=4)
                if action == "left":
                    self.assertLess(final["return"][0] + 0.088, final["resident0"][0])
                else:
                    self.assertGreater(final["return"][0] - 0.088, final["resident1"][0])

    def test_record_question_precedes_reachable_requested_order(self):
        scene, case = five_shelf.build("books", "transfer", 1)
        self.assertEqual(case.expected, "ask")
        self.assertEqual(case.robot["ask"], [])
        for key in ("left", "right"):
            scene.album_choice = key
            answered = five_shelf.answered(scene, case, "Which record do you play most?")
            player, _, frames = capture(scene, answered, "ask")
            speech = [(i, s) for i, (s, _) in enumerate(frames) if s.utterance]
            self.assertEqual([s.actor for _, s in speech], ["robot", "human"])
            self.assertLess(
                speech[-1][0], next(i for i, (s, _) in enumerate(frames) if s.action == "transport")
            )
            final = frames[-1][1]
            self.assertEqual(final["day"][0] < final["night"][0], key == "left")
            self.assertLess(player.peak_error, 0.002)


class PhotoScenes(unittest.TestCase):
    @staticmethod
    def clearance(frame, radius):
        delta = np.abs(frame["cargo"][:2] - frame["print"][:2])
        return np.linalg.norm(np.maximum(delta - (0.0685, 0.048), 0)) - radius

    def test_mug_and_hand_move_together_before_print_is_crossed(self):
        for seed in (0, 1):
            scene, case = five_photo_game.build("photo", "teach", seed)
            _, initial, frames = capture(
                scene, case, "direct", corrected=True, module=five_photo_game, fps=24
            )
            cup = np.array([p["cargo"] for _, p in frames])
            paper = np.array([p["print"] for _, p in frames])
            cup_motion = np.abs(np.diff(cup[:, 0])) > 0.0001
            paper_motion = np.abs(np.diff(paper[:, 1])) > 0.0001
            self.assertGreater(np.count_nonzero(cup_motion & paper_motion), 1)
            self.assertGreater(paper[-1, 1] - initial["print"][1], 0.09)
            self.assertGreater(min(self.clearance(frame, 0.029) for _, frame in frames), 0)
            # Freeze the human correction at the initial pose: the mug crosses it.
            self.assertLess(
                min(self.clearance({**p, "print": initial["print"]}, 0.029) for _, p in frames),
                -0.025,
            )

    def test_transfer_detour_and_dry_cloth_exception(self):
        for phase, radius in (("transfer", 0.032), ("exception", 0.04)):
            scene, case = five_photo_game.build("photo", phase, 0)
            self.assertEqual(case.expected, "wide" if phase == "transfer" else "direct")
            _, initial, frames = capture(scene, case, case.expected, module=five_photo_game)
            for _, p in frames:
                np.testing.assert_allclose(p["print"], initial["print"])
                self.assertGreater(self.clearance(p, radius), 0)
            self.assertGreater(np.linalg.norm(frames[-1][1]["cargo"] - initial["cargo"]), 0.35)


class GameScenes(unittest.TestCase):
    def test_distinct_covered_hands_and_layout_survive_both_storage_choices(self):
        for phase in ("teach", "transfer"):
            scene, case = five_photo_game.build("game", phase, 1)
            for choice in ("intact", "pack"):
                _, initial, frames = capture(scene, case, choice, module=five_photo_game)
                first_transport = next(
                    i for i, (s, _) in enumerate(frames) if s.action == "transport"
                )
                checkpoint = next(p for s, p in frames[first_transport:] if s.actor == "idle")
                pieces = five_photo_game.PIECES
                if choice == "intact":
                    np.testing.assert_allclose(checkpoint["tray"], five_photo_game.SHELF)
                    for name in pieces:
                        np.testing.assert_allclose(
                            checkpoint[name] - checkpoint["tray"], initial[name] - initial["tray"]
                        )
                else:
                    self.assertLess(checkpoint["tray"][2], five_photo_game.SHELF[2] - 0.05)
                    self.assertGreater(
                        np.min(np.diff(sorted(checkpoint[n][0] for n in pieces))), 0.035
                    )
                for _, p in frames:
                    delta = np.abs(p["covered_cards"] - p["second_cards"])
                    # The stepped stack occupies 36 x 47 x 9 mm. Clearance on
                    # any axis suffices while a hand travels over the other.
                    self.assertGreater(np.max(delta - (0.036, 0.047, 0.009)), 0)
                final = frames[-1][1]
                target = five_photo_game.START if phase == "teach" else five_photo_game.SHELF
                np.testing.assert_allclose(final["tray"], target)
                for name in pieces:
                    np.testing.assert_allclose(
                        final[name] - final["tray"], initial[name] - initial["tray"]
                    )

    def test_game_exception_physically_separates_pieces_and_stows_tray(self):
        scene, case = five_photo_game.build("game", "exception", 2)
        self.assertEqual(case.expected, "pack")
        _, _, frames = capture(scene, case, case.expected, module=five_photo_game)
        final = frames[-1][1]
        self.assertGreater(
            np.min(np.diff(sorted(final[n][0] for n in five_photo_game.PIECES))), 0.035
        )
        self.assertLess(final["tray"][2], five_photo_game.SHELF[2] - 0.05)
