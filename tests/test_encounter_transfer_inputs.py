import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools import check_encounter_transfer_inputs as audit
from tools.encounter_transfer_report import verify_position
from visual_prefs.interaction_study import save, sha


class EncounterTransferInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def frame(self, name):
        path = self.root / name
        path.write_bytes(name.encode())
        return path

    def test_inverted_selection_and_changed_preview_are_rejected(self):
        folder = self.root / "books/0"
        first, quiet, distinguishing = [self.frame(n) for n in ("first", "quiet", "distinct")]
        options = {"u": ("Second visit", [quiet]), "d": ("Third visit", [distinguishing])}

        def encounter(family, branch, profile):
            return options[branch], options[branch][1]

        save(folder / "reply.json", dict(option=2))
        selection = dict(order=["u", "d"], selected="d")
        save(folder / "selection.json", selection)
        save(
            folder / "input.json",
            dict(
                instruction=audit.e.SELECT,
                context=dict(
                    earlier_visits=[dict(command="First visit", first=1, last=1)],
                    available_openings=[
                        dict(command="Second visit", first=2, last=2),
                        dict(command="Third visit", first=3, last=3),
                    ],
                ),
                hashes=[sha(f) for f in (first, quiet, distinguishing)],
            ),
        )
        with (
            patch.object(audit.e, "history", return_value=[("First visit", [first])]),
            patch.object(audit.s, "encounter", side_effect=encounter),
        ):
            audit.verify_chooser(folder)
            save(folder / "selection.json", dict(selection, selected="u"))
            with self.assertRaisesRegex(ValueError, "Selected branch"):
                audit.verify_chooser(folder)
            save(folder / "selection.json", selection)
            quiet.write_bytes(b"different frame")
            with self.assertRaisesRegex(ValueError, "Chooser input"):
                audit.verify_chooser(folder)
            quiet.write_bytes(b"quiet")
            audit.verify_chooser(folder)

    def test_ranked_execution_depends_on_delivered_candidates_and_profile(self):
        folder = self.root
        history, now, left, right = [self.frame(n) for n in ("history", "now", "left", "right")]
        row = dict(
            family="books",
            layout=0,
            profile="b",
            method="predictor",
            study="cross-task",
            suffix="du",
            n_visits=1,
            note_key=None,
            history_hashes=[sha(history)],
        )
        inp = dict(
            instruction=audit.e.PREDICT,
            context=dict(
                command="Prepare the desk",
                apparatus={},
                current_visit_images=1,
                earlier_visits=[dict(command="Shelve", first=1, last=1)],
                candidate_outcomes=[dict(first=3, last=3), dict(first=4, last=4)],
            ),
            hashes=[sha(x) for x in (history, now, left, right)],
        )
        save(folder / "controller/input.json", inp)
        save(folder / "controller/reply.json", dict(probabilities=[0.8, 0.1]))
        gen = folder / "generated.py"
        gen.write_text("go_right()\n")
        with (
            patch.object(
                audit.e, "supplied_history", return_value=[("Shelve", [history])]
            ) as source,
            patch.object(audit.s, "opening", return_value=("Prepare the desk", [now], {}, "")),
            patch.object(
                audit,
                "_cross_candidates",
                return_value=[("go_left()", [left]), ("go_right()", [right])],
            ),
        ):
            audit.verify_row(row, folder)
            source.assert_called_once_with("cross-task", "books", 0, "du", "b")
            gen.write_text("go_left()\n")
            with self.assertRaisesRegex(ValueError, "Executed program"):
                audit.verify_row(row, folder)
            gen.write_text("go_right()\n")
            save(
                folder / "controller/input.json",
                dict(inp, hashes=[sha(x) for x in (history, now, right, left)]),
            )
            with self.assertRaisesRegex(ValueError, "Controller input"):
                audit.verify_row(row, folder)
            save(folder / "controller/input.json", inp)
            with self.assertRaisesRegex(ValueError, "Profile history"):
                audit.verify_row(dict(row, history_hashes=[sha(left)]), folder)
            audit.verify_row(row, folder)

    def test_swapped_final_book_tracks_fail_the_independent_pose_score(self):
        qpos = np.zeros((2, 23))
        books = qpos[:, 9:].reshape(2, 2, 7)
        books[0, :, 0] = [-0.130, 0.130]
        books[1, :, :3] = [[0.070, 0.060, 0.750], [0.130, -0.174, 0.750]]
        row = dict(family="books", layout=0, complete=True, choice="volume1")
        path = self.root / "poses.npz"
        np.savez(path, qpos=qpos)
        self.assertTrue(verify_position(self.root, row))
        books[1] = books[1, ::-1].copy()
        np.savez(path, qpos=qpos)
        with self.assertRaisesRegex(ValueError, "Independent trajectory score"):
            verify_position(self.root, row)
        books[1] = books[1, ::-1].copy()
        np.savez(path, qpos=qpos)
        self.assertTrue(verify_position(self.root, row))


if __name__ == "__main__":
    unittest.main()
