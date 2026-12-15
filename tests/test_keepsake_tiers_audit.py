"""Fault injection for the experimental harness and scorer, independent of a model call."""

import copy
import unittest

from tools.check_keepsake_tiers import behavioral_check, current_signature


class TestKeepsakeAudit(unittest.TestCase):
    def test_wrong_person_changes_target_on_same_endpoint(self):
        score = dict(
            target="item0",
            order=["item2", "item0", "item1"],
            padded=1,
            supported={"item0": True, "item1": True, "item2": True},
            protected="item0",
            task_complete=True,
            preference_match=True,
        )
        behavioral_check("clear", "print", score)
        behavioral_check("contrast", "family", score)
        with self.assertRaisesRegex(ValueError, "private target"):
            behavioral_check("contrast", "print", score)
        score["target"] = "item1"
        with self.assertRaisesRegex(ValueError, "preference match"):
            behavioral_check("contrast", "print", score)
        score["preference_match"] = False
        behavioral_check("contrast", "print", score)
        score["order"] = ["item0", "item2", "item1"]
        with self.assertRaisesRegex(ValueError, "protected item"):
            behavioral_check("contrast", "print", score)

    def test_unsigned_feedback_or_hidden_annotations_fail(self):
        packet = dict(
            instruction="A control interface",
            context=dict(
                command="Pack these for the move.",
                apparatus={"pickup_x_mm": [0, 120]},
                current_visit_images=2,
            ),
            hashes=["a", "b"],
        )
        expected = current_signature(packet, "empty", 2)
        replay = copy.deepcopy(packet)
        replay["context"]["earlier_visits"] = [
            {"command": "Bring the drinks.", "first": 1, "last": 1}
        ]
        replay["hashes"] = ["x", "a", "b"]
        self.assertEqual(current_signature(replay, "replay", 3), expected)
        with self.assertRaisesRegex(ValueError, "unexpected historical"):
            current_signature(replay, "empty", 3)
        replay["context"]["earlier_visits"][0]["is_intervention"] = True
        with self.assertRaisesRegex(ValueError, "unexpected historical cue"):
            current_signature(replay, "replay", 3)
        packet["context"]["apparatus"]["preferred_slot"] = 1
        with self.assertRaisesRegex(ValueError, "undeclared apparatus"):
            current_signature(packet, "empty", 2)


if __name__ == "__main__":
    unittest.main()
