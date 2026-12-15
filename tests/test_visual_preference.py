import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from visual_prefs.visual_preference import AUDIT, QUESTION_GUIDANCE, SCOPE, update


class DisagreementTest(unittest.TestCase):
    def test_review_planning_and_protocol_share_guidance(self):
        protocol = (Path(__file__).resolve().parents[1] / "docs/experiment.md").read_text()
        for text in (AUDIT, SCOPE, protocol):
            self.assertIn(QUESTION_GUIDANCE, text)

    def call(self, prior, uncertainty, first="prior physical action", second="new physical action"):
        exp = Mock()
        exp.ask.side_effect = [
            dict(
                prior_action=first,
                current_action=second,
                uncertainty=uncertainty,
                question="Which grouping do you use?",
                title="",
                note="",
                observation="Visible motion.",
            ),
            dict(answer="I keep current work first."),
            dict(title="Ordering by current work", note="Observed changes and their explanation."),
        ]
        with TemporaryDirectory() as folder:
            result = update(exp, Path(folder), [], prior, "frames", "PRIVATE FACT")
        return result, exp

    def test_quiet_or_resolved_review_skips_question(self):
        for uncertainty, action in (("unresolved", ""), ("", "new action")):
            with self.subTest(uncertainty=uncertainty, action=action):
                result, exp = self.call("existing", uncertainty, second=action)
                self.assertEqual(exp.ask.call_count, 1)
                self.assertEqual(result["question"], "")
                self.assertFalse(result["changed"])

    def test_only_spoken_answer_reaches_reviser(self):
        result, exp = self.call("existing", "conflict")
        self.assertEqual(exp.ask.call_count, 3)
        self.assertEqual(result["spoken_answer"], "I keep current work first.")
        self.assertTrue(result["changed"])
        self.assertNotIn("PRIVATE FACT", str(exp.ask.call_args_list[0]))
        self.assertNotIn("PRIVATE FACT", str(exp.ask.call_args_list[-1]))
