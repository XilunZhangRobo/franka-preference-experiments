import json
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from visual_prefs.multistep import MultistepTable, control


class ClarificationInputs(unittest.TestCase):
    def test_controller_receives_only_spoken_answer(self):
        with TemporaryDirectory() as tmp, closing(MultistepTable("books", 203)) as sim:
            out = Path(tmp)
            brief = out / "person.txt"
            brief.write_text("Private marker. The favorite is Flint.")
            args = SimpleNamespace(
                out=out,
                family="books",
                astra=True,
                note=None,
                person_brief=brief,
                resume_command=None,
            )
            roles = []

            def respond(folder, instruction, context, images=()):
                roles.append(folder.name)
                if folder.name == "person":
                    self.assertIn("Private marker", context["private_brief"])
                    return {"answer": "Flint."}
                self.assertNotIn("Private marker", json.dumps(context))
                if not context["conversation"]:
                    self.assertTrue(context["question_available"])
                    return {"question": "Which book is your favorite?"}
                self.assertFalse(context["question_available"])
                self.assertEqual(context["conversation"][0]["answer"], "Flint.")
                return {"done": True}

            with patch("visual_prefs.multistep.Experiment.ask", side_effect=respond):
                control(sim, args)
            self.assertEqual(roles, ["model", "person", "model"])
            self.assertEqual(
                json.loads((out / "conversation.json").read_text()),
                [{"question": "Which book is your favorite?", "answer": "Flint."}],
            )
            self.assertEqual(
                json.loads((out / "program-result.json").read_text())["executed_snippets"], 0
            )
