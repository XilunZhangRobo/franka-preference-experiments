"""Update a personal preference from a visible response; clarify conflicting evidence."""

from .interaction_study import ANSWER, save

QUESTION_GUIDANCE = (
    "Use what you have observed and learned. Act on a reasonable interpretation. "
    "Ask one short question only when an important ambiguity remains."
)

AUDIT = (
    "What happened? What preference might explain it? When would it matter again? "
    + QUESTION_GUIDANCE
    + " Treat personal preferences as stable. Preserve supported observations and keep "
    "uncertainty explicit. A personal update needs an observable response from the person. "
    "Return JSON strings observation, prior_action, current_action, uncertainty, title, note, "
    "and question. Leave unsupported or unused fields empty."
)


def refine_answer(exp, folder, context):
    return exp.ask(
        folder,
        (
            "Revise the same personal file after this answer. Give it a short title naming the "
            "recurring decision. In Observed, preserve what the person visibly did in both episodes "
            "and attribute them accurately. In Preference, lead with "
            "the general rule the person explicitly confirmed, if any. Attribute it to the answer "
            "and preserve any other supported preference. Keep unconfirmed guesses in Still unclear. "
            "Return JSON strings title and note."
        ),
        context,
    )


SCOPE = (
    QUESTION_GUIDANCE + " Use the supplied task, observations and personal context. "
    "Return JSON strings action and question. Leave question empty when acting."
)


def scope_decision(exp, folder, frames, command, prior):
    if not prior.strip():
        return {"action": "", "question": ""}
    result = exp.ask(folder, SCOPE, dict(command=command, personal_note=prior), frames)
    if not isinstance(result.get("question"), str) or not isinstance(result.get("action"), str):
        raise ValueError("Invalid pre-action scope decision")
    return result


def update(exp, folder, frames, prior, recording, private_brief=None):
    context = dict(existing_note=prior, recording=recording)
    review = exp.ask(folder / "audit", AUDIT, context, frames)
    fields = {
        "observation",
        "prior_action",
        "current_action",
        "uncertainty",
        "title",
        "note",
        "question",
    }
    if any(not isinstance(review.get(k), str) for k in fields):
        raise ValueError("Incomplete camera review")
    note = prior
    has_response = bool(review["current_action"].strip())
    question = review["question"].strip() if has_response and review["uncertainty"].strip() else ""
    answer = ""
    if question and private_brief is not None:
        answer = exp.ask(
            folder / "person", ANSWER, dict(private_brief=private_brief, question=question)
        )["answer"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Missing answer from participant")
        revision = refine_answer(
            exp,
            folder / "revision",
            dict(
                existing_note=prior,
                observations=[review["prior_action"], review["current_action"]],
                question=question,
                answer=answer,
            ),
        )
        if revision.get("title") and revision.get("note"):
            note = f"# {revision['title']}\n\n{revision['note']}\n"
    elif has_response and not question and review["note"].strip():
        if not review["title"].strip():
            raise ValueError("Missing title for revised note")
        note = f"# {review['title']}\n\n{review['note']}\n"
    result = dict(
        uncertainty=review["uncertainty"],
        observation=review["observation"],
        prior_action=review["prior_action"],
        current_action=review["current_action"],
        question=question,
        spoken_answer=answer,
        changed=note != prior,
    )
    save(folder / "result.json", result)
    (folder / "personal-note.md").write_text(note)
    return result
