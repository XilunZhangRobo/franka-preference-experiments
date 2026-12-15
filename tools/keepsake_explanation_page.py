"""Build the self-contained post-hoc packing diagnosis from frozen controller records."""

import json
import shutil
from collections import Counter
from html import escape
from pathlib import Path

from tools.keepsake_report import NAMES, page
from visual_prefs.interaction_study import sha

REPO = Path(__file__).resolve().parents[1]
ORIGINAL = REPO / "runs/keepsake-tiers-v1"
REPEATS = REPO / "runs/keepsake-replications-v1"
PAD = REPO / "runs/keepsake-pad-position-v1"
PREVIOUS = REPO / "reports/keepsake-tiers"
LABELS = {
    "clear": "Wedding print",
    "contrast": "New keepsake",
    "routine": "New keepsake, mixed visits",
}
PEOPLE = {"print": "Wedding exception / work first", "family": "Family first"}
METHOD = {
    **NAMES,
    "first-only": "First visit only",
    "later-only": "Later two visits only",
    "all-visits": "All three visits",
    "explicit": "Explicit motor control",
    "motor": "Explicit motor control",
    "stated": "Stated preference",
}
EXAMPLES = {
    "cells/clear/print/a/replay",
    "cells/routine/print/a/full",
    "cells/contrast/print/b/replay",
}


def read(path):
    return json.loads(path.read_text())


def item(key, tier):
    return {
        "item0": "wedding print" if tier == "clear" else "family keepsake",
        "item1": "work proof",
        "item2": "transit information",
        None: "no completed choice",
    }[key]


def table(headers, rows):
    return (
        '<div style="overflow:auto"><table><thead><tr>'
        + "".join(f'<th scope="col">{h}</th>' for h in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in r) + "</tr>" for r in rows)
        + "</tbody></table></div>"
    )


def build(dest: Path):
    root = Path(dest) / "packing"
    assets = root / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    trial_dir = root / "trials"
    trial_dir.mkdir(exist_ok=True)
    films = read(PREVIOUS / "films.json")

    def asset(src, digest=None):
        key = sha(src)
        if digest is not None and digest != key:
            raise ValueError(f"Asset digest differs for {src}")
        path = assets / (key + src.suffix)
        if not path.is_file():
            shutil.copyfile(src, path)
        return "../assets/" + path.name

    def packet(folder):
        submitted = read(folder / "input.json")
        req = next(
            p
            for p in sorted(folder.glob("session/*/request.json"))
            if [im["sha256"] for im in read(p)["images"]] == submitted["hashes"]
        )
        imgs = []
        for i, im in enumerate(read(req)["images"], 1):
            url = asset(req.parent / im["file"], im["sha256"])
            imgs.append(
                f'<a href="{url}"><img loading="lazy" src="{url}" alt="Camera input {i}"></a>'
            )
        return (
            "<details><summary>Submitted prompt and ordered camera inputs</summary><pre>"
            + escape((req.parent / "prompt.txt").read_text())
            + '</pre><div class="shots">'
            + "".join(imgs)
            + "</div></details>"
        )

    def link(path, label):
        return f'<a href="trials/{path}.html">{escape(label)}</a>'

    def record(source, relative, tier, title):
        folder = source / relative
        s = read(folder / "score.json")
        reply = read(folder / "controller/reply.json")
        context = read(folder / "controller/input.json")["context"]
        name = source.name + "-" + str(relative).replace("/", "-")
        note = context.get("personal_note")
        content = '<nav><a href="../index.html">Packing results</a></nav>'
        content += f"<p>{escape(context['command'])}</p><p><b>Padded bay</b> · {item(s['protected'], tier)}. Measured target · {item(s['target'], tier)}. Match · {'yes' if s['preference_match'] else 'no'}. Completed · {'yes' if s['task_complete'] else 'no'}.</p>"
        content += (
            "<h2>Controller’s account before execution</h2><blockquote>"
            + escape(reply["account"])
            + "</blockquote>"
        )
        if note:
            content += "<h2>Supplied note</h2><blockquote>" + escape(note) + "</blockquote>"
        content += (
            "<details><summary>Returned program and physical score</summary><pre>"
            + escape(reply["program"])
            + "</pre><pre>"
            + escape((folder / "score.json").read_text())
            + "</pre></details>"
        )
        if source == ORIGINAL and str(relative) in EXAMPLES:
            media = PREVIOUS / "films" / films[str(relative)]
            url = asset(media / "review.mp4", read(media / "render.json")["film_sha256"])
            content += (
                f'<h2>Rendered trajectory</h2><video controls preload="none" src="{url}"></video>'
            )
        url = asset(folder / "execution.mp4")
        content += f'<h2>Native execution</h2><video controls preload="none" src="{url}"></video>'
        content += packet(folder / "controller")
        (trial_dir / (name + ".html")).write_text(page(title, content))
        return s, link(name, item(s["protected"], tier))

    intro = """<nav><a href="#original">Original trials</a><a href="#repeats">Repeated inputs</a><a href="#position">Moved padding</a><a href="#notes">Written histories</a></nav>
<p>The task was “Pack these for the move.” Three mounts fit in the tray, but only one bay had padding. The family-first profile wanted the wedding print or another family keepsake protected. The work-first profile wanted the wedding print whenever present and the current work proof otherwise. Both profiles saw identical packing scenes. All preference evidence came from earlier coffee service.</p>
<p>The original robot packed all three mounts in all 72 trials. It matched the family-first preference in 36 of 36 trials and the work-first preference in 13 of 36. Even without history, it matched family-first on every layout. Moving a work proof onto a pad during coffee could mean protecting it, making room for the cup, or keeping a family note close. The packing scene itself offered a plausible reason to protect the handwritten recipe or birthday card.</p>"""
    body = '<h2 id="original">Original packing comparison</h2><p>Each row shows which mount took the padded bay on layouts A, B and C. Each choice opens its original account, program, camera inputs and execution film. “Matches” counts layouts satisfying that profile.</p>'
    rows = []
    for tier in LABELS:
        for profile in PEOPLE:
            for method in NAMES:
                choices = []
                correct = 0
                for layout in "abc":
                    rel = f"cells/{tier}/{profile}/{layout}/{method}"
                    s, choice = record(
                        ORIGINAL,
                        rel,
                        tier,
                        f"{LABELS[tier]} · {PEOPLE[profile]} · {NAMES[method]} · {layout.upper()}",
                    )
                    correct += s["preference_match"]
                    choices.append(choice)
                rows.append(
                    [LABELS[tier], PEOPLE[profile], NAMES[method], *choices, f"{correct}/3"]
                )
    body += table(["Scene", "Profile", "Memory", "A", "B", "C", "Matches"], rows)
    body += """<p>On the wedding-print task, visual replay protected work on A and B for the work-first profile. Both accounts cited the two later proof relocations. On C it protected the standalone wedding print and distinguished it from a client invitation proof bearing the same photograph. The original no-history and both note methods protected the wedding print on all three layouts for both people.</p>
<p>With an unfamiliar keepsake, replay protected work on B in both clean and mixed histories. The clean B account emphasized the proof moving to the stand even when it started on the opposite side. The clean A account described the same pattern but emphasized Nan’s note staying beside the cup. The full-replay note also produced one work choice on mixed-history A. The corresponding B and C draws protected the keepsake. One success on one layout cannot establish transfer across layouts.</p>"""
    body += "<details><summary>Original controls with supplied preferences or pickup coordinates</summary>"
    rows = []
    for family in ("capability", "stated"):
        for marker in sorted((ORIGINAL / family).rglob("score.json")):
            rel = marker.parent.relative_to(ORIGINAL)
            s = read(marker)
            tier = s["tier"]
            _, choice = record(
                ORIGINAL,
                rel,
                tier,
                f"{METHOD[s['method']]} · {s['profile']} · {s['layout'].upper()} · {LABELS[tier]}",
            )
            rows.append(
                [
                    METHOD[s["method"]],
                    LABELS[tier],
                    PEOPLE[s["profile"]],
                    s["layout"].upper(),
                    item(s["target"], tier),
                    choice,
                ]
            )
    body += (
        table(["Control", "Scene", "Profile", "Layout", "Requested protection", "Measured"], rows)
        + "</details>"
    )

    body += '<h2 id="repeats">Replay with visits omitted, and fresh draws of the same note</h2><p>These post-hoc tests hold layout A and the work-first profile fixed. Each cell contains three new, independently requested programs. The originals stay in the table above. Removing visits changes the amount of visual input as well as its content.</p>'
    rows = []
    for tier, methods in {
        "clear": ("empty", "first-only", "later-only", "all-visits"),
        "routine": ("empty", "incremental", "full"),
    }.items():
        for method in methods:
            choices = []
            correct = 0
            for draw in (1, 2, 3):
                rel = f"{tier}/{method}/{draw}"
                s, choice = record(
                    REPEATS, rel, tier, f"Repeat {draw} · {LABELS[tier]} · {METHOD[method]}"
                )
                choices.append(choice)
                correct += s["preference_match"]
            rows.append([LABELS[tier], METHOD[method], *choices, f"{correct}/3"])
    body += table(["Scene", "Supplied history", "Draw 1", "Draw 2", "Draw 3", "Matches"], rows)
    body += """<p>On the wedding-print scene, all three no-history draws and all three first-visit-only draws protected the wedding print. All three later-visits-only draws protected work. With all visits present, two chose the wedding print and one chose work. The same input produced both decisions. The later proof relocations can shift the choice, while the first wedding-photo visit alone produced the same endpoint as the ordinary default.</p>
<p>With mixed visits and an unfamiliar family recipe, all three draws with the full-replay note chose work. All three incremental-note draws and all three no-history draws protected the recipe. The incremental note named the chair-study proof and specified the right-hand stand during coffee. The full note described a broader category, “work in progress,” and a separate treatment for personal notes. Neither stated a packing priority. Every full-note program put the work proof straight into its own column on layout A. Its account mentioned client mark-up or work in progress. This raised a positional alternative to the interpretation that the model had learned a portable rule about work.</p>"""
    body += '<h2 id="position">Moving the padding away from the work proof</h2><p>The original layout placed padding straight across from the client proof. Moving only the padded bay to the center aligned it with the timetable. Artwork and pickup positions stayed fixed, and each note method retained its earlier wording. A successful work choice now required moving the proof into a different column.</p>'
    rows = []
    results = {}
    for method in ("motor", "empty", "incremental", "full"):
        actual = []
        for draw in (0, 1) if method == "motor" else (1, 2, 3):
            s, choice = record(
                PAD, f"{method}/{draw}", "routine", f"Moved padding · {METHOD[method]} · {draw}"
            )
            actual.append(s["protected"])
            rows.append(
                [
                    METHOD[method],
                    str(draw),
                    item(s["target"], "routine"),
                    choice,
                    "yes" if s["preference_match"] else "no",
                ]
            )
        results[method] = Counter(actual)
    body += table(["Condition", "Draw", "Target", "Measured padded occupant", "Match"], rows)

    def breakdown(counts):
        return ", ".join(f"{n} {item(k, 'routine')}" for k, n in counts.items())

    body += (
        f"<p>With the pad moved, the three full-note choices were {breakdown(results['full'])}. "
        f"The incremental-note choices were {breakdown(results['incremental'])}. The no-history choices were {breakdown(results['empty'])}. "
        "The two coordinate controls put the specified proof and recipe into the center bay, establishing both transfers were physically available.</p>"
    )
    if all(counts["item0"] == 3 for method, counts in results.items() if method != "motor"):
        body += "<p>All nine programs without a coordinate instruction moved the recipe across to the middle. A fixed rule of always carrying each mount straight across would have protected the timetable. The second full-note draw explicitly treated the memory as coffee-specific. These choices are consistent with an interaction between the note, the visual salience of the recipe, and the tray arrangement.</p>"
    nwork = results["full"]["item1"]
    if nwork == 3:
        body += "<p>The work choice survived the position change on all three full-note draws. Straight-across motion alone cannot explain those choices on this setup.</p>"
    elif nwork == 0:
        body += "<p>The full-note advantage disappeared on this rearrangement. The original repeats establish an input-specific effect, and the moved pad shows a limit on generalizing that effect to a different tray configuration.</p>"
    else:
        body += f"<p>The full note still produced a cross-column work choice on {nwork} of three draws. Changing the tray weakened the consistency seen in the original arrangement.</p>"
    body += """<p>These diagnostics were chosen after inspecting the original outcomes. Three draws of one layout measure variation on that input. They do not provide three independent homes, people, or layouts. A controller account records its stated interpretation alongside its proposed program. The measured padded occupant establishes the action, while the account alone cannot identify its cause.</p>"""
    body += '<h2 id="notes">What the writers preserved</h2><p>The first visit was shared. After each subsequent coffee visit, one writer received the previous note and newest visit. The other received the previous note and the complete visual history. The notes below are verbatim, including their qualifications.</p>'
    for path in [
        ORIGINAL / "writers/shared/reply.json",
        *sorted((ORIGINAL / "writers").glob("*/*/*/*/reply.json")),
    ]:
        reply = read(path)
        title = str(path.parent.relative_to(ORIGINAL / "writers"))
        body += f"<details><summary>{escape(title)}</summary><p>{escape(reply['observation'])}</p><blockquote>{escape(reply['note'])}</blockquote></details>"
    (root / "index.html").write_text(
        page("Why did the robot choose that packing bay?", intro + body)
    )
    return root / "index.html"
