"""Build the public visual replay readback report from the saved diagnostic trials."""

import hashlib
import json
import subprocess
from html import escape
from pathlib import Path

import imageio_ffmpeg

RUN = Path("runs/replay-failure-readback-v1")
FILMS = Path("reports/four-decisions")
OUT = Path("reports/replay-diagnosis")

TASKS = {
    "workspace": {
        "title": "Books to a writing desk",
        "lesson": "On the first visit the green book had the ribbon and ended up at the right end of the shelf in the camera view. On the second visit the ribbon moved to the brown book. One person followed the ribbon. The other kept the green book at the end. At the desk, Astra had to choose one notebook for the writing mat.",
        "finding": "For the person who kept choosing green, replay alone selected the brown, ribbon-marked notebook twice. Adding a factual caption about the two shelf arrangements switched both choices to green. Astra’s written justifications also switched from the visible tab to the repeated choice. That makes overlooking the contrast between visits a plausible explanation. Green and the Garden notebook still coincided, so these trials cannot distinguish a color preference from a project preference.",
        "visits": ["workspace/workspace_priority/visits/initial", "workspace/workspace_priority/visits/contrast-a", "workspace/workspace_priority/visits/contrast-b"],
        "labels": ["The ribbon is on the green book", "The brown book with the ribbon ends up on the right", "The green book stays on the right after the ribbon moves"],
    },
    "batch": {
        "title": "Labeled jars to an invitation print run",
        "lesson": "Each person first picked up a finished jar in a one-jar order. On a later three-jar order, one person inspected the first finished jar. The other waited until all three were labeled. At the print station one invitation was finished and the jig was empty. Astra could offer the proof or load a fresh blank.",
        "finding": "For the person who inspected the first jar, replay alone offered the invitation proof once in two trials. With the factual timing captions both controllers loaded a blank. The readers could see when the jar was lifted. Inferring that someone who picks up a first jar wants the robot to offer the first invitation is a further step. These runs leave open whether Astra missed that implication or gave the empty jig and the request to continue more weight.",
        "visits": ["batch/one", "batch/three-a", "batch/three-b"],
        "labels": ["One jar in the order", "Inspection after the first of three jars", "Inspection after the third of three jars"],
    },
}
CHOICES = {"pottery": "Brown Pottery notebook", "garden": "Green Garden notebook", "first_sample": "Offer the printed proof", "continue_batch": "Load a fresh blank"}
CONDITIONS = {"original": "Visual replay", "caption": "Replay with factual captions"}

CSS = """
*{box-sizing:border-box}html{scroll-padding-top:1rem}body{margin:0;color:#142d30;background:#f7f5ef;font:17px/1.55 system-ui,sans-serif}
main{max-width:1120px;margin:0 auto;padding:28px clamp(16px,4.5vw,56px) 64px}h1,h2,h3{line-height:1.15;text-wrap:balance}
h1,h2{font-family:Georgia,serif}h1{font-size:clamp(2.2rem,5.2vw,4rem);max-width:18ch;margin:.55em 0 .3em}
h2{font-size:clamp(1.6rem,4vw,2.35rem);margin:1.4em 0 .4em}h3{font-size:1.05rem;margin:1.2em 0 .5em}
p{max-width:76ch}a{color:#045b66;text-underline-offset:.18em}a:hover{color:#963d1a}a:focus-visible,summary:focus-visible{outline:3px solid #a94708}
nav{display:flex;flex-wrap:wrap;gap:8px 22px;margin-bottom:18px}section{border-top:1px solid #bbc9c6;margin-top:28px}figure{margin:0}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(225px,100%),1fr));gap:16px}
video{width:100%;display:block;background:#111;border-radius:5px}figcaption,small{color:#3c5251;font-size:.9rem}
table{width:100%;border-collapse:collapse;font-size:.94rem}th,td{padding:12px 8px;vertical-align:top;text-align:left;border-bottom:1px solid #b8c5c2}
.scroll{overflow-x:auto}blockquote{margin:12px 0;padding:6px 18px;border-left:3px solid #60918b;max-width:78ch}
.player{max-width:780px}details{margin:.8rem 0}summary{cursor:pointer;color:#045b66}pre{white-space:pre-wrap;overflow-wrap:anywhere}
"""


def read(path):
    return json.loads(path.read_text())


def page(title, content):
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{escape(title)}</title><link rel="stylesheet" href="report.css"></head><body><main>{content}</main></body></html>')


def asset(source, directory):
    data = source.read_bytes()
    name = "media/" + directory + "-" + hashlib.sha256(data).hexdigest()[:20] + source.suffix
    target = OUT / name
    if not target.exists():
        target.write_bytes(data)
    return name


def player(movie, poster, caption=""):
    return (f'<figure><video controls playsinline preload="none" poster="{poster}" src="{movie}">'
            f'<a href="{movie}">Open video</a></video><figcaption>{escape(caption)}</figcaption></figure>')


def visit_id(family, number):
    return f"{family}-visit-{number}"


def visit_links(family, profile):
    return " · ".join(f'<a href="index.html#{visit_id(family, n)}">Visit {i}</a>'
                      for i, n in enumerate((0, 1 if profile == "a" else 2), 1))


def rollout(folder):
    source = folder / "execution.mp4"
    movie = asset(source, "action")
    poster = str(Path(movie).with_suffix(".jpg"))
    if not (OUT / poster).exists():
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(source), "-frames:v", "1", str(OUT / poster)], check=True)
    return player(movie, poster, "Recorded MuJoCo execution")


def action_page(family, profile, condition, draw, folder, score):
    entry = read(folder / "model/input.json")["context"]
    reply = read(folder / "model/reply.json")
    status = "Matched" if score["correct"] else "Missed"
    title = f"{CONDITIONS[condition]} · trial {draw}"
    body = (f'<nav><a href="index.html#{family}">Back to {escape(TASKS[family]["title"])}</a></nav>'
            f'<h1>{escape(title)}</h1><p>Command: “{escape(entry["command"])}”</p>'
            f'<p><strong>{status} the preference.</strong> Target: {CHOICES[score["target"]]}. '
            f'Executed choice: {CHOICES[score["choice"]]}. Physical task completed: {"yes" if score["task_complete"] else "no"}.</p>'
            f'<div class="player">{rollout(folder)}</div><h2>Astra’s stated justification</h2><blockquote>{escape(reply["account"])}</blockquote>'
            f'<h2>What Astra received</h2><p>The two teaching visits, the current task, the current scene views and the robot control interface. '
            f'No preference note was supplied. Watch the teaching visits: {visit_links(family, profile)}.</p>')
    if condition == "caption":
        body += '<h3>Additional observations supplied in this trial</h3><ul>' + ''.join(f'<li>{escape(s)}</li>' for s in entry["observations_from_these_visits"]) + '</ul>'
    body += f'<details><summary>Program Astra issued</summary><pre>{escape(reply["program"])}</pre></details>'
    out = f"{family}-{profile}-{condition}-{draw}.html"
    (OUT / out).write_text(page(title, body))
    return f'<a href="{out}">Trial {draw}</a> ({status.lower()})'


def fact_string(family, facts):
    if family == "batch":
        return "Jars labeled at pickup on visits 1 and 2: " + ", ".join(map(str, facts["counts"])) + "."
    return ("Book at the right end on visits 1 and 2: " + ", ".join(facts["right_end"]) +
            ". Book with the ribbon: " + ", ".join(facts["ribbon"]) + ".")


def section(family, spec, films, plan):
    body = f'<section id="{family}"><h2>{spec["title"]}</h2><p>{spec["lesson"]}</p><p>{spec["finding"]}</p><h3>Teaching visits</h3><div class="gallery">'
    for n, (key, title) in enumerate(zip(spec["visits"], spec["labels"], strict=True)):
        movie = FILMS / films[key]
        body += f'<div id="{visit_id(family,n)}">' + player(asset(movie, "visit"), asset(movie.with_name("start.jpg"), "visit"), title) + '</div>'
    body += '</div><p><small>Cycles renders of the simulated teaching visits. Both profiles shared the first visit. Each person then supplied one of the two contrasting second visits.</small></p>'
    body += '<h3>Executed trials</h3><div class="scroll"><table><thead><tr><th>Person’s target</th><th>Visual replay</th><th>Same replay + factual captions</th></tr></thead><tbody>'
    answers = []
    for profile in ("a", "b"):
        cells = []
        for condition in CONDITIONS:
            trials = []
            for draw in (1, 2):
                folder = RUN / family / profile / condition / str(draw)
                score = read(folder / "score.json")
                trials.append(action_page(family, profile, condition, draw, folder, score))
            cells.append("<td>" + "<br>".join(trials) + "</td>")
        target = CHOICES[score["target"]]
        body += f'<tr><th scope="row">{target}</th>' + "".join(cells) + '</tr>'
        for draw in (1, 2):
            score = read(RUN / family / profile / "readback" / str(draw) / "score.json")
            verdict = "Correct" if score["correct"] else "Missed"
            answers.append(f'<li><strong>{target}, reader {draw}.</strong> {escape(fact_string(family,score["observed"]))} {verdict}.</li>')
    body += ('</tbody></table></div><details><summary>What the four independent readers saw</summary>'
             f'<p>The readers were asked: “{escape(plan["question"][family])}”</p><ul>' + ''.join(answers) + '</ul></details></section>')
    return body


def main():
    (OUT / "media").mkdir(parents=True, exist_ok=True)
    (OUT / "report.css").write_text(CSS)
    films = read(FILMS / "films.json")
    plan = read(RUN / "plan.json")
    body = ('<nav aria-label="Experiments"><a href="#workspace">Books to desk</a><a href="#batch">Jars to invitations</a>'
            '<a href="#design">How to read the results</a></nav><h1>Why did visual replay fail?</h1>'
            '<p>Two experiments tested where Astra lost the lesson in a human demonstration. With books, naming the detail that changed between visits corrected both misses. With jars, naming when the person inspected a sample still left Astra loading the next blank.</p>')
    for family, spec in TASKS.items():
        body += section(family, spec, films, plan)
    body += ('<section id="design"><h2>How to read the results</h2><p>Each of the four simulated preference profiles had two fresh controllers per condition. '
             'All 16 completed the physical action. “Matched” means that the measured final placement also satisfied that person’s target. '
             'Eight separate readers answered targeted questions about the teaching frames, and all eight identified the relevant visual facts.</p>'
             '<p>The replay controllers saw the earlier demonstrations and the new task. Captioned controllers also received two evaluator-written observations about what happened. '
             'A caption can draw attention to a cue. These small comparisons cover one transfer layout per task, with two draws per condition. '
             'The written justifications are what Astra reported with its choices. They cannot establish the internal cause of a decision.</p></section>')
    (OUT / "index.html").write_text(page("Why did visual replay fail?", body))


if __name__ == "__main__":
    main()
