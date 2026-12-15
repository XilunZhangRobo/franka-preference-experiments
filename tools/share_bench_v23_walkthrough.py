"""Build the Benchmark v2.3 evidence walkthrough from archived requests and rollouts."""

import hashlib
import json
import shutil
from html import escape
from pathlib import Path

from tools.bench_v2_report import ROOT, _load_canonical_trials

REPORT = Path("reports/benchmark-v23")
OUTPUT = REPORT / "walkthrough"
BRIDGE = Path(".sol_bridge")
METHODS = {"empty": "No memory", "replay": "Visual replay",
           "ordinary": "Ordinary note", "structured": "Structured note"}
EXAMPLES = (
    ("Preferred hand", "axis1_screwdriver",
     ("P_AA", "Offer the handle to their left hand."), ("P_BA", "Offer the handle to their right hand.")),
    ("Personal space and movement", "axis2_toolbox",
     ("P_AA", "Give them space and move slowly."), ("P_AB", "Take a more direct route and move briskly.")),
    ("Workbench organization", "axis3_workbench",
     ("P_AA", "Keep items used together visible on the mat."), ("P_BB", "Sort items by type into bins.")),
    ("When to pause", "axis4_gift_boxes",
     ("P_AA", "Finish one box and pause for inspection."), ("P_BB", "Finish all three boxes in one pass.")),
    ("What to protect", "axis5_crate_packing",
     ("P_AA", "Use the padded compartment for the keepsake."),
     ("P_BB", "Use the padded compartment for the active work tool.")),
)
CAMERAS = {
    "metric_overhead_grid": "Overhead camera with measurement grid",
    "agent_oblique": "Robot camera",
    "pre_activity_pair1": "Before the request · first pair handled",
    "pre_activity_pair2": "Before the request · second pair handled",
    "pre_provenance_1": "Before the request · first object handled",
    "pre_provenance_2": "Before the request · second object handled",
}
CSS = """
*{box-sizing:border-box}body{margin:0;background:#faf9f5;color:#222923;font:16px/1.6 system-ui,sans-serif}
main{max-width:1130px;margin:auto;padding:24px 24px 64px}
nav,.links{display:flex;flex-wrap:wrap;gap:8px 20px}a{color:#075d50;text-underline-offset:3px}
h1,h2,h3{line-height:1.2;color:#17231d}h1{font-family:Georgia,serif;font-size:clamp(2.3rem,6vw,4rem);margin:.35em 0}
h2{margin-top:1.55em}h3{margin-bottom:.55em}p{max-width:78ch}
section,article{scroll-margin-top:16px}.box,details{background:white;border:1px solid #d8ded6;border-radius:10px;padding:12px 16px;margin:12px 0}
summary{cursor:pointer;font-weight:650}blockquote{font-size:1.35rem;margin:10px 0 20px;border-left:4px solid #217865;padding-left:14px}
.grid,.frames,.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(230px,100%),1fr));gap:14px}
figure{margin:0}figcaption,.muted,.play{font-size:.9rem;color:#4a594f}
img,video{display:block;width:100%;height:auto;border-radius:6px;background:#e8ece7}video{aspect-ratio:16/9;object-fit:contain;background:#111}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;margin:.7em 0}
.table{overflow:auto}table{border-collapse:collapse;width:100%;background:white}th,td{text-align:left;padding:8px;border-bottom:1px solid #dedfdc}
.yes{color:#075d50}.no{color:#8e3522}
"""

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish_asset(path, expected=None):
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if expected and digest != expected:
        raise ValueError(f"Archived image hash differs: {path.name}")
    filename = f"{digest}{path.suffix}"
    existing = REPORT / "media" / filename
    if existing.is_file():
        assert hashlib.sha256(existing.read_bytes()).hexdigest() == digest, existing
        return f"../media/{filename}"
    target = OUTPUT / "media" / filename
    target.parent.mkdir(exist_ok=True)
    if not target.is_file():
        shutil.copyfile(path, target)
    return f"media/{filename}"


def page(filename, title, body):
    (OUTPUT / filename).write_text(
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>{escape(title)}</title><style>{CSS}</style>'
        f'<script defer src="../player.js"></script></head><body><main>'
        f'<nav><a href="../">Benchmark report</a><a href="./">Walkthrough</a>'
        f'<a href="trials.html">All trial inputs</a></nav><h1>{escape(title)}</h1>{body}</main></body></html>',
        encoding="utf-8",
    )


def block(title, value, *, open_by_default=False):
    attr = " open" if open_by_default else ""
    return f'<details{attr}><summary>{escape(title)}</summary>{value}</details>'


def quote(text):
    return f"<blockquote>{escape(text)}</blockquote>"


def video(url):
    return f'<video src="{url}" controls playsinline preload="none"></video>'


def frame(item, label):
    url = publish_asset(Path(item["path"]), item["sha256"])
    label = escape(label)
    return (f'<figure><a href="{url}"><img src="{url}" alt="{label}" loading="lazy"></a>'
            f'<figcaption>{label}</figcaption></figure>')


def image_run(images, start, end, labels):
    return '<div class="frames">' + ''.join(
        frame(images[index], f'{index + 1}. {label}')
        for index, label in zip(range(start - 1, end), labels, strict=True)
    ) + '</div>'


def visit_panel(request, visit, *, show_clip=True):
    start, end = visit["image_range_1based"]
    items = request["images"][start - 1:end]
    scene = Path(items[0]["source"]).parent.parent.resolve()
    assert scene.is_relative_to((ROOT / "teaching").resolve())
    source_frames_match = all(
        hashlib.sha256(Path(item["source"]).read_bytes()).hexdigest() == item["sha256"]
        and Path(item["source"]).parent.parent.resolve() == scene
        for item in items
    )
    clip = scene / "execution.mp4"
    media = video(publish_asset(clip)) if show_clip and source_frames_match and clip.is_file() else ""
    samples = visit["frame_samples"]
    frames = image_run(request["images"], start, end, [f'{s["t_s"]:.2f} s' for s in samples])
    caption = ("<p class='muted'>The video shows the teaching visit. "
               "Astra received the sampled frames and motion measurements below.</p>") if media else ""
    return (
        f'<article class="box" id="visit-{visit["visit"]}">'
        f'<h3>Teaching visit {visit["visit"]}</h3>{quote(visit["command"])}{media}{caption}'
        + block("Show the exact frames and motion measurements supplied",
                frames + '<pre>' + escape(json.dumps({
                    "motion_summary": visit["robot_telemetry_summary"],
                    "samples": samples}, indent=2, ensure_ascii=False)) + '</pre>')
        + '</article>'
    )


def history_signature(request):
    visits = request["context"].get("earlier_silent_visits", [])
    end = visits[-1]["image_range_1based"][-1] if visits else 0
    return visits, [item["sha256"] for item in request["images"][:end]]


def short_id(trial):
    return hashlib.sha256(trial["id"].encode()).hexdigest()[:14] + ".html"


def link_report(trials):
    """Put the walkthrough in the report navigation and in each result modal."""
    path = REPORT / "index.html"
    text = path.read_text(encoding="utf-8")
    if 'id="walkthroughLink"' in text:
        return
    nav = '<div class="publication-nav">'
    modal = '<div id="mMeta"'
    script = "  document.getElementById('mMeta').textContent"
    method_labels = 'const METHOD_LABELS ='
    for needle in (nav, modal, script, method_labels):
        assert text.count(needle) == 1, needle
    index = json.dumps({trial["id"]: short_id(trial) for trial in trials})
    text = text.replace(nav, nav + '<a href="walkthrough/"><strong>Watch the teaching and results</strong></a>', 1)
    text = text.replace(modal, '<div><a id="walkthroughLink">Exact inputs and decision explanation</a></div>' + modal, 1)
    text = text.replace(method_labels, f"const WALKTHROUGH = {index};\n" + method_labels, 1)
    text = text.replace(script,
                        "  document.getElementById('walkthroughLink').href = 'walkthrough/' + WALKTHROUGH[id];\n"
                        + script, 1)
    path.write_text(text, encoding="utf-8")


def result_label(trial):
    if not trial["complete"]:
        return "Task incomplete"
    return "Matched preference" if trial["matched"] else "Missed preference"


def result_media(trial):
    if trial["mp4"]:
        return video(publish_asset((ROOT / "report" / trial["mp4"]).resolve()))
    strip = publish_asset((ROOT / "report" / trial["strip"]).resolve())
    return (f'<a href="{strip}"><img loading="lazy" src="{strip}" alt="Six frames from the rollout"></a>'
            '<p class="muted">Six saved frames from this rollout.</p>')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    trials = _load_canonical_trials(ROOT / "report")
    manifest = {row["trial_key"]: row["request_id"]
                for row in read_json(ROOT / "trials_manifest.json")}
    with (BRIDGE / "queue.jsonl").open() as handle:
        requests = {item["request_id"]: item for item in map(json.loads, handle)}
    writers = {item["trial_key"]: item for item in requests.values()
               if item["experiment"] == "transfer_pilot_writers_v23"}
    responses = {}
    by_id = {trial["id"]: trial for trial in trials}
    trace_count = 0
    exact_note_count = 0

    def reply(request):
        request_id = request["request_id"]
        if request_id not in responses:
            responses[request_id] = read_json(BRIDGE / "responses" / f"{request_id}.json")
        return responses[request_id]["reply"]

    def controller(trial):
        return requests[manifest[trial["id"]]]

    # The two writers have the same teaching input for a given participant.
    history_pages = {}
    for trial_key, writer in writers.items():
        _, person, _ = trial_key.split("/")
        history = writer["context"]["earlier_silent_visits"]
        signature = history_signature(writer)
        history_name = f"teaching-{person}.html"
        if person in history_pages:
            assert history_pages[person] == signature, person
            continue
        history_pages[person] = signature
        structured_writer = writers[f"transfer_pilot_writers_v23/{person}/structured"]
        writer_alternatives = reply(structured_writer).get("hypotheses", "")
        page(history_name, f"Teaching history for {person}",
             '<p>These ten scripted simulation visits supplied the evidence for both note writers. '
             'Each visit includes the original task command, the teaching video, '
             'and the sampled frames and measurements sent to Astra.</p>'
             + ''.join(visit_panel(writer, visit) for visit in history)
             + (block("Read the structured writer’s saved hypotheses",
                      f'<pre>{escape(writer_alternatives)}</pre>') if writer_alternatives else ""))

    rows = []
    for trial in trials:
        request = controller(trial)
        context = request["context"]
        assert list(range(len(request["images"]))) == [im["index"] for im in request["images"]]
        decision = reply(request)
        trace_count += bool(responses[request["request_id"]].get("reasoning_trace"))
        assert decision["program"].strip() == trial["code"].strip(), trial["id"]
        start, end = context["current_scene_images_1based"]
        labels = context["current_scene_image_labels"]
        scene = image_run(request["images"], start, end, [CAMERAS.get(x, x) for x in labels])
        person, method = trial["persona"], trial["method"]
        note = context.get("personal_note")
        visits = context.get("earlier_silent_visits")
        if note is not None:
            writer = writers[f"transfer_pilot_writers_v23/{person}/{method}"]
            assert note == reply(writer)["note"].strip(), trial["id"]
            exact_note_count += 1
            memory = (f'<p>The controller received this {METHODS[method].lower()}. '
                      f'The note writer received <a href="teaching-{person}.html">all ten teaching visits</a>.</p>'
                      f'<pre class="box">{escape(note)}</pre>')
        elif visits:
            assert history_signature(request) == history_pages[person], trial["id"]
            memory = (f'<p>The controller received <a href="teaching-{person}.html">all ten teaching visits</a> '
                      f'as {start - 1} sampled images with motion measurements. It received no written note.</p>')
        else:
            memory = '<p>The controller received no teaching history or personal note.</p>'
        geometry = {k: context[k] for k in ("workspace_note", "scene_objects") if k in context}
        reused = ('<p class="muted">This cold-start execution was scored against more than one '
                  'simulated preference because the controller received the same input.</p>'
                  if request["trial_key"] != trial["id"] else '')
        why = decision.get("reasoning") or decision.get("account") or "No explanation was saved."
        body = (f'<p>{escape(METHODS[method])} · {escape(person)} · Layout {trial["layout"]}</p>'
                f'<h2>Task instruction</h2>{quote(context["command"])}'
                f'<h2>What Astra saw</h2>{scene}{memory}'
                + block("Scene measurements supplied to Astra",
                        f'<pre>{escape(json.dumps(geometry, ensure_ascii=False, indent=2))}</pre>')
                + block("Full controller guidance supplied",
                        f'<pre>{escape(request["instruction"])}</pre>')
                + f'<h2>What Astra said before the rollout</h2><pre class="box">{escape(why)}</pre>'
                '<p class="muted">This is the explanation Astra returned with its robot program. '
                'The separate reasoning-trace field was empty for this run.</p>'
                f'<h2>What the arm did</h2><p><strong>{result_label(trial)}</strong></p>{result_media(trial)}{reused}'
                + block("Generated program and measured outcome", '<pre>'
                        + escape(trial["code"]) + '</pre><pre>'
                        + escape(json.dumps({"score": trial["score"], "telemetry": trial["telemetry"]}, indent=2))
                        + '</pre>'))
        page(short_id(trial), trial["task_title"], body)
        rows.append(f'<tr><td><a href="{short_id(trial)}">{escape(trial["task_title"])}</a></td>'
                    f'<td>{escape(person)} · {trial["layout"]}</td><td>{METHODS[method]}</td>'
                    f'<td>{result_label(trial)}</td><td>{"Video" if trial["mp4"] else "Frames"}</td></tr>')
    page("trials.html", "Inputs and outputs for every trial",
         f'<p>{len(trials)} trials. Each page starts with the original task command and lists the '
         'camera views and memory supplied to that controller.</p>'
         '<div class="table"><table><thead><tr><th>Task</th><th>Person · Layout</th>'
         '<th>Memory</th><th>Outcome</th><th>Recording</th></tr></thead><tbody>'
         + ''.join(rows) + '</tbody></table></div>')

    jumps = []
    sections = []
    for axis, (label, task, *people) in enumerate(EXAMPLES, start=1):
        jumps.append(f'<a href="#axis-{axis}">{escape(label)}</a>')
        pair = []
        for person, preference in people:
            cold = by_id[f"cold_gate_v23/{task}/L0/{person}/empty"]
            learned = by_id[f"transfer_pilot_v23/{task}/L0/{person}/structured"]
            writer = writers[f"transfer_pilot_writers_v23/{person}/structured"]
            note = controller(learned)["context"]["personal_note"]
            selected = [writer["context"]["earlier_silent_visits"][i] for i in (axis - 1, axis + 4)]
            outcome = reply(controller(learned))
            pair.append(
                f'<article class="box"><h3>Simulated person {person}</h3>'
                f'<p><strong>Preference being tested.</strong> {escape(preference)}</p>'
                '<h4>First attempt · no memory</h4>'
                f'<p>{result_label(cold)} · <a href="{short_id(cold)}">Inputs and Astra’s explanation</a></p>'
                + result_media(cold)
                + '<h4>Two teaching visits for this preference</h4>'
                + ''.join(visit_panel(writer, visit) for visit in selected)
                + f'<p><a href="teaching-{person}.html">See all ten visits sent to the note writer</a></p>'
                '<h4>Structured note Astra wrote</h4>'
                + block("Read the exact note supplied to the controller", f'<pre>{escape(note)}</pre>')
                + block("Read the note writer’s saved hypotheses",
                        f'<pre>{escape(reply(writer).get("hypotheses") or "No separate hypotheses were saved.")}</pre>')
                + '<h4>Result · with the structured note</h4>'
                f'<p><strong>{result_label(learned)}</strong> · '
                f'<a href="{short_id(learned)}">Exact views, note and explanation</a></p>'
                + block("What Astra said before this result",
                        f'<pre>{escape(outcome.get("reasoning") or outcome.get("account", ""))}</pre>')
                + result_media(learned)
                + '</article>'
            )
        command = controller(cold)["context"]["command"]
        sections.append(f'<section id="axis-{axis}"><h2>{escape(label)}</h2>{quote(command)}'
                        '<div class="pair">' + ''.join(pair) + '</div></section>')
    replay = by_id["transfer_pilot_v23/axis3_workbench/L0/P_BB/replay"]
    note = by_id["transfer_pilot_v23/axis3_workbench/L0/P_BB/structured"]
    occupied_ordinary = by_id["transfer_pilot_v23_strict_scope/axis1_occupied_scope/L0/P_AA/ordinary"]
    occupied_structured = by_id["transfer_pilot_v23_strict_scope/axis1_occupied_scope/L0/P_AA/structured"]
    page("index.html", "From instruction to robot action",
         '<p>For each preference, start with the instruction and the first attempt. Then watch the two '
         'teaching visits, read the saved note, and see what changed when a new controller received it. '
         'Teaching happened in different scenes from the test. The baseline and result replay those test '
         'scenes from their starting state.</p>'
         '<div class="links">' + ''.join(jumps) + '</div>'
         f'<p class="box"><strong>Workbench failure.</strong> The person wanted the tools filed in bins. '
         f'<a href="{short_id(replay)}">Visual replay filed them</a>. '
         f'<a href="{short_id(note)}">The note run left them out</a> after applying an exception for actively used pairs. '
         'Both links show Astra’s exact inputs and its explanation.</p>'
         + ''.join(sections)
         + '<section id="occupied-hand"><h2>What if the preferred hand is busy?</h2>'
         + quote(controller(occupied_structured)["context"]["command"])
         + '<p>Both replies said they would use the free hand. Only the structured-note run passed the measured handoff.</p>'
         + '<div class="pair">' + ''.join(
             f'<article class="box"><h3>{METHODS[trial["method"]]}</h3>'
             f'<p>{result_label(trial)} · <a href="{short_id(trial)}">Inputs and Astra’s explanation</a></p>'
             + result_media(trial) + '</article>'
             for trial in (occupied_ordinary, occupied_structured)
         ) + '</div></section>'
         + f'<p><a href="trials.html">Browse all {len(trials)} trials, including replay, ordinary notes and scope controls</a></p>'
         + '<p class="muted">Trial pages show the explanations Astra included in its replies before execution. '
         'The separate reasoning-trace field was empty in the archived requests. '
         'Compare the explanation with the measured result to check whether the arm followed the stated plan.</p>')
    link_report(trials)
    print(json.dumps({"trials": len(trials), "videos": sum(bool(t["mp4"]) for t in trials),
                      "teaching_histories": len(history_pages), "note_inputs_checked": exact_note_count,
                      "nonempty_separate_trace_fields": trace_count}))


if __name__ == "__main__":
    main()
