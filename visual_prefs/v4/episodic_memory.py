"""Living Episodic Visual Memory Engine (Sleep-Time Consolidation + A-MEM + Mem0/Zep + Visual RAG).

Combines proven 2024–2025 LLM memory mechanisms with raw episodic visual replay:
  - Letta Sleep-Time Consolidation (async back-end consolidation loop across interleaved episodes)
  - Mem0 explicit CRUD ops (`ADD`, `UPDATE`, `INVALIDATE`, `NOOP`)
  - Zep/Graphiti non-destructive bi-temporal invalidation (`valid_from`, `valid_to`, full `revision_log`)
  - A-MEM retroactive memory evolution (propagating refined `contrast_facets` & `linked_principle_ids`
    back onto earlier episodes as cross-episode evidence accumulates)
  - HippoRAG / WorldMM payload preservation (compacting ONLY the searchable hippocampal index while
    ALWAYS returning raw episodic video clips to the online controller within a fixed K-clip cap)
  - Scene-grounded Query Decomposition + calibrated similarity threshold gate (`tau`):
    HIT (>= tau) -> raw video replay (<= K clips); MISS (< tau) -> YOLO & Learn (0 distractors).

Zero-Leakage Guarantee:
  - No prompt mentions any of the 7 benchmark preference categories, axes, or persona labels.
  - Both the per-clip Indexer and Sleep-Time Consolidator observe ONLY unlabeled Cycles filmstrips
    (`t=X.Xs` clock only) and neutral spoken requests.
  - The Query Decomposer observes ONLY the unseen target scene and de-leaked physical descriptions.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAG_ROOT = ROOT / "runs/corl-suite/eval/rag"
EMBED_CACHE = RAG_ROOT / "embed_cache"
_TEXT_MODEL = "BAAI/bge-large-en-v1.5"
_VISION_MODEL = "google/siglip-so400m-patch14-384"
_IMG_SHA_MEMO: dict[str, str] = {}
_VEC_MEMO: dict[str, np.ndarray] = {}

# ---------------------------------------------------------------------------
# STRICT ZERO-LEAKAGE PROMPTS (ZERO MENTION OF BENCHMARK AXES!)
# ---------------------------------------------------------------------------

CLIP_INDEXER_PROMPT = (
    "You are indexing a single short household interaction between a robot arm and a person.\n"
    "You are shown chronological 2x2 camera filmstrips (12 frames) and the user's spoken request.\n"
    "Look directly at what happens in the images — what the robot attempted, how the person reacted, "
    "and what item, option, or placement the person ended up choosing or rejecting.\n"
    "Do NOT assume any predefined list of preference categories. Because a single interaction is "
    "ambiguous (it could reflect a narrow task-specific choice OR a broader general preference), "
    "list ALL salient physical, functional, material, visual, or spatial contrasts between what was "
    "chosen and what was rejected.\n"
    'Return ONLY a JSON object:\n'
    '{\n'
    '  "scene_context": "<short room/surface description>",\n'
    '  "event_summary": "<1-2 neutral sentences describing what happened>",\n'
    '  "chosen_outcome": "<concise description of what the person kept/chose or where it was placed>",\n'
    '  "rejected_outcome": "<concise description of what the person rejected/moved away or avoided>",\n'
    '  "contrast_facets": [\n'
    '    "<contrast dimension>: <chosen property> vs. <rejected property>",\n'
    '    "<contrast dimension 2>: <chosen property> vs. <rejected property>"\n'
    '  ],\n'
    '  "candidate_principles": [\n'
    '    "<tentative narrow or broader hypothesis 1>",\n'
    '    "<alternative tentative hypothesis 2>"\n'
    '  ]\n'
    '}'
)

QUERY_DECOMPOSER_PROMPT = (
    "You are planning how a fixed-base household robot should fulfill a user's request in a new scene.\n"
    "You are given camera images of the current scene, the spoken request, and neutral physical object/location descriptions.\n"
    "Identify every open decision point in this scene where different people might reasonably prefer different outcomes "
    "(such as choosing between two candidate objects, or choosing between two candidate heights/locations/storage zones).\n"
    "For EACH decision point, list the salient visual, physical, functional, or spatial contrasts between the options "
    "and write 2 to 4 concise, transferable search queries to look up relevant past interactions with this person "
    "(including broader transferable properties that might have appeared in completely different rooms or tasks, "
    "not only the literal object names in front of you).\n"
    'Return ONLY a JSON object:\n'
    '{\n'
    '  "decisions": [\n'
    '    {\n'
    '      "decision_id": "<short_id>",\n'
    '      "options": ["<option_1>", "<option_2>"],\n'
    '      "visual_contrasts": ["<dimension>: <option_1 property> vs. <option_2 property>"],\n'
    '      "search_queries": ["<concise transferable query 1>", "<concise transferable query 2>"]\n'
    '    }\n'
    '  ]\n'
    '}'
)

SLEEPTIME_CONSOLIDATOR_PROMPT = (
    "You are the asynchronous Sleep-Time Memory Consolidator for a household robot.\n"
    "You are shown chronological camera filmstrips of a newly arrived interaction (`new_episode`) alongside "
    "up to 3 candidate related earlier interactions from the same person (if any) and the person's current "
    "living `active_principles` registry.\n"
    "Look directly at the images across `new_episode` and any candidate earlier clips without assuming any "
    "predefined list of categories.\n"
    "Decide how to update the person's living memory using explicit operations (`ADD`, `UPDATE`, `INVALIDATE`, `NOOP`):\n"
    "- A single interaction is ambiguous: when creating a brand-new principle (`ADD`), start it with "
    '`scope: "narrow_task"` and `confidence: "tentative"`.\n'
    "- When 2 or more interactions across different objects or rooms share a consistent underlying contrast, "
    "`UPDATE` the principle to generalize its `statement`, promote its scope (`narrow_task` -> `emerging` -> `general`) "
    "and confidence (`tentative` -> `moderate` -> `high`), list alternative explanations now ruled out in "
    "`ruled_out_hypotheses`, and include ALL supporting episode IDs.\n"
    "- Never assume two clips belong together unless the visual evidence clearly shares a concrete preference contrast.\n"
    "- If new evidence contradicts an earlier principle, issue `INVALIDATE` on the outdated principle ID (non-destructive) "
    "and `ADD` or `UPDATE` the corrected principle.\n"
    "- Retroactive re-indexing (A-MEM): whenever you `ADD` or `UPDATE` a principle, populate `episode_retags` with "
    "concise, transferable `add_contrast_facets` and `linked_principle_ids` to back-propagate onto ALL supporting "
    "episodes (including older episodes!) so future retrieval can find those earlier clips under the refined principle.\n"
    'Return ONLY a JSON object:\n'
    '{\n'
    '  "note": "<1-sentence summary of the memory update at this step>",\n'
    '  "reasoning": "<step-by-step visual comparison across new_episode and candidate earlier clips>",\n'
    '  "operations": [\n'
    '    {\n'
    '      "op": "ADD | UPDATE | INVALIDATE | NOOP",\n'
    '      "principle_id": "<existing snake_case id for UPDATE/INVALIDATE, or new concise snake_case id for ADD>",\n'
    '      "scope": "narrow_task | emerging | general",\n'
    '      "confidence": "tentative | moderate | high",\n'
    '      "statement": "<concise transferable rule about what this person prefers>",\n'
    '      "supporting_episodes": ["<ep_id>"],\n'
    '      "ruled_out_hypotheses": ["<alternative hypothesis ruled out by cross-episode evidence>"],\n'
    '      "scope_boundaries": "<when this applies and when the current scene/request overrides it>",\n'
    '      "reason": "<1-sentence justification>"\n'
    '    }\n'
    '  ],\n'
    '  "episode_retags": {\n'
    '    "<ep_id>": {\n'
    '      "add_contrast_facets": ["<transferable contrast facet>"],\n'
    '      "linked_principle_ids": ["<principle_id>"]\n'
    '    }\n'
    '  }\n'
    '}'
)

SLEEPTIME_CLUSTER_PROPOSER_PROMPT = (
    "You are the Sleep-Time Memory Curator (`rethink_memory`) for a household robot.\n"
    "You are given a chronological catalog of compact episode cards summarizing earlier interactions with the same person.\n"
    "Your job is to propose distinct, non-overlapping candidate clusters of episodes (2 to 4 episodes per cluster, plus any "
    "unclustered singletons) that may share a deeper underlying personal preference across different rooms or objects.\n"
    "IMPORTANT RULES:\n"
    "- Ignore generic robot-interaction mechanics (such as the person raising a hand to stop, swapping items, or using a mat). "
    "Do NOT create a catch-all cluster about hand gestures or general corrections.\n"
    "- Focus strictly on WHAT distinguishes the person's chosen option or placement from the rejected one across episodes.\n"
    "- Keep clusters crisp and coherent (ideally 2 to 4 episodes each); an episode should belong to at most ONE primary cluster.\n"
    'Return ONLY a JSON object:\n'
    '{\n'
    '  "note": "<1-sentence summary of proposed clusters>",\n'
    '  "clusters": [\n'
    '    {\n'
    '      "cluster_id": "<short_snake_case_id>",\n'
    '      "episode_ids": ["<ep_id_1>", "<ep_id_2>"],\n'
    '      "hypothesis": "<concise candidate preference linking these episodes>"\n'
    '    }\n'
    '  ]\n'
    '}'
)

SLEEPTIME_CLUSTER_VERIFIER_PROMPT = (
    "You are the Sleep-Time Visual Memory Verifier for a household robot.\n"
    "You are shown the raw chronological 2x2 camera filmstrips of a small candidate cluster of 2 to 4 earlier interactions "
    "with the same person, along with their initial single-clip index cards and a tentative cluster hypothesis.\n"
    "Look DIRECTLY at the pixels, labels, materials, shapes, mechanisms, and placements in the raw images across these clips "
    "(do NOT rely solely on the initial single-clip cards, which may have missed fine visual details or packaging text!).\n"
    "1. Verify whether these episodes genuinely share a deeper transferable personal preference (or if any episode does not belong).\n"
    "2. Write a crisp, transferable principle statement stated independently of the specific objects shown, plus `scope` "
    "(`narrow_task` | `emerging` | `general`), `confidence` (`tentative` | `moderate` | `high`), `ruled_out_hypotheses`, "
    "and `scope_boundaries`.\n"
    "3. Retroactively enrich EACH verified episode (`episode_retags`, A-MEM style) with 3 to 5 rich, transferable "
    "`add_contrast_facets` describing the concrete physical, labeled, functional, or spatial properties actually visible in "
    "the raw images so future retrieval on brand-new unseen objects in different rooms will cleanly find these clips.\n"
    'Return ONLY a JSON object:\n'
    '{\n'
    '  "note": "<1-sentence summary of verified principle>",\n'
    '  "verified": true,\n'
    '  "principle_id": "<concise_snake_case_id>",\n'
    '  "scope": "narrow_task | emerging | general",\n'
    '  "confidence": "tentative | moderate | high",\n'
    '  "statement": "<concise transferable preference rule>",\n'
    '  "supporting_episodes": ["<verified_ep_id>", ...],\n'
    '  "ruled_out_hypotheses": ["<alternative explanation ruled out across these clips>", ...],\n'
    '  "scope_boundaries": "<when this applies and when the current scene/request overrides it>",\n'
    '  "episode_retags": {\n'
    '    "<verified_ep_id>": {\n'
    '      "add_contrast_facets": ["<transferable visual/semantic contrast facet 1>", ...]\n'
    '    }\n'
    '  }\n'
    '}'
)

RERANK_GATE_PROMPT = (
    "You are the Retrieval Reranker & Relevance Gate for a household robot's episodic visual memory.\n"
    "You are given:\n"
    "  1. The current unseen task's decomposed open decision points and visual contrasts.\n"
    "  2. A shortlist of candidate memory entries (consolidated principles and episode cards) retrieved from long-term memory.\n"
    "IMPORTANT: The downstream robot controller will watch the RAW VIDEO CLIPS of the episodes you select, so it can "
    "visually inspect fine details (such as packaging labels, textures, mechanisms, or materials) that brief text cards may "
    "have omitted. Your job is to select up to `max_episodes_to_select` episodes whose raw videos are MOST likely to reveal "
    "a transferable personal preference for the current decisions, even if those past episodes occurred in a completely "
    "different room with completely different objects.\n"
    "Also output a calibrated `relevance_score` from 0.00 to 1.00 representing the probability that AT LEAST ONE episode in "
    "the shortlist genuinely transfers to the current task:\n"
    "  - 0.80–1.00: Clear transferable match across one or more past episodes.\n"
    "  - 0.45–0.79: Plausible indirect analogy worth checking visually (text card may omit visual details).\n"
    "  - 0.00–0.44: Clearly unrelated household domains only; none of the candidates apply (MISS -> use default).\n"
    'Return ONLY a JSON object:\n'
    '{\n'
    '  "note": "<1-sentence gate summary>",\n'
    '  "relevance_score": 0.0,\n'
    '  "selected_episode_ids": ["<ep_id_1>", "<ep_id_2>", "<ep_id_3>"],\n'
    '  "selected_principle_ids": ["<principle_id>"],\n'
    '  "per_decision": [\n'
    '    {\n'
    '      "decision_id": "<id>",\n'
    '      "relevance_score": 0.0,\n'
    '      "matched_episode_ids": ["<ep_id>"],\n'
    '      "rationale": "<1-sentence reason why these clips might transfer or why none apply>"\n'
    '    }\n'
    '  ]\n'
    '}'
)


# ---------------------------------------------------------------------------
# Subprocess Wrapper to Local RTX PRO 6000 GPU Embedder
# ---------------------------------------------------------------------------

def _cache_key_text(kind: str, text: str) -> str:
    return f"txt_{hashlib.sha256(f'{_TEXT_MODEL}|{kind}|{text}'.encode('utf-8')).hexdigest()}.npy"


def _cache_key_img(path_str: str) -> str:
    h = _IMG_SHA_MEMO.get(path_str)
    if h is None:
        hh = hashlib.sha256()
        hh.update(_VISION_MODEL.encode("utf-8"))
        hh.update(Path(path_str).read_bytes())
        h = hh.hexdigest()
        _IMG_SHA_MEMO[path_str] = h
    return f"img_{h}.npy"


def _load_cached_vec(cache_dir: Path, fname: str) -> np.ndarray | None:
    key = f"{cache_dir}/{fname}"
    v = _VEC_MEMO.get(key)
    if v is not None:
        return v
    p = cache_dir / fname
    if p.is_file():
        v = np.load(p)
        _VEC_MEMO[key] = v
        return v
    return None


def run_gpu_embed(
    *,
    texts_p: list[str] | None = None,
    texts_q: list[str] | None = None,
    images: list[str] | None = None,
    cache_dir: Path = EMBED_CACHE,
) -> dict[str, np.ndarray]:
    """Compute BGE-large text embeddings and/or SigLIP-SO400M image embeddings on GPU (fast in-process cache hit!)."""
    tp = texts_p or []
    tq = texts_q or []
    im = [str(p) for p in (images or [])]

    miss_tp = [t for t in dict.fromkeys(tp) if _load_cached_vec(cache_dir, _cache_key_text("p", t)) is None]
    miss_tq = [t for t in dict.fromkeys(tq) if _load_cached_vec(cache_dir, _cache_key_text("q", t)) is None]
    miss_im = [p for p in dict.fromkeys(im) if _load_cached_vec(cache_dir, _cache_key_img(p)) is None]

    if miss_tp or miss_tq or miss_im:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            job_path = td_path / "job.json"
            out_npz = td_path / "out.npz"
            spec = {
                "texts_p": miss_tp,
                "texts_q": miss_tq,
                "images": miss_im,
                "out_npz": str(out_npz),
                "cache_dir": str(cache_dir),
            }
            job_path.write_text(json.dumps(spec), encoding="utf-8")
            cmd = [
                "uv",
                "run",
                "--no-project",
                "--python",
                "3.11",
                "--with",
                "torch",
                "--with",
                "sentence-transformers",
                "--with",
                "transformers",
                "--with",
                "sentencepiece",
                "--with",
                "pillow",
                "python",
                "-m",
                "tools.embed_corl_memory",
                "--job",
                str(job_path),
            ]
            proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"GPU embedder failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

    out: dict[str, np.ndarray] = {}
    if tp:
        out["texts_p"] = np.stack([_load_cached_vec(cache_dir, _cache_key_text("p", t)) for t in tp], axis=0).astype(np.float32)
    if tq:
        out["texts_q"] = np.stack([_load_cached_vec(cache_dir, _cache_key_text("q", t)) for t in tq], axis=0).astype(np.float32)
    if im:
        out["images"] = np.stack([_load_cached_vec(cache_dir, _cache_key_img(p)) for p in im], axis=0).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Living Memory State & Mem0/Zep/A-MEM Operation Applier
# ---------------------------------------------------------------------------

def new_living_store(person_id: str) -> dict[str, Any]:
    return {
        "person_id": person_id,
        "step": 0,
        "episodes": {},     # ep_id -> episode wrapper dict
        "episode_order": [],
        "principles": {},   # principle_id -> bi-temporal principle dict
        "history_log": [],  # chronological consolidation step receipts
    }


def add_initial_episode(store: dict[str, Any], ep: dict[str, Any]) -> None:
    ep_id = ep["episode_id"]
    store["step"] = max(int(store["step"]), int(ep["timestamp_idx"]))
    store["episodes"][ep_id] = ep
    if ep_id not in store["episode_order"]:
        store["episode_order"].append(ep_id)


def apply_consolidation_ops(store: dict[str, Any], ep_id: str, at_step: int, reply: dict[str, Any]) -> None:
    """Apply Mem0 CRUD (`ADD`/`UPDATE`/`INVALIDATE`/`NOOP`) + Zep `valid_to` + A-MEM retroactive episode re-tagging."""
    ops = reply.get("operations") if isinstance(reply.get("operations"), list) else []
    retags = reply.get("episode_retags") if isinstance(reply.get("episode_retags"), dict) else {}

    applied_ops: list[dict[str, Any]] = []
    for op_item in ops:
        if not isinstance(op_item, dict):
            continue
        op = str(op_item.get("op", "NOOP")).strip().upper()
        pid = str(op_item.get("principle_id", "")).strip()
        if not pid or op == "NOOP":
            applied_ops.append({"op": "NOOP", "principle_id": pid, "reason": op_item.get("reason", "")})
            continue

        if op == "INVALIDATE":
            if pid in store["principles"]:
                pr = store["principles"][pid]
                pr["status"] = "invalidated"
                pr["valid_to"] = at_step
                pr.setdefault("revision_log", []).append(
                    {"at_ep": at_step, "op": "INVALIDATE", "reason": str(op_item.get("reason", ""))}
                )
            applied_ops.append({"op": "INVALIDATE", "principle_id": pid})
            continue

        supp = [str(x) for x in (op_item.get("supporting_episodes") or []) if str(x) in store["episodes"]]
        if ep_id in store["episodes"] and ep_id not in supp and op in ("ADD", "UPDATE"):
            supp.append(ep_id)
        ruled = [str(x) for x in (op_item.get("ruled_out_hypotheses") or []) if str(x).strip()]
        scope = str(op_item.get("scope", "narrow_task"))
        conf = str(op_item.get("confidence", "tentative"))
        stmt = str(op_item.get("statement", "")).strip()
        bounds = str(op_item.get("scope_boundaries", "")).strip()
        reason = str(op_item.get("reason", "")).strip()

        if op == "ADD" or pid not in store["principles"]:
            store["principles"][pid] = {
                "principle_id": pid,
                "status": "active",
                "valid_from": at_step,
                "valid_to": None,
                "scope": scope,
                "confidence": conf,
                "statement": stmt,
                "supporting_episodes": sorted(set(supp), key=lambda x: store["episodes"][x]["timestamp_idx"]),
                "ruled_out_hypotheses": ruled,
                "scope_boundaries": bounds,
                "revision_log": [
                    {"at_ep": at_step, "op": "ADD", "scope": scope, "confidence": conf, "statement": stmt, "reason": reason}
                ],
            }
            applied_ops.append({"op": "ADD", "principle_id": pid, "scope": scope, "n_supp": len(supp)})
        elif op == "UPDATE":
            pr = store["principles"][pid]
            merged_supp = sorted(
                set(pr.get("supporting_episodes", [])) | set(supp),
                key=lambda x: store["episodes"][x]["timestamp_idx"],
            )
            merged_ruled = list(dict.fromkeys(pr.get("ruled_out_hypotheses", []) + ruled))
            pr["status"] = "active"
            pr["valid_to"] = None
            pr["scope"] = scope
            pr["confidence"] = conf
            if stmt:
                pr["statement"] = stmt
            pr["supporting_episodes"] = merged_supp
            pr["ruled_out_hypotheses"] = merged_ruled
            if bounds:
                pr["scope_boundaries"] = bounds
            pr.setdefault("revision_log", []).append(
                {"at_ep": at_step, "op": "UPDATE", "scope": scope, "confidence": conf, "statement": pr["statement"], "reason": reason}
            )
            applied_ops.append({"op": "UPDATE", "principle_id": pid, "scope": scope, "n_supp": len(merged_supp)})

        # Automatically ensure all supporting episodes link back to this principle
        for sid_ep in store["principles"][pid]["supporting_episodes"]:
            ep_obj = store["episodes"][sid_ep]
            lt = ep_obj.setdefault("living_tags", {"contrast_facets": [], "linked_principle_ids": [], "last_updated_at_ep": at_step})
            if pid not in lt["linked_principle_ids"]:
                lt["linked_principle_ids"].append(pid)
            lt["last_updated_at_ep"] = at_step

    # A-MEM retroactive episode re-tagging (updating OLD & NEW episode contrast facets!)
    retagged_eps: list[str] = []
    for target_ep_id, tag_patch in retags.items():
        if target_ep_id not in store["episodes"] or not isinstance(tag_patch, dict):
            continue
        ep_obj = store["episodes"][target_ep_id]
        lt = ep_obj.setdefault("living_tags", {"contrast_facets": [], "linked_principle_ids": [], "last_updated_at_ep": at_step})
        add_facets = [str(f).strip() for f in (tag_patch.get("add_contrast_facets") or []) if str(f).strip()]
        for f in add_facets:
            if f not in lt["contrast_facets"]:
                lt["contrast_facets"].append(f)
        for pid in tag_patch.get("linked_principle_ids") or []:
            pid_s = str(pid).strip()
            if pid_s and pid_s not in lt["linked_principle_ids"]:
                lt["linked_principle_ids"].append(pid_s)
        lt["last_updated_at_ep"] = at_step
        retagged_eps.append(target_ep_id)

    store["history_log"].append(
        {
            "at_ep": at_step,
            "episode_id": ep_id,
            "reasoning": str(reply.get("reasoning", "")).strip(),
            "applied_ops": applied_ops,
            "retagged_episodes": sorted(set(retagged_eps)),
        }
    )


# ---------------------------------------------------------------------------
# Multi-Vector Retrieval (Visual-Only, Raw-Command, Frozen RAG, Living RAG)
# ---------------------------------------------------------------------------

def episode_facet_texts(ep: dict[str, Any], *, use_living: bool, store: dict[str, Any] | None = None) -> list[str]:
    """Collect all searchable passage strings for an episode (frozen single-clip vs. living consolidated)."""
    card = ep.get("index_card", {})
    texts: list[str] = []
    for f in card.get("contrast_facets", []):
        if str(f).strip():
            texts.append(str(f).strip())
    for p in card.get("candidate_principles", []):
        if str(p).strip():
            texts.append(str(p).strip())
    ev = str(card.get("event_summary", "")).strip()
    if ev:
        texts.append(ev)
    chosen = str(card.get("chosen_outcome", "")).strip()
    rejected = str(card.get("rejected_outcome", "")).strip()
    if chosen and rejected:
        texts.append(f"Chose {chosen} over {rejected}")

    if use_living:
        lt = ep.get("living_tags", {})
        for f in lt.get("contrast_facets", []):
            if str(f).strip():
                texts.append(str(f).strip())
        if store is not None:
            for pid in lt.get("linked_principle_ids", []):
                pr = store.get("principles", {}).get(pid)
                if pr and pr.get("status") == "active":
                    stmt = str(pr.get("statement", "")).strip()
                    if stmt:
                        texts.append(stmt)
    # Deduplicate preserving order
    return list(dict.fromkeys(texts))


def build_index_vectors(
    store: dict[str, Any],
    *,
    use_living: bool,
    exclude_scenario: str | None = None,
) -> dict[str, Any]:
    """Build in-memory GPU-embedded multi-facet text & SigLIP visual index for all episodes + active principles."""
    ep_ids = [
        eid
        for eid in store["episode_order"]
        if exclude_scenario is None or store["episodes"][eid].get("scenario_id") != exclude_scenario
    ]
    all_passages: list[str] = []
    ep_spans: dict[str, tuple[int, int]] = {}
    ep_img_paths: list[str] = []
    for eid in ep_ids:
        ep = store["episodes"][eid]
        txts = episode_facet_texts(ep, use_living=use_living, store=store)
        start = len(all_passages)
        all_passages.extend(txts)
        ep_spans[eid] = (start, len(all_passages))
        # Representative keyframe image (sheet_1 shows the live correction/reaction clearly!)
        ep_img_paths.append(ep["video_payload"]["keyframe_path"])

    # Also embed active principles (excluding any principle ONLY supported by the excluded scenario in LODO!)
    active_pids: list[str] = []
    pr_spans: dict[str, tuple[int, int]] = {}
    if use_living:
        for pid, pr in store.get("principles", {}).items():
            if pr.get("status") != "active":
                continue
            valid_supps = [e for e in pr.get("supporting_episodes", []) if e in ep_spans]
            if not valid_supps:
                continue
            active_pids.append(pid)
            start = len(all_passages)
            if pr.get("statement"):
                all_passages.append(str(pr["statement"]))
            if pr.get("scope_boundaries"):
                all_passages.append(f"{pr['statement']} ({pr['scope_boundaries']})")
            pr_spans[pid] = (start, len(all_passages))

    emb = run_gpu_embed(texts_p=all_passages, images=ep_img_paths)
    return {
        "ep_ids": ep_ids,
        "ep_spans": ep_spans,
        "active_pids": active_pids,
        "pr_spans": pr_spans,
        "text_vecs": emb.get("texts_p", np.zeros((0, 1024), dtype=np.float32)),
        "img_vecs": emb.get("images", np.zeros((0, 1152), dtype=np.float32)),
        "use_living": use_living,
    }


def retrieve_for_scene(
    store: dict[str, Any],
    index: dict[str, Any],
    *,
    decomposed_decisions: list[dict[str, Any]],
    target_image_path: str,
    raw_command: str,
    mode: str = "living_visual_rag",
    top_k: int = 3,
    tau: float = 0.0,
    alpha: float = 0.85,
) -> dict[str, Any]:
    """Retrieve ranked episodes & active principles for an unseen target scene.

    Supported `mode` values:
      - `visual_only`       : Pure SigLIP visual similarity between target image and episode keyframes.
      - `raw_command`       : Single BGE query from literal spoken `raw_command` vs episode summaries.
      - `frozen_visual_rag` : Query-Decomposed Multi-Facet BGE + SigLIP over FROZEN single-clip index.
      - `living_visual_rag` : Query-Decomposed Multi-Facet BGE + SigLIP over LIVING consolidated index
                              (boosted via linked active principles + A-MEM retroactive facets!).
    """
    ep_ids: list[str] = index["ep_ids"]
    if not ep_ids:
        return {"selected_episodes": [], "selected_principles": [], "max_score": 0.0, "hit": False, "per_decision": []}

    img_vecs = index["img_vecs"]
    text_vecs = index["text_vecs"]
    ep_spans = index["ep_spans"]

    if mode == "visual_only":
        q_emb = run_gpu_embed(images=[target_image_path])["images"][0]
        sims = (img_vecs @ q_emb).tolist()
        ranked = sorted(zip(ep_ids, sims), key=lambda x: x[1], reverse=True)
        max_sc = float(ranked[0][1]) if ranked else 0.0
        chosen = [eid for eid, sc in ranked[:top_k] if sc >= tau]
        return {
            "mode": mode,
            "selected_episodes": sorted(chosen, key=lambda e: store["episodes"][e]["timestamp_idx"]),
            "ranked_episodes": [{"episode_id": e, "score": round(float(s), 4)} for e, s in ranked[:10]],
            "selected_principles": [],
            "max_score": round(max_sc, 4),
            "hit": max_sc >= tau,
            "per_decision": [],
        }

    if mode == "raw_command":
        q_emb = run_gpu_embed(texts_q=[raw_command])["texts_q"][0]
        ep_scores: list[tuple[str, float]] = []
        for eid in ep_ids:
            s0, s1 = ep_spans[eid]
            sc = float((text_vecs[s0:s1] @ q_emb).max()) if s1 > s0 else 0.0
            ep_scores.append((eid, sc))
        ranked = sorted(ep_scores, key=lambda x: x[1], reverse=True)
        max_sc = float(ranked[0][1]) if ranked else 0.0
        chosen = [eid for eid, sc in ranked[:top_k] if sc >= tau]
        return {
            "mode": mode,
            "selected_episodes": sorted(chosen, key=lambda e: store["episodes"][e]["timestamp_idx"]),
            "ranked_episodes": [{"episode_id": e, "score": round(float(s), 4)} for e, s in ranked[:10]],
            "selected_principles": [],
            "max_score": round(max_sc, 4),
            "hit": max_sc >= tau,
            "per_decision": [],
        }

    # Query-Decomposed Multi-Facet + SigLIP Hybrid Retrieval (`frozen_visual_rag` or `living_visual_rag`)
    all_queries: list[str] = []
    dec_q_spans: list[tuple[int, int]] = []
    for dec in decomposed_decisions:
        qs = [str(q).strip() for q in (dec.get("search_queries") or []) if str(q).strip()]
        qs += [str(c).strip() for c in (dec.get("visual_contrasts") or []) if str(c).strip()]
        qs = list(dict.fromkeys(qs)) or [raw_command]
        st = len(all_queries)
        all_queries.extend(qs)
        dec_q_spans.append((st, len(all_queries)))

    q_out = run_gpu_embed(texts_q=all_queries, images=[target_image_path])
    q_vecs = q_out["texts_q"]
    t_img_vec = q_out["images"][0]
    vis_sims = img_vecs @ t_img_vec  # (N_eps,)

    # Precompute similarity matrix: (N_queries, N_passages)
    sim_mat = q_vecs @ text_vecs.T if text_vecs.shape[0] > 0 else np.zeros((len(all_queries), 0), dtype=np.float32)

    per_decision_out: list[dict[str, Any]] = []
    overall_ep_best: dict[str, float] = {eid: 0.0 for eid in ep_ids}
    overall_pr_best: dict[str, float] = {}

    for di, dec in enumerate(decomposed_decisions):
        q0, q1 = dec_q_spans[di]
        sub_sim = sim_mat[q0:q1]  # (n_q_dec, N_passages)

        # Score each active principle (if living)
        pr_scores: dict[str, float] = {}
        if index["use_living"]:
            for pid in index["active_pids"]:
                p0, p1 = index["pr_spans"][pid]
                if p1 > p0:
                    psc = float(sub_sim[:, p0:p1].max())
                    pr_scores[pid] = psc
                    overall_pr_best[pid] = max(overall_pr_best.get(pid, 0.0), psc)

        # Score each episode: hybrid text MaxSim (including linked principle score if living) + SigLIP visual
        dec_ep_scores: list[tuple[str, float, float, float]] = []
        for ei, eid in enumerate(ep_ids):
            s0, s1 = ep_spans[eid]
            txt_sc = float(sub_sim[:, s0:s1].max()) if s1 > s0 else 0.0
            if index["use_living"]:
                # Graph-link propagation (HippoRAG/A-MEM style): if this episode supports a high-scoring active principle!
                for pid in store["episodes"][eid].get("living_tags", {}).get("linked_principle_ids", []):
                    if pid in pr_scores:
                        txt_sc = max(txt_sc, pr_scores[pid])
            v_sc = float(vis_sims[ei])
            # Normalize SigLIP cosine (typically 0.08..0.35) gently into [0, 1] scale or keep direct linear combo
            comb = alpha * txt_sc + (1.0 - alpha) * max(0.0, v_sc)
            dec_ep_scores.append((eid, comb, txt_sc, v_sc))
            overall_ep_best[eid] = max(overall_ep_best[eid], comb)

        dec_ep_scores.sort(key=lambda x: x[1], reverse=True)
        dec_max = dec_ep_scores[0][1] if dec_ep_scores else 0.0
        per_decision_out.append(
            {
                "decision_id": dec.get("decision_id", f"d{di}"),
                "hit": bool(dec_max >= tau),
                "max_score": round(float(dec_max), 4),
                "top_episodes": [
                    {"episode_id": e, "score": round(float(c), 4), "txt": round(float(t), 4), "vis": round(float(v), 4)}
                    for e, c, t, v in dec_ep_scores[:5]
                ],
            }
        )

    # Round-robin budgeted packing across HIT decisions (ensures multi-decision composition!)
    chosen: list[str] = []
    hit_decs = [d for d in per_decision_out if d["hit"]]
    rank_idx = 0
    while len(chosen) < top_k and hit_decs and rank_idx < 5:
        added_any = False
        for d in hit_decs:
            if len(chosen) >= top_k:
                break
            cands = d["top_episodes"]
            if rank_idx < len(cands):
                cand_e = cands[rank_idx]["episode_id"]
                cand_s = cands[rank_idx]["score"]
                if cand_s >= tau and cand_e not in chosen:
                    chosen.append(cand_e)
                    added_any = True
        if not added_any:
            break
        rank_idx += 1

    # Also collect top active principles above threshold (for Mem0 text-only baseline & inspection)
    ranked_prs = sorted(overall_pr_best.items(), key=lambda x: x[1], reverse=True)
    # Note: principle scores are pure text cosine; convert tau approximately to text scale (tau / alpha)
    pr_tau = (tau / alpha) if alpha > 0 else tau
    selected_prs = [pid for pid, sc in ranked_prs[:4] if sc >= pr_tau]

    ranked_eps = sorted(overall_ep_best.items(), key=lambda x: x[1], reverse=True)
    max_overall = float(ranked_eps[0][1]) if ranked_eps else 0.0
    return {
        "mode": mode,
        "selected_episodes": sorted(chosen, key=lambda e: store["episodes"][e]["timestamp_idx"]),
        "ranked_episodes": [{"episode_id": e, "score": round(float(s), 4)} for e, s in ranked_eps[:10]],
        "selected_principles": selected_prs,
        "ranked_principles": [{"principle_id": p, "score": round(float(s), 4)} for p, s in ranked_prs[:6]],
        "max_score": round(max_overall, 4),
        "hit": bool(len(chosen) > 0),
        "per_decision": per_decision_out,
    }
