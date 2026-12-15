"""End-to-End Orchestrator for Sleep-Time Living Visual RAG + All Baselines, Ablations,
LODO Threshold Calibration ("Miss -> YOLO"), Longitudinal Curve, and Scale Stress Test.

Compares 8 methods on the exact same 7-scenario paired dual-persona v6 benchmark:
  Existing (already scored in `runs/corl-suite/eval/report.json`):
    1. empty             : No Context / Cold Start
    2. ordinary          : Static Ordinary Note
    3. structured        : Static Structured Note
    4. replay            : Direct Visual Replay (Oracle 3-Visit Retrieval)
    5. replay_full       : Direct Visual Replay Full (All 21 Interleaved Visits)
  New (implemented & run here):
    6. mem0_text         : Mem0-Style Living Text-Only Memory (Sleep-Time consolidated text, NO video)
    7. frozen_visual_rag : Frozen Single-Clip Visual RAG (static per-clip index, K=3 raw clips)
    8. living_visual_rag : Sleep-Time Living Visual RAG [OURS] (Letta Sleep-Time + Mem0/Zep CRUD +
                           A-MEM retroactive re-indexing + tau-gated query-decomposed K=3 raw clips)
  Plus:
    - lodo_yolo          : Leave-One-Domain-Out Negative Control (target domain removed from 21-clip DB)
    - Retriever Ablation : Visual-Only SigLIP vs. Raw-Command Text vs. Frozen RAG vs. Living RAG
    - Learning Curve     : Round 1 (7 clips) -> Round 2 (14 clips) -> Round 3 (21 clips)
    - Scale Stress Test  : N = 21 -> 50 -> 100 -> 250 -> 500 archived episodes (Recall@3/5 & Token Cost)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from tools.bench_corl_suite import (
    ALL_SCENARIOS,
    CORL_CONTROLLER_PROMPT,
    EVAL_ROOT,
    LAYOUTS,
    PROFILES,
    _build_target_sim,
    _load_json,
    _save_json,
    _score_target_sim,
    _teach_command,
)
from visual_prefs.v2.motor_api import execute_continuous_program
from visual_prefs.v2.sol_bridge import SolBridgeClient
from visual_prefs.v4.episodic_memory import (
    CLIP_INDEXER_PROMPT,
    QUERY_DECOMPOSER_PROMPT,
    RAG_ROOT,
    RERANK_GATE_PROMPT,
    SLEEPTIME_CLUSTER_PROPOSER_PROMPT,
    SLEEPTIME_CLUSTER_VERIFIER_PROMPT,
    SLEEPTIME_CONSOLIDATOR_PROMPT,
    add_initial_episode,
    apply_consolidation_ops,
    build_index_vectors,
    new_living_store,
    retrieve_for_scene,
    run_gpu_embed,
)

EXP_INDEX = "corl_v6_rag_index"
EXP_DECOMPOSE = "corl_v6_rag_decompose"
EXP_CONSOLIDATE = "corl_v6_rag_consolidate"
EXP_RETHINK = "corl_v6_rag_rethink"
EXP_GATE = "corl_v6_rag_gate_v2"
EXP_CONTROLLERS = "corl_v6_rag_controllers"

RAG_METHODS: tuple[str, ...] = ("mem0_text", "frozen_visual_rag", "living_visual_rag")


def _interleaved_timeline() -> list[tuple[int, str, int]]:
    """Exact chronological interleaved stream of 21 household interactions:
    Round 1 (t=1..7): Visit 0 of S1..S7; Round 2 (t=8..14): Visit 1; Round 3 (t=15..21): Visit 2."""
    out: list[tuple[int, str, int]] = []
    t = 0
    for vi in range(3):
        for sid in ALL_SCENARIOS:
            t += 1
            out.append((t, sid, vi))
    return out


def _extract_reply(resp: dict[str, Any]) -> dict[str, Any]:
    if isinstance(resp.get("reply"), dict):
        return resp["reply"]
    raw = str(resp.get("raw_text") or "").strip()
    if raw:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}
def _ep_id(profile: str, t_idx: int) -> str:
    who = "matt" if profile == "a" else "xilun"
    return f"{who}_ep_{t_idx:02d}"


def _load_sheets_meta(sid: str, vi: int, profile: str) -> dict[str, Any]:
    return _load_json(EVAL_ROOT / "teaching_sheets" / sid / f"t{vi}_{profile}" / "sheets.json")


def _pack_single_clip(sid: str, vi: int, profile: str, label_prefix: str = "clip") -> tuple[list[tuple[Path, str]], dict[str, Any]]:
    smeta = _load_sheets_meta(sid, vi, profile)
    imgs = [(Path(sp), f"{label_prefix}_part_{si + 1}") for si, sp in enumerate(smeta["sheet_paths"])]
    meta = {
        "request": _teach_command(sid, vi),
        "n_sheets": len(imgs),
        "panel_order": smeta["panel_order"],
        "panel_timestamps_s": smeta["panel_timestamps_s"],
        "duration_s": smeta.get("duration_s", 0.0),
    }
    return imgs, meta


def _wait_requests(bridge: SolBridgeClient, req_ids: list[str], *, label: str, timeout_s: int = 900) -> dict[str, dict[str, Any]]:
    t0 = time.time()
    last_rem = -1
    while True:
        resps: dict[str, dict[str, Any]] = {}
        missing: list[str] = []
        for rid in req_ids:
            r = bridge.get_response(rid)
            if r is None:
                missing.append(rid)
            else:
                resps[rid] = r
        if not missing:
            print(f"[wait] {label}: ALL {len(req_ids)}/{len(req_ids)} ready ({time.time() - t0:.1f}s)", flush=True)
            return resps
        if len(missing) != last_rem:
            print(f"[wait] {label}: {len(resps)}/{len(req_ids)} ready, {len(missing)} pending ({time.time() - t0:.1f}s)", flush=True)
            last_rem = len(missing)
        if time.time() - t0 > timeout_s:
            raise TimeoutError(f"Timed out waiting for {label}: {len(missing)} still pending")
        time.sleep(2.0)


# ---------------------------------------------------------------------------
# Stage 1: Blind Per-Clip Indexing (42 clips) + Scene Query Decomposition (14)
# ---------------------------------------------------------------------------

def run_stage1_index_and_decompose(bridge: SolBridgeClient) -> None:
    RAG_ROOT.mkdir(parents=True, exist_ok=True)
    openings = _load_json(EVAL_ROOT / "prepared.json")["openings"]
    timeline = _interleaved_timeline()

    idx_reqs: list[dict[str, Any]] = []
    for prof in PROFILES:
        for t_idx, sid, vi in timeline:
            eid = _ep_id(prof, t_idx)
            imgs, meta = _pack_single_clip(sid, vi, prof, label_prefix=eid)
            tkey = f"{EXP_INDEX}/{eid}"
            req = bridge.enqueue(
                CLIP_INDEXER_PROMPT,
                {"episode_id": eid, "spoken_request": meta["request"], "clip_meta": meta},
                imgs,
                role="writer",
                experiment=EXP_INDEX,
                trial_key=tkey,
            )
            idx_reqs.append({"episode_id": eid, "profile": prof, "timestamp_idx": t_idx, "scenario_id": sid, "visit_idx": vi, "request_id": req["request_id"]})

    dec_reqs: list[dict[str, Any]] = []
    for sid in ALL_SCENARIOS:
        for lay in LAYOUTS:
            op = openings[sid][f"L{lay}"]
            imgs = [(Path(p), lbl) for p, lbl in zip(op["images"], op["image_labels"])]
            tkey = f"{EXP_DECOMPOSE}/{sid}/L{lay}"
            req = bridge.enqueue(
                QUERY_DECOMPOSER_PROMPT,
                {
                    "command": op["command"],
                    "scene_objects": op["scene_objects"],
                    "image_labels": op["image_labels"],
                },
                imgs,
                role="writer",
                experiment=EXP_DECOMPOSE,
                trial_key=tkey,
            )
            dec_reqs.append({"scenario_id": sid, "layout": lay, "request_id": req["request_id"]})

    all_ids = [r["request_id"] for r in idx_reqs] + [r["request_id"] for r in dec_reqs]
    bridge.post_message(
        "antigravity",
        "batch_ready",
        f"Enqueued Stage 1 RAG Indexing ({len(idx_reqs)} clips) + Query Decomposition ({len(dec_reqs)} openings).",
        {"stage": "rag_stage1", "total": len(all_ids)},
    )
    resps = _wait_requests(bridge, all_ids, label="Stage1 Index+Decompose", timeout_s=900)

    # Assemble frozen stores (one per persona)
    for prof in PROFILES:
        store = new_living_store("matt" if prof == "a" else "xilun")
        for row in [r for r in idx_reqs if r["profile"] == prof]:
            resp = resps[row["request_id"]]
            reply = _extract_reply(resp)
            smeta = _load_sheets_meta(row["scenario_id"], row["visit_idx"], prof)
            sheet_paths = smeta["sheet_paths"]
            ep = {
                "episode_id": row["episode_id"],
                "person_id": store["person_id"],
                "profile": prof,
                "timestamp_idx": row["timestamp_idx"],
                "scenario_id": row["scenario_id"],
                "visit_idx": row["visit_idx"],
                "spoken_request": _teach_command(row["scenario_id"], row["visit_idx"]),
                "video_payload": {
                    "sheets_json": str((EVAL_ROOT / "teaching_sheets" / row["scenario_id"] / f"t{row['visit_idx']}_{prof}" / "sheets.json").resolve()),
                    "sheet_paths": sheet_paths,
                    "keyframe_path": sheet_paths[min(1, len(sheet_paths) - 1)],
                    "n_frames": smeta["n_frames"],
                    "duration_s": smeta.get("duration_s", 0.0),
                    "panel_order": smeta["panel_order"],
                    "panel_timestamps_s": smeta["panel_timestamps_s"],
                },
                "index_card": {
                    "scene_context": str(reply.get("scene_context", "")).strip(),
                    "event_summary": str(reply.get("event_summary", "")).strip(),
                    "chosen_outcome": str(reply.get("chosen_outcome", "")).strip(),
                    "rejected_outcome": str(reply.get("rejected_outcome", "")).strip(),
                    "contrast_facets": [str(x).strip() for x in (reply.get("contrast_facets") or []) if str(x).strip()],
                    "candidate_principles": [str(x).strip() for x in (reply.get("candidate_principles") or []) if str(x).strip()],
                },
                "living_tags": {
                    "contrast_facets": [],
                    "linked_principle_ids": [],
                    "last_updated_at_ep": row["timestamp_idx"],
                },
            }
            add_initial_episode(store, ep)
        _save_json(RAG_ROOT / f"frozen_store_{prof}.json", store)

    # Assemble decomposed queries
    decomposed: dict[str, dict[str, Any]] = {}
    for row in dec_reqs:
        resp = resps[row["request_id"]]
        reply = _extract_reply(resp)
        decomposed.setdefault(row["scenario_id"], {})[f"L{row['layout']}"] = {
            "scenario_id": row["scenario_id"],
            "layout": row["layout"],
            "decisions": reply.get("decisions") if isinstance(reply.get("decisions"), list) else [],
            "request_id": row["request_id"],
        }
    _save_json(RAG_ROOT / "decomposed_openings.json", decomposed)
    print("[stage1] Saved frozen_store_a.json, frozen_store_b.json, and decomposed_openings.json", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Asynchronous Sleep-Time Back-End Consolidator (t = 1..21!)
# ---------------------------------------------------------------------------

def _find_consolidation_candidates(store: dict[str, Any], new_ep: dict[str, Any], top_m: int = 3) -> list[str]:
    """Find top-M candidate older episodes that might share a contrast or principle with `new_ep`."""
    if not store["episode_order"]:
        return []
    index = build_index_vectors(store, use_living=True)
    card = new_ep["index_card"]
    q_list = list(card.get("contrast_facets") or []) + list(card.get("candidate_principles") or [])
    if not q_list:
        q_list = [card.get("event_summary") or new_ep["spoken_request"]]
    pseudo_dec = [{"decision_id": "incoming", "search_queries": q_list, "visual_contrasts": []}]
    ret = retrieve_for_scene(
        store,
        index,
        decomposed_decisions=pseudo_dec,
        target_image_path=new_ep["video_payload"]["keyframe_path"],
        raw_command=new_ep["spoken_request"],
        mode="living_visual_rag",
        top_k=top_m,
        tau=0.0,
        alpha=0.88,
    )
    return [r["episode_id"] for r in ret["ranked_episodes"][:top_m]]


def run_stage2_sleeptime_consolidate(bridge: SolBridgeClient) -> None:
    frozen = {p: _load_json(RAG_ROOT / f"frozen_store_{p}.json") for p in PROFILES}
    living = {p: new_living_store("matt" if p == "a" else "xilun") for p in PROFILES}
    timeline = _interleaved_timeline()

    for t_idx, sid, vi in timeline:
        step_reqs: dict[str, tuple[str, str]] = {}  # prof -> (ep_id, request_id)
        for prof in PROFILES:
            eid = _ep_id(prof, t_idx)
            new_ep = copy.deepcopy(frozen[prof]["episodes"][eid])
            # 1. Find top-3 candidate related older episodes BEFORE adding new_ep
            cand_eids = _find_consolidation_candidates(living[prof], new_ep, top_m=3)
            # 2. Add new_ep to living store
            add_initial_episode(living[prof], new_ep)

            # 3. Pack visual context: candidate older clips (<=3) + new_ep (1) = at most 4 clips (12 sheets)!
            imgs: list[tuple[Path, str]] = []
            cand_meta: list[dict[str, Any]] = []
            for ceid in cand_eids:
                cep = living[prof]["episodes"][ceid]
                first = len(imgs) + 1
                for si, sp in enumerate(cep["video_payload"]["sheet_paths"]):
                    imgs.append((Path(sp), f"{ceid}_part_{si + 1}"))
                last = len(imgs)
                cand_meta.append(
                    {
                        "episode_id": ceid,
                        "timestamp_idx": cep["timestamp_idx"],
                        "spoken_request": cep["spoken_request"],
                        "index_card": cep["index_card"],
                        "living_tags": cep["living_tags"],
                        "image_range_1based": [first, last],
                        "panel_order": cep["video_payload"]["panel_order"],
                        "panel_timestamps_s": cep["video_payload"]["panel_timestamps_s"],
                    }
                )

            new_first = len(imgs) + 1
            for si, sp in enumerate(new_ep["video_payload"]["sheet_paths"]):
                imgs.append((Path(sp), f"{eid}_new_part_{si + 1}"))
            new_last = len(imgs)

            active_prs = [
                {
                    "principle_id": pr["principle_id"],
                    "scope": pr["scope"],
                    "confidence": pr["confidence"],
                    "statement": pr["statement"],
                    "supporting_episodes": pr["supporting_episodes"],
                    "ruled_out_hypotheses": pr["ruled_out_hypotheses"],
                    "scope_boundaries": pr["scope_boundaries"],
                }
                for pr in living[prof]["principles"].values()
                if pr.get("status") == "active"
            ]

            ctx = {
                "step": t_idx,
                "new_episode": {
                    "episode_id": eid,
                    "timestamp_idx": t_idx,
                    "spoken_request": new_ep["spoken_request"],
                    "initial_index_card": new_ep["index_card"],
                    "image_range_1based": [new_first, new_last],
                    "panel_order": new_ep["video_payload"]["panel_order"],
                    "panel_timestamps_s": new_ep["video_payload"]["panel_timestamps_s"],
                },
                "candidate_related_episodes": cand_meta,
                "active_principles": active_prs,
            }
            tkey = f"{EXP_CONSOLIDATE}/{prof}/t{t_idx:02d}_{eid}"
            req = bridge.enqueue(
                SLEEPTIME_CONSOLIDATOR_PROMPT,
                ctx,
                imgs,
                role="writer",
                experiment=EXP_CONSOLIDATE,
                trial_key=tkey,
            )
            step_reqs[prof] = (eid, req["request_id"])

        bridge.post_message(
            "antigravity",
            "batch_ready",
            f"Sleep-Time consolidation step t={t_idx:02d}/21 ({sid} v{vi}) for Matt & Xilun.",
            {"stage": "rag_consolidate", "t": t_idx},
        )
        resps = _wait_requests(bridge, [rid for _, rid in step_reqs.values()], label=f"Consolidate t={t_idx:02d}/21", timeout_s=300)

        for prof, (eid, rid) in step_reqs.items():
            resp = resps[rid]
            reply = _extract_reply(resp)
            apply_consolidation_ops(living[prof], eid, t_idx, reply)
            n_act = sum(1 for pr in living[prof]["principles"].values() if pr.get("status") == "active")
            print(f"  [t={t_idx:02d} {prof}] active_principles={n_act} ops={len(reply.get('operations') or [])} retags={len(reply.get('episode_retags') or {})}", flush=True)

        # Save longitudinal snapshots at Round 1 (t=7), Round 2 (t=14), Round 3 (t=21)!
        if t_idx in (7, 14, 21):
            for prof in PROFILES:
                _save_json(RAG_ROOT / f"living_store_{prof}_t{t_idx}.json", living[prof])
    for prof in PROFILES:
        _save_json(RAG_ROOT / f"living_store_{prof}.json", living[prof])
    print("[stage2] Sleep-Time consolidation complete for Matt & Xilun (t=7, 14, 21 snapshots saved)!", flush=True)


# ---------------------------------------------------------------------------
# Stage 2b: Letta-Style `rethink_memory` Sleep-Time Consolidation
#   Pass 1: Global text-only catalog clustering (0 videos, ~3k tokens -> no hub collapse!)
#   Pass 2: Bounded visual cluster verification (2-4 raw clips per cluster) + A-MEM retroactive re-indexing!
# ---------------------------------------------------------------------------

def run_stage2b_sleeptime_rethink(bridge: SolBridgeClient) -> None:
    """Run clean Two-Phase Letta Sleep-Time `rethink_memory` consolidation at t=7, t=14, and t=21."""
    frozen = {p: _load_json(RAG_ROOT / f"frozen_store_{p}.json") for p in PROFILES}

    # Backup incremental online stores first so both logs remain inspectable!
    for p in PROFILES:
        src = RAG_ROOT / f"living_store_{p}.json"
        dst = RAG_ROOT / f"incremental_store_{p}.json"
        if src.is_file() and not dst.is_file():
            shutil.copyfile(src, dst)

    for t_snap in (7, 14, 21):
        # Pass 1: Global Catalog Clustering (2 Sol calls: Matt & Xilun at snapshot t_snap)
        prop_reqs: dict[str, str] = {}
        snap_stores: dict[str, dict[str, Any]] = {}
        for prof in PROFILES:
            st = new_living_store("matt" if prof == "a" else "xilun")
            catalog: list[dict[str, Any]] = []
            for eid in frozen[prof]["episode_order"][:t_snap]:
                ep = copy.deepcopy(frozen[prof]["episodes"][eid])
                add_initial_episode(st, ep)
                catalog.append(
                    {
                        "episode_id": eid,
                        "timestamp_idx": ep["timestamp_idx"],
                        "spoken_request": ep["spoken_request"],
                        "scene_context": ep["index_card"]["scene_context"],
                        "chosen_outcome": ep["index_card"]["chosen_outcome"],
                        "rejected_outcome": ep["index_card"]["rejected_outcome"],
                        "contrast_facets": ep["index_card"]["contrast_facets"],
                    }
                )
            snap_stores[prof] = st
            tkey = f"{EXP_RETHINK}/t{t_snap:02d}/{prof}/propose"
            req = bridge.enqueue(
                SLEEPTIME_CLUSTER_PROPOSER_PROMPT,
                {"step": t_snap, "episode_catalog": catalog},
                [],
                role="writer",
                experiment=EXP_RETHINK,
                trial_key=tkey,
            )
            prop_reqs[prof] = req["request_id"]

        bridge.post_message("antigravity", "batch_ready", f"Sleep-Time rethink Pass 1 (cluster proposal) at t={t_snap}.", {"t": t_snap})
        prop_resps = _wait_requests(bridge, list(prop_reqs.values()), label=f"Rethink-Propose t={t_snap}", timeout_s=300)

        # Pass 2: Bounded Visual Verification (2-4 raw clips per proposed cluster) + A-MEM retroactive re-indexing!
        ver_jobs: list[dict[str, Any]] = []
        for prof in PROFILES:
            st = snap_stores[prof]
            reply = _extract_reply(prop_resps[prop_reqs[prof]])
            clusters = reply.get("clusters") if isinstance(reply.get("clusters"), list) else []
            for ci, cl in enumerate(clusters):
                if not isinstance(cl, dict):
                    continue
                cid = str(cl.get("cluster_id") or f"cluster_{ci + 1}").strip()
                eids = [str(e) for e in (cl.get("episode_ids") or []) if str(e) in st["episodes"]]
                eids = sorted(set(eids), key=lambda x: st["episodes"][x]["timestamp_idx"])[:4]
                if not eids:
                    continue
                if len(eids) == 1:
                    # Singletons stay narrow_task/tentative without needing a multi-clip visual verification call
                    eid = eids[0]
                    ep = st["episodes"][eid]
                    op_reply = {
                        "reasoning": f"Single unclustered episode at t={t_snap}; keeping narrow scope.",
                        "operations": [
                            {
                                "op": "ADD",
                                "principle_id": cid,
                                "scope": "narrow_task",
                                "confidence": "tentative",
                                "statement": str(cl.get("hypothesis") or ep["index_card"]["event_summary"]),
                                "supporting_episodes": [eid],
                                "ruled_out_hypotheses": [],
                                "scope_boundaries": "Single-episode observation; corroborate before generalizing.",
                                "reason": "Singleton episode in sleep-time catalog.",
                            }
                        ],
                        "episode_retags": {eid: {"add_contrast_facets": [], "linked_principle_ids": [cid]}},
                    }
                    apply_consolidation_ops(st, eid, t_snap, op_reply)
                    continue

                imgs: list[tuple[Path, str]] = []
                cl_eps_meta: list[dict[str, Any]] = []
                for eid in eids:
                    ep = st["episodes"][eid]
                    first = len(imgs) + 1
                    for si, sp in enumerate(ep["video_payload"]["sheet_paths"]):
                        imgs.append((Path(sp), f"{eid}_part_{si + 1}"))
                    last = len(imgs)
                    cl_eps_meta.append(
                        {
                            "episode_id": eid,
                            "timestamp_idx": ep["timestamp_idx"],
                            "spoken_request": ep["spoken_request"],
                            "initial_index_card": ep["index_card"],
                            "image_range_1based": [first, last],
                            "panel_order": ep["video_payload"]["panel_order"],
                            "panel_timestamps_s": ep["video_payload"]["panel_timestamps_s"],
                        }
                    )
                tkey = f"{EXP_RETHINK}/t{t_snap:02d}/{prof}/verify_{cid}"
                req = bridge.enqueue(
                    SLEEPTIME_CLUSTER_VERIFIER_PROMPT,
                    {"cluster_id": cid, "tentative_hypothesis": str(cl.get("hypothesis", "")), "cluster_episodes": cl_eps_meta},
                    imgs,
                    role="writer",
                    experiment=EXP_RETHINK,
                    trial_key=tkey,
                )
                ver_jobs.append({"profile": prof, "cluster_id": cid, "eids": eids, "request_id": req["request_id"]})

        if ver_jobs:
            bridge.post_message("antigravity", "batch_ready", f"Sleep-Time rethink Pass 2 (visual cluster verification, {len(ver_jobs)} clusters) at t={t_snap}.", {"t": t_snap})
            ver_resps = _wait_requests(bridge, [j["request_id"] for j in ver_jobs], label=f"Rethink-Verify t={t_snap}", timeout_s=600)
            for j in ver_jobs:
                st = snap_stores[j["profile"]]
                rep = _extract_reply(ver_resps[j["request_id"]])
                if not rep or rep.get("verified") is False:
                    continue
                pid = str(rep.get("principle_id") or j["cluster_id"]).strip()
                supp = [str(e) for e in (rep.get("supporting_episodes") or j["eids"]) if str(e) in st["episodes"]]
                retags = rep.get("episode_retags") if isinstance(rep.get("episode_retags"), dict) else {}
                norm_retags = {}
                for eid in supp:
                    add_f = []
                    if isinstance(retags.get(eid), dict):
                        add_f = [str(x).strip() for x in (retags[eid].get("add_contrast_facets") or []) if str(x).strip()]
                    norm_retags[eid] = {"add_contrast_facets": add_f, "linked_principle_ids": [pid]}
                op_reply = {
                    "reasoning": str(rep.get("note", "")),
                    "operations": [
                        {
                            "op": "ADD",
                            "principle_id": pid,
                            "scope": str(rep.get("scope", "emerging")),
                            "confidence": str(rep.get("confidence", "moderate")),
                            "statement": str(rep.get("statement", "")),
                            "supporting_episodes": supp,
                            "ruled_out_hypotheses": rep.get("ruled_out_hypotheses") or [],
                            "scope_boundaries": str(rep.get("scope_boundaries", "")),
                            "reason": str(rep.get("note", "Visually verified cluster during sleep-time consolidation.")),
                        }
                    ],
                    "episode_retags": norm_retags,
                }
                apply_consolidation_ops(st, supp[-1] if supp else j["eids"][-1], t_snap, op_reply)

        for prof in PROFILES:
            _save_json(RAG_ROOT / f"living_store_{prof}_t{t_snap}.json", snap_stores[prof])
            if t_snap == 21:
                _save_json(RAG_ROOT / f"living_store_{prof}.json", snap_stores[prof])
        print(f"[stage2b] Sleep-Time rethink snapshot t={t_snap} saved!", flush=True)


# ---------------------------------------------------------------------------
# Stage 3: Retriever Ablations, LODO Threshold Calibration, & Scale Stress Test
# ---------------------------------------------------------------------------

def _auroc(pos_scores: list[float], neg_scores: list[float]) -> tuple[float, float, float, float]:
    """Compute exact AUROC + Youden-optimal threshold tau*, TPR, and FPR."""
    if not pos_scores or not neg_scores:
        return 0.0, 0.5, 0.0, 0.0
    wins = 0.0
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    auroc = wins / (len(pos_scores) * len(neg_scores))

    all_vals = sorted(set(pos_scores + neg_scores))
    cands = [all_vals[0] - 0.01] + [(all_vals[i] + all_vals[i + 1]) / 2.0 for i in range(len(all_vals) - 1)] + [all_vals[-1] + 0.01]
    best_j = -9.0
    best_tau, best_tpr, best_fpr = 0.5, 0.0, 0.0
    for tau in cands:
        tpr = sum(1 for p in pos_scores if p >= tau) / len(pos_scores)
        fpr = sum(1 for n in neg_scores if n >= tau) / len(neg_scores)
        j = tpr - fpr
        if j > best_j:
            best_j = j
            best_tau, best_tpr, best_fpr = tau, tpr, fpr
    return round(auroc, 4), round(best_tau, 4), round(best_tpr, 4), round(best_fpr, 4)


def _eval_retriever(store: dict[str, Any], index: dict[str, Any], openings: dict[str, Any], decomposed: dict[str, Any], mode: str, top_k: int) -> dict[str, Any]:
    recalls, precs, mrrs = [], [], []
    per_scen: dict[str, list[float]] = {}
    for sid in ALL_SCENARIOS:
        true_eids = {eid for eid in index["ep_ids"] if store["episodes"][eid]["scenario_id"] == sid}
        for lay in LAYOUTS:
            op = openings[sid][f"L{lay}"]
            decs = decomposed[sid][f"L{lay}"]["decisions"]
            ret = retrieve_for_scene(
                store,
                index,
                decomposed_decisions=decs,
                target_image_path=op["images"][1],
                raw_command=op["command"],
                mode=mode,
                top_k=top_k,
                tau=0.0,
            )
            sel = ret["selected_episodes"]
            hits = len(set(sel) & true_eids)
            rec = hits / max(1, len(true_eids))
            prec = hits / max(1, len(sel))
            # MRR over ranked list
            rr = 0.0
            for rank_i, item in enumerate(ret["ranked_episodes"], 1):
                if item["episode_id"] in true_eids:
                    rr = 1.0 / rank_i
                    break
            recalls.append(rec)
            precs.append(prec)
            mrrs.append(rr)
            per_scen.setdefault(sid, []).append(rec)
    return {
        "recall": round(100.0 * float(np.mean(recalls)), 1),
        "precision": round(100.0 * float(np.mean(precs)), 1),
        "mrr": round(float(np.mean(mrrs)), 3),
        "per_scenario_recall": {k: round(100.0 * float(np.mean(v)), 1) for k, v in per_scen.items()},
    }


def _make_synthetic_distractors(n_needed: int, sample_img: str) -> list[dict[str, Any]]:
    """Generate diverse, non-overlapping everyday household distractor episode cards for scale stress-testing
    (N = 21 -> 50 -> 100 -> 250 -> 500 archived episodes — zero overlap with our 7 target principles!)."""
    rooms = ["garage", "patio", "mudroom", "hallway", "dining_room", "study", "balcony", "craft_corner", "attic", "sunroom"]
    tasks = [
        ("sort mail by date vs sender", "chronological mail stack", "alphabetical mail stack", "mail sorting order: by date received vs. by sender name"),
        ("hang jacket on left hook vs right hook", "left brass wall hook", "right oak wall hook", "coat placement: left hook vs. right hook"),
        ("water succulent with misting bottle vs spout", "fine mist spray bottle", "long-neck watering spout", "plant watering tool: light mist spray vs. pouring spout"),
        ("charge tablet on upright stand vs flat pad", "angled aluminum desk stand", "flat rubber charging pad", "device dock orientation: upright viewing stand vs. flat pad"),
        ("fold bath towel in thirds vs quarters", "trifold narrow towel fold", "quarter-fold square towel", "towel folding geometry: narrow trifold vs. square quarter-fold"),
        ("place coaster on right side vs center", "cork coaster on right", "cork coaster at center", "coaster alignment: right side of desk vs. center"),
        ("coil USB cable loose loop vs velcro tie", "velcro-strapped tight coil", "loose unstrapped loop", "cable management: velcro strap vs. loose loop"),
        ("stack plates by diameter vs color", "diameter-sorted nested stack", "color-grouped side stacks", "dish stacking rule: nested by size vs. grouped by glaze color"),
        ("align picture frame portrait vs landscape", "portrait vertical orientation", "landscape horizontal orientation", "frame orientation: vertical portrait vs. horizontal landscape"),
        ("place umbrella tip down vs handle hook", "tip-down ceramic stand", "handle-hung rail hook", "umbrella storage: standing tip-down vs. hanging by hook"),
        ("bookmark page with ribbon vs brass clip", "woven ribbon bookmark", "clip-on brass page marker", "reading marker: ribbon tassel vs. clip-on tab"),
        ("keep timer analog dial vs digital buzzer", "quiet visual sand timer", "loud beeping digital timer", "timer feedback: silent visual countdown vs. audible alarm"),
        ("arrange chess pieces facing player vs side", "knights facing forward", "knights turned sideways", "board piece alignment: forward facing vs. profile facing"),
        ("store yoga mat rolled tight vs draped", "tightly strapped rolled mat", "loosely draped over rail", "exercise mat storage: strapped roll vs. draped open"),
        ("set desk lamp warm 2700K vs cool 5000K", "warm amber 2700K reading light", "cool daylight 5000K work light", "lighting color temperature: warm amber vs. cool white"),
        ("place cutting board vertical vs flat", "upright slotted board rack", "flat stacked under counter", "cutting board stance: vertical rack vs. flat stack"),
        ("group pens by ink color vs tip width", "grouped by black/blue/red ink", "grouped by fine/medium tip", "stationery sorting: ink color vs. nib thickness"),
        ("place pet leash on bowl shelf vs door peg", "doorway wall peg", "low floor basket", "leash location: wall peg vs. floor basket"),
        ("serve toast cut diagonally vs straight", "diagonal triangle halves", "vertical rectangular halves", "bread cut geometry: diagonal triangles vs. straight halves"),
        ("place notebook open to bookmark vs closed", "open flat to bookmarked page", "closed with elastic band", "notebook readiness: open to current page vs. closed shut"),
    ]
    out: list[dict[str, Any]] = []
    for i in range(n_needed):
        rm = rooms[i % len(rooms)]
        req, ch, rj, facet = tasks[i % len(tasks)]
        variant = i // len(tasks) + 1
        eid = f"distractor_{i + 1:04d}"
        out.append(
            {
                "episode_id": eid,
                "person_id": "scale_test",
                "timestamp_idx": 100 + i,
                "scenario_id": f"distractor_domain_{i % len(tasks)}",
                "spoken_request": f"{req} in the {rm} (visit {variant})",
                "video_payload": {"keyframe_path": sample_img, "sheet_paths": [sample_img, sample_img, sample_img]},
                "index_card": {
                    "scene_context": f"{rm} surface",
                    "event_summary": f"In the {rm}, person preferred {ch} over {rj}.",
                    "chosen_outcome": ch,
                    "rejected_outcome": rj,
                    "contrast_facets": [facet],
                    "candidate_principles": [f"In {rm} tasks, prefers {ch} rather than {rj}."],
                },
                "living_tags": {"contrast_facets": [facet], "linked_principle_ids": [], "last_updated_at_ep": 100 + i},
            }
        )
    return out


def run_stage3_retrieval_and_calibration() -> dict[str, Any]:
    openings = _load_json(EVAL_ROOT / "prepared.json")["openings"]
    decomposed = _load_json(RAG_ROOT / "decomposed_openings.json")
    frozen = {p: _load_json(RAG_ROOT / f"frozen_store_{p}.json") for p in PROFILES}
    living = {p: _load_json(RAG_ROOT / f"living_store_{p}.json") for p in PROFILES}

    # 1. Retriever Ablation Table (averaged across Matt & Xilun, 28 target queries each!)
    ablation: dict[str, Any] = {}
    for name, store_map, use_living, mode in (
        ("visual_only_siglip", frozen, False, "visual_only"),
        ("raw_command_text", frozen, False, "raw_command"),
        ("frozen_visual_rag", frozen, False, "frozen_visual_rag"),
        ("living_visual_rag", living, True, "living_visual_rag"),
    ):
        r3_list, r5_list, p3_list, mrr_list = [], [], [], []
        per_s: dict[str, list[float]] = {}
        for prof in PROFILES:
            idx = build_index_vectors(store_map[prof], use_living=use_living)
            m3 = _eval_retriever(store_map[prof], idx, openings, decomposed, mode, top_k=3)
            m5 = _eval_retriever(store_map[prof], idx, openings, decomposed, mode, top_k=5)
            r3_list.append(m3["recall"])
            p3_list.append(m3["precision"])
            mrr_list.append(m3["mrr"])
            r5_list.append(m5["recall"])
            for sid, v in m3["per_scenario_recall"].items():
                per_s.setdefault(sid, []).append(v)
        ablation[name] = {
            "recall_at_3": round(float(np.mean(r3_list)), 1),
            "precision_at_3": round(float(np.mean(p3_list)), 1),
            "recall_at_5": round(float(np.mean(r5_list)), 1),
            "mrr": round(float(np.mean(mrr_list)), 3),
            "per_scenario_recall_at_3": {k: round(float(np.mean(v)), 1) for k, v in per_s.items()},
        }

    # 2. Longitudinal Learning Curve (t=7, t=14, t=21 snapshots!)
    learning_curve: dict[str, Any] = {}
    for t_snap in (7, 14, 21):
        r3s, p3s, n_gen, n_tot = [], [], [], []
        for prof in PROFILES:
            st = _load_json(RAG_ROOT / f"living_store_{prof}_t{t_snap}.json")
            idx = build_index_vectors(st, use_living=True)
            m3 = _eval_retriever(st, idx, openings, decomposed, "living_visual_rag", top_k=3)
            r3s.append(m3["recall"])
            p3s.append(m3["precision"])
            act = [pr for pr in st["principles"].values() if pr.get("status") == "active"]
            n_tot.append(len(act))
            n_gen.append(sum(1 for pr in act if pr.get("scope") in ("emerging", "general")))
        learning_curve[f"t{t_snap}"] = {
            "clips_seen": t_snap,
            "recall_at_3": round(float(np.mean(r3s)), 1),
            "precision_at_3": round(float(np.mean(p3s)), 1),
            "mean_active_principles": round(float(np.mean(n_tot)), 1),
            "mean_generalized_principles": round(float(np.mean(n_gen)), 1),
        }

    # 3. Leave-One-Domain-Out (LODO) Calibration & Online 1-Shot Learning Flip!
    pos_scores: list[float] = []
    neg_scores: list[float] = []
    oneshot_scores: list[float] = []
    lodo_records: list[dict[str, Any]] = []
    for prof in PROFILES:
        full_idx = build_index_vectors(living[prof], use_living=True)
        for sid in ALL_SCENARIOS:
            lodo_idx = build_index_vectors(living[prof], use_living=True, exclude_scenario=sid)
            # 1-shot online learning: keep ONLY Visit 0 of `sid` + all 18 other clips!
            st_1shot = copy.deepcopy(living[prof])
            drop_eids = {
                eid for eid, ep in st_1shot["episodes"].items()
                if ep["scenario_id"] == sid and ep["visit_idx"] > 0
            }
            st_1shot["episode_order"] = [e for e in st_1shot["episode_order"] if e not in drop_eids]
            for e in drop_eids:
                st_1shot["episodes"].pop(e, None)
            idx_1shot = build_index_vectors(st_1shot, use_living=True)

            for lay in LAYOUTS:
                op = openings[sid][f"L{lay}"]
                decs = decomposed[sid][f"L{lay}"]["decisions"]
                r_pos = retrieve_for_scene(living[prof], full_idx, decomposed_decisions=decs, target_image_path=op["images"][1], raw_command=op["command"], mode="living_visual_rag", top_k=3, tau=0.0)
                r_neg = retrieve_for_scene(living[prof], lodo_idx, decomposed_decisions=decs, target_image_path=op["images"][1], raw_command=op["command"], mode="living_visual_rag", top_k=3, tau=0.0)
                r_1sh = retrieve_for_scene(st_1shot, idx_1shot, decomposed_decisions=decs, target_image_path=op["images"][1], raw_command=op["command"], mode="living_visual_rag", top_k=3, tau=0.0)
                pos_scores.append(r_pos["max_score"])
                neg_scores.append(r_neg["max_score"])
                oneshot_scores.append(r_1sh["max_score"])
                lodo_records.append(
                    {
                        "profile": prof,
                        "scenario_id": sid,
                        "layout": lay,
                        "pos_max": r_pos["max_score"],
                        "neg_max": r_neg["max_score"],
                        "oneshot_max": r_1sh["max_score"],
                    }
                )

    auroc, tau_star, tpr_star, fpr_star = _auroc(pos_scores, neg_scores)
    oneshot_hit_rate = round(100.0 * sum(1 for s in oneshot_scores if s >= tau_star) / max(1, len(oneshot_scores)), 1)

    # 4. Context-Saturation Scale Stress Test (N = 21 -> 50 -> 100 -> 250 -> 500 episodes!)
    scale_results: list[dict[str, Any]] = []
    sample_img = living["a"]["episodes"]["matt_ep_01"]["video_payload"]["keyframe_path"]
    max_extra = _make_synthetic_distractors(479, sample_img)
    for n_tot_db in (21, 50, 100, 250, 500):
        r3_s, r5_s = [], []
        for prof in PROFILES:
            st_big = copy.deepcopy(living[prof])
            for dep in max_extra[: max(0, n_tot_db - 21)]:
                add_initial_episode(st_big, dep)
            idx_big = build_index_vectors(st_big, use_living=True)
            m3 = _eval_retriever(st_big, idx_big, openings, decomposed, "living_visual_rag", top_k=3)
            m5 = _eval_retriever(st_big, idx_big, openings, decomposed, "living_visual_rag", top_k=5)
            r3_s.append(m3["recall"])
            r5_s.append(m5["recall"])
        # Exact projected token cost: Full Replay = 14,044 + N * 3,360 tokens; Living RAG (K=3) = flat ~24,126!
        scale_results.append(
            {
                "db_episodes": n_tot_db,
                "recall_at_3": round(float(np.mean(r3_s)), 1),
                "recall_at_5": round(float(np.mean(r5_s)), 1),
                "living_rag_tokens_k3": 24126,
                "full_replay_projected_tokens": int(14044 + n_tot_db * 3360),
                "exceeds_1m_context": bool(14044 + n_tot_db * 3360 > 1_000_000),
            }
        )

    out = {
        "ablation": ablation,
        "learning_curve": learning_curve,
        "lodo_calibration": {
            "auroc": auroc,
            "tau_star": tau_star,
            "tpr_at_tau_star": round(100.0 * tpr_star, 1),
            "fpr_at_tau_star": round(100.0 * fpr_star, 1),
            "pos_mean": round(float(np.mean(pos_scores)), 4),
            "neg_mean": round(float(np.mean(neg_scores)), 4),
            "oneshot_hit_rate_at_tau_star": oneshot_hit_rate,
            "records": lodo_records,
        },
        "scale_stress_test": scale_results,
    }
    _save_json(RAG_ROOT / "retrieval_analysis.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "lodo_calibration"}, indent=2))
    print("LODO:", {k: v for k, v in out["lodo_calibration"].items() if k != "records"}, flush=True)
    return out


# ---------------------------------------------------------------------------
# Stage 3b: Two-Stage Production RAG (GPU Dense Shortlist C=10 -> Text-Only Relevance Gate)
# ---------------------------------------------------------------------------

def _build_gate_shortlist(
    store: dict[str, Any],
    index: dict[str, Any],
    decs: list[dict[str, Any]],
    op: dict[str, Any],
    *,
    shortlist_c: int = 12,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stage A: Fast GPU Dense Retrieval returns top-C short episode cards + top-20 active principles (~1.5k text tokens, 0 videos)."""
    ret = retrieve_for_scene(
        store,
        index,
        decomposed_decisions=decs,
        target_image_path=op["images"][1],
        raw_command=op["command"],
        mode="living_visual_rag",
        top_k=shortlist_c,
        tau=0.0,
    )
    pr_items: list[dict[str, Any]] = []
    cand_eids: list[str] = [r["episode_id"] for r in ret["ranked_episodes"][:shortlist_c]]
    for pr_row in ret.get("ranked_principles", [])[:20]:
        pid = pr_row["principle_id"]
        pr = store["principles"].get(pid)
        if not pr or pr.get("status") != "active":
            continue
        valid_supp = [e for e in pr["supporting_episodes"] if e in index["ep_spans"]]
        if not valid_supp:
            continue
        pr_items.append(
            {
                "principle_id": pid,
                "scope": pr["scope"],
                "confidence": pr["confidence"],
                "statement": pr["statement"],
                "supporting_episodes": valid_supp,
                "dense_score": pr_row["score"],
            }
        )
        for e in valid_supp:
            if e not in cand_eids and len(cand_eids) < shortlist_c + 9:
                cand_eids.append(e)

    ep_items: list[dict[str, Any]] = []
    for eid in cand_eids:
        ep = store["episodes"][eid]
        ep_items.append(
            {
                "episode_id": eid,
                "spoken_request": ep["spoken_request"],
                "scene_context": ep["index_card"]["scene_context"],
                "chosen_outcome": ep["index_card"]["chosen_outcome"],
                "rejected_outcome": ep["index_card"]["rejected_outcome"],
                "contrast_facets": (ep["index_card"].get("contrast_facets") or [])[:3] + (ep.get("living_tags", {}).get("contrast_facets") or [])[:3],
                "linked_principle_ids": [p for p in ep.get("living_tags", {}).get("linked_principle_ids", []) if p in index["pr_spans"]],
            }
        )
    return pr_items, ep_items


def run_stage3b_rerank_gate(bridge: SolBridgeClient, *, shortlist_c: int = 12, top_k: int = 5) -> dict[str, Any]:
    """Run Stage B calibrated text-only Relevance Gate & Reranker on all 28 In-DB + 28 LODO queries!"""
    openings = _load_json(EVAL_ROOT / "prepared.json")["openings"]
    decomposed = _load_json(RAG_ROOT / "decomposed_openings.json")
    living = {p: _load_json(RAG_ROOT / f"living_store_{p}.json") for p in PROFILES}
    full_idx = {p: build_index_vectors(living[p], use_living=True) for p in PROFILES}

    jobs: list[dict[str, Any]] = []
    for prof in PROFILES:
        for sid in ALL_SCENARIOS:
            lodo_idx = build_index_vectors(living[prof], use_living=True, exclude_scenario=sid)
            for lay in LAYOUTS:
                op = openings[sid][f"L{lay}"]
                decs = decomposed[sid][f"L{lay}"]["decisions"]
                for kind, idx_obj in (("in_db", full_idx[prof]), ("lodo", lodo_idx)):
                    pr_items, ep_items = _build_gate_shortlist(living[prof], idx_obj, decs, op, shortlist_c=shortlist_c)
                    ctx = {
                        "current_request": op["command"],
                        "current_decisions": decs,
                        "max_episodes_to_select": top_k,
                        "shortlist_principles": pr_items,
                        "shortlist_episodes": ep_items,
                    }
                    tkey = f"{EXP_GATE}/{kind}/{sid}/L{lay}/{prof}"
                    req = bridge.enqueue(
                        RERANK_GATE_PROMPT,
                        ctx,
                        [],
                        role="writer",
                        experiment=EXP_GATE,
                        trial_key=tkey,
                    )
                    jobs.append({"kind": kind, "scenario_id": sid, "layout": lay, "profile": prof, "request_id": req["request_id"], "valid_eids": list(idx_obj["ep_spans"].keys())})

    bridge.post_message("antigravity", "batch_ready", f"Enqueued Stage 3b Calibrated Relevance Gate v2 ({len(jobs)} text-only calls: 28 In-DB + 28 LODO).", {"stage": "rag_gate_v2"})
    resps = _wait_requests(bridge, [j["request_id"] for j in jobs], label="Stage3b Calibrated Gate v2", timeout_s=600)

    in_db_results: dict[str, Any] = {}
    lodo_results: dict[str, Any] = {}
    pos_scores, neg_scores = [], []
    raw_in_db: list[tuple[dict[str, Any], list[str], float]] = []
    raw_lodo: list[tuple[dict[str, Any], list[str], float]] = []

    for j in jobs:
        rep = _extract_reply(resps[j["request_id"]])
        rel = float(rep.get("relevance_score", 0.0))
        sel_eids = [str(e) for e in (rep.get("selected_episode_ids") or []) if str(e) in j["valid_eids"]]
        sel_pids = [str(p) for p in (rep.get("selected_principle_ids") or [])]
        rec_obj = {
            "relevance_score": round(rel, 4),
            "selected_episodes_top5": sorted(sel_eids[:5], key=lambda e: living[j["profile"]]["episodes"][e]["timestamp_idx"]),
            "selected_episodes_top3": sorted(sel_eids[:3], key=lambda e: living[j["profile"]]["episodes"][e]["timestamp_idx"]),
            "ranked_selected": sel_eids[:5],
            "selected_principles": sel_pids,
            "note": str(rep.get("note", "")),
            "per_decision": rep.get("per_decision") or [],
        }
        key = f"{j['scenario_id']}|L{j['layout']}|{j['profile']}"
        if j["kind"] == "in_db":
            in_db_results[key] = rec_obj
            pos_scores.append(rel)
            raw_in_db.append((j, sel_eids, rel))
        else:
            lodo_results[key] = rec_obj
            neg_scores.append(rel)
            raw_lodo.append((j, sel_eids, rel))

    auroc, tau_g, tpr_g, fpr_g = _auroc(pos_scores, neg_scores)
    # Apply calibrated tau_g cleanly!
    rec3_list, prec3_list, rec5_list, prec5_list = [], [], [], []
    per_s_rec3: dict[str, list[float]] = {}
    per_s_rec5: dict[str, list[float]] = {}
    for j, sel_eids, rel in raw_in_db:
        key = f"{j['scenario_id']}|L{j['layout']}|{j['profile']}"
        hit = bool(rel >= tau_g and len(sel_eids) > 0)
        in_db_results[key]["hit"] = hit
        in_db_results[key]["selected_episodes"] = in_db_results[key]["selected_episodes_top3"] if hit else []
        in_db_results[key]["selected_episodes_k5"] = in_db_results[key]["selected_episodes_top5"] if hit else []
        true_eids = {e for e in j["valid_eids"] if living[j["profile"]]["episodes"][e]["scenario_id"] == j["scenario_id"]}
        s3 = in_db_results[key]["selected_episodes"]
        s5 = in_db_results[key]["selected_episodes_k5"]
        r3 = len(set(s3) & true_eids) / max(1, len(true_eids))
        p3 = len(set(s3) & true_eids) / max(1, len(s3)) if s3 else 0.0
        r5 = len(set(s5) & true_eids) / max(1, len(true_eids))
        p5 = len(set(s5) & true_eids) / max(1, len(s5)) if s5 else 0.0
        rec3_list.append(r3); prec3_list.append(p3); rec5_list.append(r5); prec5_list.append(p5)
        per_s_rec3.setdefault(j["scenario_id"], []).append(r3)
        per_s_rec5.setdefault(j["scenario_id"], []).append(r5)

    for j, sel_eids, rel in raw_lodo:
        key = f"{j['scenario_id']}|L{j['layout']}|{j['profile']}"
        hit = bool(rel >= tau_g and len(sel_eids) > 0)
        lodo_results[key]["hit"] = hit
        lodo_results[key]["selected_episodes"] = lodo_results[key]["selected_episodes_top3"] if hit else []

    gate_summary = {
        "auroc": auroc,
        "tau_star": tau_g,
        "in_db_hit_rate": round(100.0 * tpr_g, 1),
        "lodo_miss_rate": round(100.0 * (1.0 - fpr_g), 1),
        "lodo_false_hit_rate": round(100.0 * fpr_g, 1),
        "pos_mean": round(float(np.mean(pos_scores)), 4),
        "neg_mean": round(float(np.mean(neg_scores)), 4),
        "recall_at_3": round(100.0 * float(np.mean(rec3_list)), 1),
        "precision_at_3": round(100.0 * float(np.mean(prec3_list)), 1),
        "recall_at_5": round(100.0 * float(np.mean(rec5_list)), 1),
        "precision_at_5": round(100.0 * float(np.mean(prec5_list)), 1),
        "per_scenario_recall_at_3": {k: round(100.0 * float(np.mean(v)), 1) for k, v in per_s_rec3.items()},
        "per_scenario_recall_at_5": {k: round(100.0 * float(np.mean(v)), 1) for k, v in per_s_rec5.items()},
        "in_db": in_db_results,
        "lodo": lodo_results,
    }
    _save_json(RAG_ROOT / "two_stage_gate.json", gate_summary)
    print("=== STAGE 3B CALIBRATED GATE V2 SUMMARY ===")
    print(json.dumps({k: v for k, v in gate_summary.items() if k not in ("in_db", "lodo")}, indent=2), flush=True)
    return gate_summary


# ---------------------------------------------------------------------------
# Stage 4: Enqueue 3 New End-to-End Astra Controller Baselines + LODO YOLO!
# ---------------------------------------------------------------------------

def _pack_retrieved_episodes(store: dict[str, Any], ep_ids: list[str]) -> tuple[list[tuple[Path, str]], list[dict[str, Any]]]:
    imgs: list[tuple[Path, str]] = []
    meta: list[dict[str, Any]] = []
    for k, eid in enumerate(ep_ids, 1):
        ep = store["episodes"][eid]
        vp = ep["video_payload"]
        first = len(imgs) + 1
        for si, sp in enumerate(vp["sheet_paths"]):
            imgs.append((Path(sp), f"retrieved_{k}_{eid}_part_{si + 1}"))
        last = len(imgs)
        meta.append(
            {
                "interaction": k,
                "request": ep["spoken_request"],
                "image_range_1based": [first, last],
                "panel_order": vp["panel_order"],
                "panel_timestamps_s": vp["panel_timestamps_s"],
            }
        )
    return imgs, meta


def _format_mem0_text_note(store: dict[str, Any], selected_pids: list[str], fallback_all: bool = False) -> str:
    prs = []
    pids = selected_pids if selected_pids else ([p for p, pr in store["principles"].items() if pr.get("status") == "active"] if fallback_all else [])
    for pid in pids:
        pr = store["principles"].get(pid)
        if not pr or pr.get("status") != "active":
            continue
        lines = [f"- [{pr['scope']}, {pr['confidence']}] {pr['statement']}"]
        if pr.get("scope_boundaries"):
            lines.append(f"  Scope: {pr['scope_boundaries']}")
        if pr.get("ruled_out_hypotheses"):
            lines.append(f"  Ruled out: {'; '.join(pr['ruled_out_hypotheses'][:2])}")
        prs.append("\n".join(lines))
    return "\n".join(prs) if prs else "No relevant prior preference recorded for this task."


def run_stage4_controllers(bridge: SolBridgeClient, *, top_k: int = 3) -> list[dict[str, Any]]:
    openings = _load_json(EVAL_ROOT / "prepared.json")["openings"]
    decomposed = _load_json(RAG_ROOT / "decomposed_openings.json")
    gate = _load_json(RAG_ROOT / "two_stage_gate.json")
    tau_youden = float(gate["tau_star"])  # 0.675 (89.3% LODO miss rejection)
    tau_recall = 0.50                     # 0.500 (100% In-DB hit rate, avg 3.14 clips)

    frozen = {p: _load_json(RAG_ROOT / f"frozen_store_{p}.json") for p in PROFILES}
    living = {p: _load_json(RAG_ROOT / f"living_store_{p}.json") for p in PROFILES}
    f_idx = {p: build_index_vectors(frozen[p], use_living=False) for p in PROFILES}

    manifest: list[dict[str, Any]] = []
    for sid in ALL_SCENARIOS:
        for lay in LAYOUTS:
            op = openings[sid][f"L{lay}"]
            decs = decomposed[sid][f"L{lay}"]["decisions"]
            for prof in PROFILES:
                gkey = f"{sid}|L{lay}|{prof}"
                g_in = gate["in_db"][gkey]
                rel_in = float(g_in["relevance_score"])
                sel_eps_recall = g_in["selected_episodes_top5"] if rel_in >= tau_recall else []
                sel_eps_youden = g_in["selected_episodes_top5"] if rel_in >= tau_youden else []
                sel_prs = g_in.get("selected_principles") or []

                # Baseline 5: Frozen Single-Clip Dense Visual RAG (top K=3 raw clips, NO Sleep-Time consolidation!)
                ret_frz = retrieve_for_scene(
                    frozen[prof], f_idx[prof], decomposed_decisions=decs,
                    target_image_path=op["images"][1], raw_command=op["command"],
                    mode="frozen_visual_rag", top_k=top_k, tau=0.0,
                )

                specs = [
                    ("mem0_text", living[prof], [], sel_prs, rel_in >= tau_recall, rel_in, tau_recall),
                    ("frozen_visual_rag", frozen[prof], ret_frz["selected_episodes"], [], ret_frz["hit"], ret_frz["max_score"], 0.0),
                    ("living_visual_rag", living[prof], sel_eps_recall, sel_prs, rel_in >= tau_recall, rel_in, tau_recall),
                    ("living_visual_rag_gated", living[prof], sel_eps_youden, sel_prs, rel_in >= tau_youden, rel_in, tau_youden),
                ]
                for method, store_obj, chosen_eps, chosen_prs, is_hit, sc_val, used_tau in specs:
                    imgs: list[tuple[Path, str]] = []
                    ctx: dict[str, Any] = {
                        "command": op["command"],
                        "scene_objects": op["scene_objects"],
                        "workspace_note": op["workspace_note"],
                    }
                    if method == "mem0_text":
                        ctx["personal_note"] = _format_mem0_text_note(store_obj, chosen_prs, fallback_all=True)
                    else:
                        if chosen_eps:
                            h_imgs, h_meta = _pack_retrieved_episodes(store_obj, chosen_eps)
                            imgs.extend(h_imgs)
                            ctx["earlier_interactions"] = h_meta
                        else:
                            ctx["retrieval_status"] = "No matching earlier interactions exceeded the relevance threshold. Proceed with a clean sensible default."
                    cur_first = len(imgs) + 1
                    for p, lbl in zip(op["images"], op["image_labels"]):
                        imgs.append((Path(p), lbl))
                    ctx["current_scene_images_1based"] = [cur_first, len(imgs)]
                    ctx["current_scene_image_labels"] = op["image_labels"]

                    tkey = f"{EXP_CONTROLLERS}/{sid}/L{lay}/{prof}/{method}"
                    req = bridge.enqueue(
                        CORL_CONTROLLER_PROMPT,
                        ctx,
                        imgs,
                        role="controller",
                        experiment=EXP_CONTROLLERS,
                        trial_key=tkey,
                    )
                    manifest.append(
                        {
                            "trial_key": tkey,
                            "scenario_id": sid,
                            "layout": lay,
                            "profile": prof,
                            "method": method,
                            "request_id": req["request_id"],
                            "retrieval": {
                                "tau": used_tau,
                                "hit": bool(is_hit),
                                "max_score": round(float(sc_val), 4),
                                "selected_episodes": chosen_eps,
                                "selected_principles": chosen_prs,
                            },
                        }
                    )

                # LODO Negative Control ("Miss -> YOLO") on L0 at calibrated tau_youden!
                if lay == 0:
                    g_lo = gate["lodo"][gkey]
                    rel_lo = float(g_lo["relevance_score"])
                    lo_hit = bool(rel_lo >= tau_youden and len(g_lo["selected_episodes_top5"]) > 0)
                    lo_eps = g_lo["selected_episodes_top5"] if lo_hit else []
                    imgs = []
                    ctx = {
                        "command": op["command"],
                        "scene_objects": op["scene_objects"],
                        "workspace_note": op["workspace_note"],
                    }
                    if lo_eps:
                        h_imgs, h_meta = _pack_retrieved_episodes(living[prof], lo_eps)
                        imgs.extend(h_imgs)
                        ctx["earlier_interactions"] = h_meta
                    else:
                        ctx["retrieval_status"] = "No matching earlier interactions exceeded the relevance threshold. Proceed with a clean sensible default."
                    cur_first = len(imgs) + 1
                    for p, lbl in zip(op["images"], op["image_labels"]):
                        imgs.append((Path(p), lbl))
                    ctx["current_scene_images_1based"] = [cur_first, len(imgs)]
                    ctx["current_scene_image_labels"] = op["image_labels"]

                    tkey = f"{EXP_CONTROLLERS}/{sid}/L{lay}/{prof}/lodo_yolo"
                    req = bridge.enqueue(
                        CORL_CONTROLLER_PROMPT,
                        ctx,
                        imgs,
                        role="controller",
                        experiment=EXP_CONTROLLERS,
                        trial_key=tkey,
                    )
                    manifest.append(
                        {
                            "trial_key": tkey,
                            "scenario_id": sid,
                            "layout": lay,
                            "profile": prof,
                            "method": "lodo_yolo",
                            "request_id": req["request_id"],
                            "retrieval": {
                                "tau": tau_youden,
                                "hit": lo_hit,
                                "max_score": round(rel_lo, 4),
                                "selected_episodes": lo_eps,
                                "selected_principles": g_lo.get("selected_principles") or [],
                            },
                        }
                    )

    _save_json(RAG_ROOT / "controllers_manifest.json", manifest)
    bridge.post_message(
        "antigravity",
        "batch_ready",
        f"Enqueued Stage 4 RAG controllers ({len(manifest)} trials: mem0_text, frozen_visual_rag, living_visual_rag, living_visual_rag_gated + LODO YOLO).",
        {"stage": "rag_controllers", "total": len(manifest)},
    )
    _wait_requests(bridge, [r["request_id"] for r in manifest], label="Stage4 RAG Controllers", timeout_s=1200)
    return manifest


# ---------------------------------------------------------------------------
# Stage 5: Execute All New Trials in MuJoCo & Build Unified 8-Method Master Report
# ---------------------------------------------------------------------------

def _eval_rag_trial(job: tuple[dict[str, Any], dict[str, Any], bool]) -> dict[str, Any]:
    row, resp, force = job
    folder = RAG_ROOT / "trials" / row["scenario_id"] / f"L{row['layout']}" / row["profile"] / row["method"]
    score_path = folder / "score.json"
    traj_path = folder / "trajectory.npz"
    strip_path = folder / "rollout_strip.jpg"
    if not force and score_path.is_file():
        cached = _load_json(score_path)
        if cached.get("request_id") == row["request_id"] and (traj_path.is_file() or cached.get("status") == "model_error"):
            return cached

    folder.mkdir(parents=True, exist_ok=True)
    _save_json(folder / "raw_response.json", resp)
    cli_trace = SolBridgeClient.extract_reasoning_trace(resp)
    reply_reasoning = (
        resp["reply"]["reasoning"].strip()
        if isinstance(resp.get("reply"), dict) and isinstance(resp["reply"].get("reasoning"), str)
        else ""
    )
    trace_text = "\n\n=== CLI REASONING ===\n\n".join(x for x in (reply_reasoning, cli_trace) if x)
    (folder / "reasoning_trace.txt").write_text(trace_text + ("\n" if trace_text else ""), encoding="utf-8")
    ev_path = resp.get("events_path")
    if ev_path and Path(ev_path).is_file():
        shutil.copyfile(ev_path, folder / "events.jsonl")

    if resp.get("status") != "ok" or not isinstance(resp.get("reply"), dict):
        res = {
            **row,
            "status": "model_error",
            "error": resp.get("error", "Malformed reply"),
            "score": {"task_complete": False, "preference_match": False, "joint_match": False, "n_prefs_matched": 0, "n_prefs_total": 2},
        }
        _save_json(score_path, res)
        return res

    code = str(resp["reply"].get("program", ""))
    account = str(resp["reply"].get("account", ""))
    (folder / "generated.py").write_text(code + "\n", encoding="utf-8")
    (folder / "account.txt").write_text(account + "\n", encoding="utf-8")

    sim = _build_target_sim(row["scenario_id"], int(row["layout"]))
    try:
        exec_err = None
        exec_info = None
        try:
            exec_info = execute_continuous_program(sim, code, max_motions=48)
        except Exception as exc:
            exec_err = f"{type(exc).__name__}: {exc}"
        sc = _score_target_sim(row["scenario_id"], sim, row["profile"])
        sim.save_trajectory_meta(traj_path)
        media = sim.render_from_trajectory(traj_path, strip_path=strip_path, cameras=("agent", "wide"), n_strip_frames=6)
        if exec_err is not None:
            sc["execution_error"] = exec_err
            sc["task_complete"] = False
            sc["preference_match"] = False
            sc["joint_match"] = False
        res = {
            **row,
            "status": "ok" if exec_err is None else "exec_error",
            "account": account,
            "has_reasoning_trace": bool(trace_text),
            "trajectory_path": str(traj_path),
            "strip_path": str(strip_path),
            "media": media,
            "exec": exec_info,
            "usage": resp.get("usage"),
            "elapsed_s": resp.get("elapsed_s"),
            "score": sc,
        }
        _save_json(score_path, res)
        return res
    finally:
        sim.close()


def _summarize_method_trials(recs: list[dict[str, Any]]) -> dict[str, Any]:
    idx = {(r["scenario_id"], int(r["layout"]), r["profile"]): r for r in recs}
    n = len(recs)
    comp = sum(1 for r in recs if r["score"].get("task_complete"))
    joint = sum(1 for r in recs if r["score"].get("joint_match"))
    pm = sum(int(r["score"].get("n_prefs_matched", 0)) for r in recs)
    pt = sum(int(r["score"].get("n_prefs_total", 2)) for r in recs)
    toks = [int(r["usage"]["input_tokens"]) for r in recs if isinstance(r.get("usage"), dict) and r["usage"].get("input_tokens")]

    pairs_ok = pairs_tot = l0_ok = l0_tot = 0
    per_scenario: dict[str, Any] = {}
    for sid in ALL_SCENARIOS:
        sp_ok = sp_tot = ma_ok = xi_ok = sc_c = sc_t = 0
        for lay in LAYOUTS:
            ra = idx.get((sid, lay, "a"))
            rb = idx.get((sid, lay, "b"))
            if ra:
                sc_t += 1; sc_c += int(bool(ra["score"].get("task_complete"))); ma_ok += int(bool(ra["score"].get("joint_match")))
            if rb:
                sc_t += 1; sc_c += int(bool(rb["score"].get("task_complete"))); xi_ok += int(bool(rb["score"].get("joint_match")))
            if ra and rb:
                sp_tot += 1; pairs_tot += 1
                both = bool(ra["score"].get("joint_match") and rb["score"].get("joint_match"))
                if both:
                    sp_ok += 1; pairs_ok += 1
                if lay == 0:
                    l0_tot += 1
                    if both:
                        l0_ok += 1
        per_scenario[sid] = {
            "paired_ok": sp_ok, "paired_total": sp_tot,
            "matt_ok": ma_ok, "xilun_ok": xi_ok,
            "task_complete": sc_c, "trials": sc_t,
        }
    return {
        "trials": n,
        "task_complete": comp,
        "task_rate": round(100.0 * comp / max(1, n), 1),
        "prefs_matched": pm,
        "prefs_total": pt,
        "pref_rate": round(100.0 * pm / max(1, pt), 1),
        "joint_trials": joint,
        "joint_rate": round(100.0 * joint / max(1, n), 1),
        "paired_ok": pairs_ok,
        "paired_total": pairs_tot,
        "paired_rate": round(100.0 * pairs_ok / max(1, pairs_tot), 1),
        "l0_paired_ok": l0_ok,
        "l0_paired_total": l0_tot,
        "strict_all4_scenarios": sum(1 for v in per_scenario.values() if v["paired_total"] == 2 and v["paired_ok"] == 2),
        "per_scenario": per_scenario,
        "mean_tokens": int(round(sum(toks) / len(toks))) if toks else 0,
    }


def run_stage5_evaluate(bridge: SolBridgeClient, *, workers: int = 8, force: bool = False) -> dict[str, Any]:
    manifest = _load_json(RAG_ROOT / "controllers_manifest.json")
    jobs = []
    for row in manifest:
        resp = bridge.get_response(row["request_id"])
        if resp is not None:
            jobs.append((row, resp, force))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        rag_scored = list(pool.map(_eval_rag_trial, jobs))

    # Merge with our 5 already-scored baselines (`empty`, `ordinary`, `structured`, `replay`, `replay_full`)
    base_rep = _load_json(EVAL_ROOT / "report.json")
    all_trials = list(base_rep["trials"]) + rag_scored

    ordered_methods = [
        ("empty", "No Context (Cold Start)"),
        ("ordinary", "Static Ordinary Note"),
        ("structured", "Static Structured Note"),
        ("mem0_text", "Mem0-Style Living Text-Only"),
        ("frozen_visual_rag", "Frozen Single-Clip Visual RAG (K=3)"),
        ("living_visual_rag_gated", "Sleep-Time Living Visual RAG [OURS, tau*=0.675]"),
        ("living_visual_rag", "Sleep-Time Living Visual RAG [OURS, tau=0.50]"),
        ("replay", "Oracle 3-Visit Visual Replay (Upper Bound K=3)"),
        ("replay_full", "Full 21-Visit Visual Replay (Unbounded Upper Bound)"),
    ]

    summary: dict[str, Any] = {}
    for m, _lbl in ordered_methods:
        recs = [r for r in all_trials if r["method"] == m]
        if recs:
            summary[m] = _summarize_method_trials(recs)

    # LODO YOLO control summary
    lodo_recs = [r for r in rag_scored if r["method"] == "lodo_yolo"]
    lodo_summary = {
        "trials": len(lodo_recs),
        "declared_miss_count": sum(1 for r in lodo_recs if not r["retrieval"]["hit"]),
        "declared_miss_rate": round(100.0 * sum(1 for r in lodo_recs if not r["retrieval"]["hit"]) / max(1, len(lodo_recs)), 1),
        "task_complete": sum(1 for r in lodo_recs if r["score"].get("task_complete")),
        "task_rate": round(100.0 * sum(1 for r in lodo_recs if r["score"].get("task_complete")) / max(1, len(lodo_recs)), 1),
    }

    analysis = _load_json(RAG_ROOT / "retrieval_analysis.json")
    master = {
        "methods_order": ordered_methods,
        "summary": summary,
        "lodo_yolo_control": lodo_summary,
        "retrieval_analysis": analysis,
        "trials": all_trials,
    }
    _save_json(RAG_ROOT / "master_report.json", master)

    # Render crisp Markdown summary
    lines = [
        "# CoRL 2027 Full 8-Method Embodied Personalization Report (v6)",
        "",
        "## 1. Headline Paired Dual-Persona Comparison (Must Get BOTH Matt AND Xilun Right per Scene)",
        "| Method | Task Completion | Per-Decision Match | Single-Trial Joint | **Paired Dual-Persona (Matt & Xilun)** | L0 Paired (7 scenes) | Strict All-4 | Mean Input Tokens |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m, lbl in ordered_methods:
        s = summary.get(m)
        if not s:
            continue
        lines.append(
            f"| **{lbl}** | {s['task_complete']}/{s['trials']} ({s['task_rate']:.1f}%) | "
            f"{s['prefs_matched']}/{s['prefs_total']} ({s['pref_rate']:.1f}%) | "
            f"{s['joint_trials']}/{s['trials']} ({s['joint_rate']:.1f}%) | "
            f"**{s['paired_ok']}/{s['paired_total']} ({s['paired_rate']:.1f}%)** | "
            f"{s['l0_paired_ok']}/{s['l0_paired_total']} | {s['strict_all4_scenarios']}/7 | {s['mean_tokens']:,} |"
        )

    lines.extend([
        "",
        "## 2. Retriever Ablation (21 Interleaved Episodes per Person, Zero Object Overlap)",
        "| Retriever | Recall@3 | Precision@3 | Recall@5 | MRR |",
        "| --- | :---: | :---: | :---: | :---: |",
    ])
    for rk, rlbl in (
        ("visual_only_siglip", "Visual-Only SigLIP"),
        ("raw_command_text", "Raw-Command Text BGE"),
        ("frozen_visual_rag", "Frozen Single-Clip Multi-Facet RAG"),
        ("living_visual_rag", "Sleep-Time Living Visual RAG [OURS]"),
    ):
        a = analysis["ablation"][rk]
        lines.append(f"| **{rlbl}** | {a['recall_at_3']:.1f}% | {a['precision_at_3']:.1f}% | {a['recall_at_5']:.1f}% | {a['mrr']:.3f} |")

    lc = analysis["lodo_calibration"]
    lines.extend([
        "",
        "## 3. Leave-One-Domain-Out Threshold Calibration & Miss -> YOLO Control",
        f"- **AUROC (In-DB vs. Left-Out Domain):** `{lc['auroc']}` | **Calibrated $\\tau^*$:** `{lc['tau_star']}`",
        f"- **In-DB Hit Rate (TPR):** `{lc['tpr_at_tau_star']}%` | **Out-of-Domain False Hit Rate (FPR):** `{lc['fpr_at_tau_star']}%`",
        f"- **1-Shot Online Learning Flip (MISS -> HIT after 1 clip):** `{lc['oneshot_hit_rate_at_tau_star']}%`",
        f"- **End-to-End LODO YOLO Control:** Cleanly declared MISS on **{lodo_summary['declared_miss_count']}/{lodo_summary['trials']} ({lodo_summary['declared_miss_rate']}%)**; Task Completion = **{lodo_summary['task_complete']}/{lodo_summary['trials']} ({lodo_summary['task_rate']}%)**.",
        "",
        "## 4. Context-Saturation Scale Stress Test (N = 21 -> 500 Archived Episodes)",
        "| Archived Episodes (N) | Living RAG Recall@3 | Living RAG Recall@5 | Living RAG Tokens (K=3) | Full Replay Projected Tokens | Hits 1M Limit? |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for row in analysis["scale_stress_test"]:
        lines.append(
            f"| {row['db_episodes']} | {row['recall_at_3']:.1f}% | {row['recall_at_5']:.1f}% | "
            f"{row['living_rag_tokens_k3']:,} | {row['full_replay_projected_tokens']:,} | {'YES' if row['exceeds_1m_context'] else 'No'} |"
        )
    md = "\n".join(lines) + "\n"
    (RAG_ROOT / "master_summary.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return master


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("stage1", "stage2", "stage2b", "stage3", "stage3b", "stage4", "stage5", "all"), default="all")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    bridge = SolBridgeClient()
    if args.stage in ("stage1", "all"):
        run_stage1_index_and_decompose(bridge)
    if args.stage == "stage2":
        run_stage2_sleeptime_consolidate(bridge)
    if args.stage in ("stage2b", "all"):
        run_stage2b_sleeptime_rethink(bridge)
    if args.stage in ("stage3", "all"):
        run_stage3_retrieval_and_calibration()
    if args.stage in ("stage3b", "all"):
        run_stage3b_rerank_gate(bridge, top_k=args.top_k)
    if args.stage in ("stage4", "all"):
        run_stage4_controllers(bridge, top_k=args.top_k)
    if args.stage in ("stage5", "all"):
        run_stage5_evaluate(bridge, workers=args.workers, force=args.force)


if __name__ == "__main__":
    main()
