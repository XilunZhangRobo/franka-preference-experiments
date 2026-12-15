"""File-based coordination bridge between Antigravity and Sol for spawning Astra agents.

All coordination artifacts live under `.sol_bridge/` (strictly gitignored).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class SolBridgeClient:
    """Thread- and process-safe queue/response client over `.sol_bridge/`."""

    def __init__(self, root: Path | str | None = None, *, model: str = "gpt-6.2-astra"):
        if root is None:
            root = Path.cwd() / ".sol_bridge"
        self.root = Path(root).resolve()
        self.model = model
        self.queue_path = self.root / "queue.jsonl"
        self.messages_path = self.root / "messages.jsonl"
        self.state_path = self.root / "bridge_state.json"
        self.responses_dir = self.root / "responses"
        self.traces_dir = self.root / "traces"
        self.attachments_dir = self.root / "attachments"
        self._lock_path = self.root / ".bridge.lock"
        self.root.mkdir(parents=True, exist_ok=True)
        self.responses_dir.mkdir(parents=True, exist_ok=True)
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        self.attachments_dir.mkdir(parents=True, exist_ok=True)
        if not self.queue_path.exists():
            self.queue_path.write_text("", encoding="utf-8")
        if not self.messages_path.exists():
            self.messages_path.write_text("", encoding="utf-8")

    def _locked(self):
        return _FileLock(self._lock_path)

    def compute_request_id(
        self,
        instruction: str,
        context: dict[str, Any],
        image_hashes: list[str],
        *,
        model: str | None = None,
        salt: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model or self.model,
            "instruction": instruction,
            "context": context,
            "image_hashes": image_hashes,
        }
        if salt is not None:
            payload["salt"] = salt
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _load_queue_locked(self) -> dict[str, dict[str, Any]]:
        items: dict[str, dict[str, Any]] = {}
        if not self.queue_path.exists():
            return items
        for line in self.queue_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            items[entry["request_id"]] = entry
        return items

    def enqueue(
        self,
        instruction: str,
        context: dict[str, Any],
        images: list[Path | str | tuple[Path | str, str]],
        *,
        role: str,
        experiment: str,
        trial_key: str,
        model: str | None = None,
        salt: str | None = None,
    ) -> dict[str, Any]:
        """Enqueue a deterministic Astra request with immutable attached images."""
        resolved_model = model or self.model
        raw_images: list[tuple[Path, str, bytes, str]] = []
        for idx, item in enumerate(images):
            if isinstance(item, tuple):
                src_path, label = Path(item[0]), item[1]
            else:
                src_path, label = Path(item), f"frame_{idx:03d}"
            data = src_path.read_bytes()
            raw_images.append((src_path, label, data, _sha256_bytes(data)))

        image_hashes = [h for _, _, _, h in raw_images]
        request_id = self.compute_request_id(
            instruction, context, image_hashes, model=resolved_model, salt=salt
        )
        response_path = self.responses_dir / f"{request_id}.json"
        attach_dir = self.attachments_dir / request_id

        with self._locked():
            existing = self._load_queue_locked()
            if request_id in existing:
                self._refresh_state_locked(existing)
                return existing[request_id]

            attach_dir.mkdir(parents=True, exist_ok=True)
            image_manifest = []
            for idx, (src_path, label, data, digest) in enumerate(raw_images):
                ext = ".png" if data.startswith(b"\x89PNG\r\n\x1a\n") else ".jpg"
                dst = attach_dir / f"image-{idx:03d}{ext}"
                if not dst.exists():
                    dst.write_bytes(data)
                image_manifest.append(
                    {
                        "index": idx,
                        "path": str(dst.resolve()),
                        "sha256": digest,
                        "label": label,
                        "source": str(src_path.resolve()),
                    }
                )

            entry = {
                "request_id": request_id,
                "created_at": _utc_now(),
                "model": resolved_model,
                "role": role,
                "experiment": experiment,
                "trial_key": trial_key,
                "instruction": instruction,
                "context": context,
                "images": image_manifest,
                "response_path": str(response_path.resolve()),
            }
            with self.queue_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                fh.flush()
            existing[request_id] = entry
            self._refresh_state_locked(existing)
            return entry

    def get_response(self, request_id: str) -> dict[str, Any] | None:
        """Read and validate Sol's response for `request_id`, or return None if pending."""
        path = self.responses_dir / f"{request_id}.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("request_id") and data["request_id"] != request_id:
            raise ValueError(f"Mismatched request_id in {path}: {data.get('request_id')}")
        return data

    @staticmethod
    def extract_reasoning_trace(resp: dict[str, Any]) -> str:
        """Extract Astra's model reasoning trace from response JSON or raw events JSONL."""
        chunks: list[str] = []
        raw_rt = resp.get("reasoning_trace")
        if isinstance(raw_rt, str) and raw_rt.strip():
            chunks.append(raw_rt.strip())
        elif isinstance(raw_rt, list):
            for item in raw_rt:
                if isinstance(item, str) and item.strip():
                    chunks.append(item.strip())
                elif isinstance(item, dict):
                    txt = item.get("text") or item.get("summary")
                    if isinstance(txt, str) and txt.strip():
                        chunks.append(txt.strip())

        events_path = resp.get("events_path")
        if not chunks and events_path and Path(events_path).is_file():
            for line in Path(events_path).read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                item = ev.get("item", {}) if isinstance(ev, dict) else {}
                if ev.get("type") == "item.completed" and item.get("type") == "reasoning":
                    txt = item.get("text") or item.get("summary")
                    if isinstance(txt, str) and txt.strip():
                        chunks.append(txt.strip())
                    elif isinstance(txt, list):
                        for s in txt:
                            if isinstance(s, str) and s.strip():
                                chunks.append(s.strip())
                            elif isinstance(s, dict) and isinstance(s.get("text"), str):
                                chunks.append(s["text"].strip())
        return "\n\n---\n\n".join(chunks)

    def wait_for(
        self, request_id: str, *, timeout_s: float = 900.0, poll_s: float = 1.5
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            resp = self.get_response(request_id)
            if resp is not None:
                return resp
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for Sol response: {request_id}")
            time.sleep(poll_s)

    def post_message(
        self, sender: str, topic: str, message: str, data: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        entry = {
            "ts": _utc_now(),
            "sender": sender,
            "topic": topic,
            "message": message,
            "data": data or {},
        }
        with self._locked():
            with self.messages_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                fh.flush()
            self._refresh_state_locked(self._load_queue_locked())
        return entry

    def read_messages(self, *, sender: str | None = None) -> list[dict[str, Any]]:
        if not self.messages_path.exists():
            return []
        rows = []
        for line in self.messages_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if sender is None or item.get("sender") == sender:
                rows.append(item)
        return rows

    def summary(self) -> dict[str, Any]:
        with self._locked():
            return self._refresh_state_locked(self._load_queue_locked())

    def _refresh_state_locked(self, queue: dict[str, dict[str, Any]]) -> dict[str, Any]:
        pending, completed, failed = [], [], []
        by_experiment: dict[str, dict[str, int]] = {}
        for req_id, entry in queue.items():
            exp = entry.get("experiment", "unknown")
            stats = by_experiment.setdefault(exp, {"total": 0, "completed": 0, "pending": 0, "failed": 0})
            stats["total"] += 1
            resp = self.get_response(req_id)
            if resp is None:
                pending.append({"request_id": req_id, "trial_key": entry.get("trial_key"), "role": entry.get("role")})
                stats["pending"] += 1
            elif resp.get("status") == "ok":
                completed.append(req_id)
                stats["completed"] += 1
            else:
                failed.append({"request_id": req_id, "trial_key": entry.get("trial_key"), "error": resp.get("error")})
                stats["failed"] += 1

        prev_sol = {}
        if self.state_path.is_file():
            try:
                prev = json.loads(self.state_path.read_text(encoding="utf-8"))
                if "sol_heartbeat" in prev:
                    prev_sol["sol_heartbeat"] = prev["sol_heartbeat"]
            except Exception:
                pass

        state = {
            "updated_at": _utc_now(),
            "protocol_doc": str((self.root / "PROTOCOL.md").resolve()),
            "queue_path": str(self.queue_path.resolve()),
            "responses_dir": str(self.responses_dir.resolve()),
            "messages_path": str(self.messages_path.resolve()),
            "counts": {
                "total": len(queue),
                "completed": len(completed),
                "pending": len(pending),
                "failed": len(failed),
            },
            "by_experiment": by_experiment,
            "pending": pending,
            "failed": failed,
            **prev_sol,
        }
        _atomic_write_json(self.state_path, state)
        return state


class _FileLock:
    def __init__(self, path: Path):
        self.path = path
        self._fh = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a")
        fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._fh is not None:
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            self._fh.close()
            self._fh = None
