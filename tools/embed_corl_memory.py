"""Local GPU Dual-Vector Embedding Utility (BGE-large + SigLIP-SO400M) for Living Episodic Visual RAG.

Runs under pinned `uv` PyTorch CUDA environment on the RTX PRO 6000 Blackwell GPU:
  uv run --no-project --python 3.11 --with torch --with sentence-transformers \
    --with transformers --with pillow python -m tools.embed_corl_memory --job <job.json>

Supports persistent SHA256 disk caching (`runs/corl-suite/eval/rag/embed_cache/`) so repeated
consolidation rounds and ablations execute in milliseconds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

TEXT_MODEL = "BAAI/bge-large-en-v1.5"
VISION_MODEL = "google/siglip-so400m-patch14-384"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _sha_text(kind: str, text: str) -> str:
    return hashlib.sha256(f"{TEXT_MODEL}|{kind}|{text}".encode("utf-8")).hexdigest()


def _sha_img(path: Path) -> str:
    h = hashlib.sha256()
    h.update(VISION_MODEL.encode("utf-8"))
    h.update(path.read_bytes())
    return h.hexdigest()


def embed_texts(texts: list[str], *, is_query: bool, cache_dir: Path) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1024), dtype=np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    kind = "q" if is_query else "p"
    out: list[np.ndarray | None] = [None] * len(texts)
    missing_idx: list[int] = []
    missing_txt: list[str] = []
    for i, t in enumerate(texts):
        cpath = cache_dir / f"txt_{_sha_text(kind, t)}.npy"
        if cpath.is_file():
            out[i] = np.load(cpath)
        else:
            missing_idx.append(i)
            missing_txt.append((BGE_QUERY_PREFIX + t) if is_query else t)

    if missing_txt:
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SentenceTransformer(TEXT_MODEL, device=device)
        vecs = model.encode(
            missing_txt,
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vecs = np.asarray(vecs, dtype=np.float32)
        for j, idx in enumerate(missing_idx):
            v = vecs[j]
            out[idx] = v
            np.save(cache_dir / f"txt_{_sha_text(kind, texts[idx])}.npy", v)

    return np.stack([v for v in out if v is not None], axis=0).astype(np.float32)


def embed_images(paths: list[str], *, cache_dir: Path) -> np.ndarray:
    if not paths:
        return np.zeros((0, 1152), dtype=np.float32)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out: list[np.ndarray | None] = [None] * len(paths)
    missing_idx: list[int] = []
    missing_paths: list[Path] = []
    hashes: list[str] = []
    for i, pstr in enumerate(paths):
        p = Path(pstr)
        h = _sha_img(p)
        hashes.append(h)
        cpath = cache_dir / f"img_{h}.npy"
        if cpath.is_file():
            out[i] = np.load(cpath)
        else:
            missing_idx.append(i)
            missing_paths.append(p)

    if missing_paths:
        from transformers import AutoImageProcessor, AutoModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        proc = AutoImageProcessor.from_pretrained(VISION_MODEL)
        model = AutoModel.from_pretrained(VISION_MODEL, dtype=torch.float16 if device == "cuda" else torch.float32).to(device)
        model.eval()
        bs = 16
        with torch.no_grad():
            for s in range(0, len(missing_paths), bs):
                chunk = missing_paths[s : s + bs]
                imgs = [Image.open(p).convert("RGB") for p in chunk]
                inputs = proc(images=imgs, return_tensors="pt").to(device)
                feats = model.get_image_features(**inputs)
                if not isinstance(feats, torch.Tensor):
                    feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
                feats = torch.nn.functional.normalize(feats.float(), dim=-1).cpu().numpy().astype(np.float32)
                for j, v in enumerate(feats):
                    idx = missing_idx[s + j]
                    out[idx] = v
                    np.save(cache_dir / f"img_{hashes[idx]}.npy", v)

    return np.stack([v for v in out if v is not None], axis=0).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, help="Input JSON specifying texts_p, texts_q, images, out_npz, cache_dir")
    args = ap.parse_args()
    spec = json.loads(Path(args.job).read_text(encoding="utf-8"))
    cache_dir = Path(spec["cache_dir"])
    res: dict[str, np.ndarray] = {}
    if spec.get("texts_p"):
        res["texts_p"] = embed_texts(spec["texts_p"], is_query=False, cache_dir=cache_dir)
    if spec.get("texts_q"):
        res["texts_q"] = embed_texts(spec["texts_q"], is_query=True, cache_dir=cache_dir)
    if spec.get("images"):
        res["images"] = embed_images(spec["images"], cache_dir=cache_dir)
    out_npz = Path(spec["out_npz"])
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **res)
    print(f"[embed] saved {out_npz} ({ {k: list(v.shape) for k, v in res.items()} })", flush=True)


if __name__ == "__main__":
    main()
