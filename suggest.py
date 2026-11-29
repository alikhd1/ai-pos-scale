"""
suggest.py
----------
Name the item that was just added to the box, from the labelled samples.

Collection mode (collection.py) turns every settled weight increase into an
Addition: frames from before it and frames from after it. What changed between
the two is the new item, so only that region is looked at - the rest of the
box (pastries already in it) must not influence the answer. Measured on the
till with 11 samples of 4 objects: 11/11 top-1 on the changed region against
10/11 on the whole picture.

The gallery is simply every labelled sample on disk: one embedding per sample
(the mean over its after-frames), cached next to the images as gallery.npy.
A product is scored by its best-matching sample (nearest neighbour), which
needs no training and improves with every sale the cashier confirms.

Nothing here depends on Qt; the embedding function is passed in.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2
except Exception:                       # pragma: no cover
    cv2 = None

log = logging.getLogger("suggest")

CACHE_NAME = "gallery.npy"
#: a pixel counts as changed when any channel moved more than this (0-255)
DIFF_LEVEL = 30
#: changed regions smaller than this fraction of the frame are noise
MIN_CHANGE_FRAC = 0.002


@dataclass
class Candidate:
    product_code: str
    score: float


def diff_box(before: np.ndarray, after: np.ndarray, margin: float = 0.15) -> Optional[Tuple[int, int, int, int]]:
    """Bounding box (x0, y0, x1, y1) of the largest region that changed, or None."""
    if before is None or after is None or before.shape != after.shape:
        return None
    d = cv2.absdiff(cv2.GaussianBlur(after, (7, 7), 0), cv2.GaussianBlur(before, (7, 7), 0))
    d = d.max(axis=2) if d.ndim == 3 else d
    m = (d > DIFF_LEVEL).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    H, W = after.shape[:2]
    if st[i, cv2.CC_STAT_AREA] < MIN_CHANGE_FRAC * H * W:
        return None
    x, y, w, h = (int(v) for v in st[i, :4])
    mx, my = int(w * margin), int(h * margin)
    return max(0, x - mx), max(0, y - my), min(W, x + w + mx), min(H, y + h + my)


def addition_crops(before: Sequence[np.ndarray], after: Sequence[np.ndarray]) -> List[np.ndarray]:
    """One crop of the new item per after-frame (the whole frame if nothing changed)."""
    out = []
    ref = before[-1] if before else None
    for i, a in enumerate(after):
        b = before[i] if i < len(before) else ref
        box = diff_box(b, a)
        if box is None:
            out.append(a)
        else:
            x0, y0, x1, y1 = box
            out.append(a[y0:y1, x0:x1])
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


class Gallery:
    """Labelled sample embeddings, one per sample, grouped by product code."""

    def __init__(self, embed: Callable[[np.ndarray], np.ndarray]):
        self.embed = embed
        self._lock = threading.Lock()
        self.codes: List[str] = []
        self.ids: List[str] = []
        self.vectors = np.zeros((0, 0), np.float32)

    # ---- building
    def embed_addition(self, before: Sequence[np.ndarray], after: Sequence[np.ndarray]) -> np.ndarray:
        vecs = [_unit(self.embed(c)) for c in addition_crops(before, after)]
        return _unit(np.mean(vecs, axis=0))

    def add(self, sample_id: str, code: str, vector: np.ndarray) -> None:
        v = _unit(vector)[None, :]
        with self._lock:
            if sample_id in self.ids:                       # relabelled: replace
                i = self.ids.index(sample_id)
                self.codes[i] = code
                self.vectors[i] = v[0]
                return
            self.vectors = v if self.vectors.size == 0 else np.vstack([self.vectors, v])
            self.codes.append(code)
            self.ids.append(sample_id)

    def relabel(self, sample_id: str, code: str) -> None:
        with self._lock:
            if sample_id in self.ids:
                self.codes[self.ids.index(sample_id)] = code

    def load(self, root: str) -> int:
        """Every complete sample under root. Embeds (and caches) any not seen before."""
        n = 0
        if not os.path.isdir(root):
            return 0
        for day in sorted(os.listdir(root)):
            dpath = os.path.join(root, day)
            if not os.path.isdir(dpath):
                continue
            for sid in sorted(os.listdir(dpath)):
                folder = os.path.join(dpath, sid)
                try:
                    if self._load_one(folder):
                        n += 1
                except Exception as exc:
                    log.warning("sample %s not usable: %s", folder, exc)
        log.info("gallery: %d samples of %d products", len(self.ids), len(set(self.codes)))
        return n

    def _load_one(self, folder: str) -> bool:
        meta_path = os.path.join(folder, "meta.json")
        if not os.path.isfile(meta_path):
            return False
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        cache = os.path.join(folder, CACHE_NAME)
        vec = None
        if os.path.isfile(cache):
            try:
                vec = np.load(cache)
            except Exception:
                vec = None
        if vec is None:
            before = [cv2.imread(os.path.join(folder, f)) for f in sorted(meta.get("files", [])) if f.startswith("before_")]
            after = [cv2.imread(os.path.join(folder, f)) for f in sorted(meta.get("files", [])) if f.startswith("after_")]
            before = [f for f in before if f is not None]
            after = [f for f in after if f is not None]
            if not after:
                return False
            vec = self.embed_addition(before, after)
            save_vector(folder, vec)
        self.add(meta["sample_id"], str(meta["product_code"]), vec)
        return True

    # ---- asking
    def count(self, code: str) -> int:
        with self._lock:
            return sum(1 for c in self.codes if c == code)

    def rank(self, vector: np.ndarray, top_k: int = 3, exclude: Optional[str] = None) -> List[Candidate]:
        """Products, best first, each scored by its closest sample (cosine)."""
        with self._lock:
            if not self.ids:
                return []
            sims = self.vectors @ _unit(vector)
            best: Dict[str, float] = {}
            for i in np.argsort(-sims):
                if self.ids[i] == exclude:
                    continue
                best.setdefault(self.codes[i], float(sims[i]))
        ranked = sorted(best.items(), key=lambda kv: -kv[1])[:top_k]
        return [Candidate(c, round(s, 4)) for c, s in ranked]


def save_vector(folder: str, vector: np.ndarray) -> None:
    try:
        np.save(os.path.join(folder, CACHE_NAME), np.asarray(vector, np.float32))
    except Exception as exc:                                # pragma: no cover
        log.warning("could not cache embedding in %s: %s", folder, exc)


def confident(cands: List[Candidate], gallery: Gallery, min_score: float, min_margin: float,
              min_samples: int) -> bool:
    """Whether the first candidate may be billed without asking.

    Needs a high score, a clear lead over the runner-up, and enough samples of
    that product that one lucky match cannot do it.
    """
    if not cands:
        return False
    top = cands[0]
    second = cands[1].score if len(cands) > 1 else -1.0
    return (top.score >= min_score and top.score - second >= min_margin
            and gallery.count(top.product_code) >= min_samples)
