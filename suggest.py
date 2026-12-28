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
(the mean over its after-frames), cached next to the images. A product is
scored either by its best-matching sample (nearest neighbour), or - with
``classifier=True`` - by a linear classifier retrained on the gallery in the
background after every confirmed sale (a few seconds). On 1237 real sales the
classifier named the product first 77% of the time against 68% for nearest
neighbour, both on DINOv2 features (see dino_engine.py).

Nothing here depends on Qt; the embedding function is passed in.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

import collection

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


class LinearClassifier:
    """Softmax regression on gallery embeddings.

    The settings are the ones measured on the real samples: class weights of
    1/sqrt(samples) so the two best sellers do not swallow everything else,
    inputs scaled by 10, AdamW, 300 full-batch steps.
    """

    def __init__(self, codes: List[str], W: np.ndarray, b: np.ndarray):
        self.codes, self.W, self.b = codes, W, b

    @classmethod
    def fit(cls, X: np.ndarray, labels: Sequence[str], epochs: int = 300, seed: int = 0) -> Optional["LinearClassifier"]:
        codes = sorted(set(labels))
        if len(codes) < 2:
            return None
        import torch
        g = torch.Generator().manual_seed(seed)
        idx = {c: i for i, c in enumerate(codes)}
        y = torch.tensor([idx[c] for c in labels])
        cnt = torch.bincount(y, minlength=len(codes)).float()
        lin = torch.nn.Linear(X.shape[1], len(codes))
        with torch.no_grad():
            bound = 1 / np.sqrt(X.shape[1])
            lin.weight.uniform_(-bound, bound, generator=g)
            lin.bias.uniform_(-bound, bound, generator=g)
        opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=1e-4)
        x = torch.from_numpy(np.ascontiguousarray(X, np.float32)) * 10
        w = 1 / cnt.clamp(min=1).sqrt()
        for _ in range(epochs):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(lin(x), y, weight=w).backward()
            opt.step()
        return cls(codes, lin.weight.detach().numpy().T * 10, lin.bias.detach().numpy())

    @classmethod
    def fit_numpy(cls, X: np.ndarray, labels: Sequence[str], epochs: int = 300,
                  seed: int = 0) -> Optional["LinearClassifier"]:
        """``fit`` without PyTorch, for the package that does not carry it.

        Same loss, weights and AdamW steps; only the random start differs. On
        150 real samples it named 108 right against 107, in 1.1 s against 7.5.
        """
        codes = sorted(set(labels))
        if len(codes) < 2:
            return None
        idx = {c: i for i, c in enumerate(codes)}
        y = np.array([idx[c] for c in labels])
        rows = np.arange(len(y))
        w = (1 / np.sqrt(np.bincount(y, minlength=len(codes)).astype(np.float32)))[y]
        w = (w / w.sum())[:, None]
        x = np.asarray(X, np.float32) * 10
        rng = np.random.default_rng(seed)
        bound = 1 / np.sqrt(x.shape[1])
        params = [rng.uniform(-bound, bound, (x.shape[1], len(codes))).astype(np.float32),
                  rng.uniform(-bound, bound, len(codes)).astype(np.float32)]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        lr, decay = 1e-2, 1e-4
        for t in range(1, epochs + 1):
            z = x @ params[0] + params[1]
            p = np.exp(z - z.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            p[rows, y] -= 1
            p *= w
            for i, g in enumerate((x.T @ p, p.sum(0))):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                params[i] *= 1 - lr * decay
                params[i] -= lr * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
        return cls(codes, params[0] * 10, params[1])

    def proba(self, v: np.ndarray) -> np.ndarray:
        z = v @ self.W + self.b
        z = np.exp(z - z.max())
        return z / z.sum()


class Gallery:
    """Labelled sample embeddings, one per sample, grouped by product code.

    embed / embed_batch  the backbone (embed_batch is used when given: faster)
    cache_name           per-sample cache file; one per backbone so switching never mixes them
    whole                also embed the whole after-frames and append them to the change crops
    frames               use only the last N after-frames (they are taken 0.3 s apart on a
                         settled scale, so nearly identical; each one costs a network pass)
    classifier           rank with a linear classifier instead of nearest neighbour
    fit                  how to train it: LinearClassifier.fit (PyTorch) or .fit_numpy
    """

    def __init__(self, embed: Callable[[np.ndarray], np.ndarray],
                 embed_batch: Optional[Callable[[Sequence[np.ndarray]], np.ndarray]] = None,
                 cache_name: str = CACHE_NAME, whole: bool = False, frames: int = 0, classifier: bool = False,
                 fit: Optional[Callable] = None):
        self.fit = fit or LinearClassifier.fit
        self.embed = embed
        self.embed_batch = embed_batch or (lambda ims: np.stack([self.embed(i) for i in ims]))
        self.cache_name = cache_name
        self.whole = whole
        self.frames = int(frames)
        self.use_classifier = classifier
        self._lock = threading.Lock()
        self.codes: List[str] = []
        self.ids: List[str] = []
        self.taught: Set[str] = set()        # ids shown on purpose in the teaching screen, not sales
        self.vectors = np.zeros((0, 0), np.float32)
        self.clf: Optional[LinearClassifier] = None
        self._ready = False                  # load() finished: later changes retrain in the background
        self._train_lock = threading.Lock()
        self._train_again = False

    # ---- building
    def embed_addition(self, before: Sequence[np.ndarray], after: Sequence[np.ndarray]) -> np.ndarray:
        after = list(after)
        if self.frames > 0:
            after, before = after[-self.frames:], list(before)[-self.frames:]
        crops = addition_crops(before, after)
        images, slots = [], {}
        for im in crops + (after if self.whole else []):
            if id(im) not in slots:                      # an unchanged frame is its own crop: embed once
                slots[id(im)] = len(images)
                images.append(im)
        vecs = np.asarray(self.embed_batch(images), np.float32)
        diff = _unit(np.mean([_unit(vecs[slots[id(c)]]) for c in crops], axis=0))
        if not self.whole:
            return diff
        full = _unit(np.mean([_unit(vecs[slots[id(a)]]) for a in after], axis=0))
        return np.concatenate([diff, full]) / np.sqrt(2)

    def add(self, sample_id: str, code: str, vector: np.ndarray, taught: bool = False) -> None:
        v = _unit(vector)[None, :]
        with self._lock:
            if taught:
                self.taught.add(sample_id)
            if sample_id in self.ids:                       # relabelled: replace
                i = self.ids.index(sample_id)
                self.codes[i] = code
                self.vectors[i] = v[0]
            else:
                self.vectors = v if self.vectors.size == 0 else np.vstack([self.vectors, v])
                self.codes.append(code)
                self.ids.append(sample_id)
        self._changed()

    def relabel(self, sample_id: str, code: str) -> None:
        with self._lock:
            if sample_id in self.ids:
                self.codes[self.ids.index(sample_id)] = code
        self._changed()

    def remove(self, sample_id: str) -> None:
        with self._lock:
            if sample_id not in self.ids:
                return
            i = self.ids.index(sample_id)
            del self.ids[i], self.codes[i]
            self.taught.discard(sample_id)
            self.vectors = np.delete(self.vectors, i, axis=0)
        self._changed()

    # ---- the classifier
    def train(self) -> None:
        """Fit the classifier on the gallery as it is now (blocking, a few seconds)."""
        with self._lock:
            X, labels = self.vectors.copy(), list(self.codes)
        if not labels:
            with self._lock:
                self.clf = None
            return
        import time
        t0 = time.time()
        clf = self.fit(X, labels)
        with self._lock:
            self.clf = clf
        log.info("classifier trained on %d samples of %d products in %.1fs", len(labels), len(set(labels)),
                 time.time() - t0)

    def _changed(self) -> None:
        if not (self.use_classifier and self._ready):
            return
        with self._lock:
            if self._train_lock.locked():               # a run is going: one more when it ends
                self._train_again = True
                return
        threading.Thread(target=self._train_loop, name="GalleryTrain", daemon=True).start()

    def _train_loop(self) -> None:
        # Whoever holds _train_lock trains; anyone else only raises _train_again.
        # The holder looks at the flag again AFTER releasing the lock, so a
        # request raised while it was finishing is never lost.
        while True:
            if not self._train_lock.acquire(blocking=False):
                with self._lock:
                    self._train_again = True
                if self._train_lock.locked():
                    return                               # the holder will see the flag
                continue
            try:
                while True:
                    with self._lock:
                        self._train_again = False
                    try:
                        self.train()
                    except Exception:
                        log.exception("training the classifier")
                    with self._lock:
                        if not self._train_again:
                            break
            finally:
                self._train_lock.release()
            with self._lock:
                if not self._train_again:
                    return

    def wait_trained(self, timeout: float = 60.0) -> bool:
        """For tests: block until no background training is running or queued."""
        import time
        end = time.time() + timeout
        while time.time() < end:
            with self._lock:
                busy = self._train_lock.locked() or self._train_again
            if not busy:
                return True
            time.sleep(0.02)
        return False

    def load(self, root: str, progress: Optional[Callable[[int, int], None]] = None) -> int:
        """Every complete sample under root. Embeds (and caches) any not seen before."""
        n = 0
        if not os.path.isdir(root):
            self._ready = True
            return 0
        folders = [os.path.join(root, day, sid) for day in sorted(os.listdir(root))
                   if os.path.isdir(os.path.join(root, day)) for sid in sorted(os.listdir(os.path.join(root, day)))]
        for done, folder in enumerate(folders, 1):
            try:
                if self._load_one(folder):
                    n += 1
            except Exception as exc:
                log.warning("sample %s not usable: %s", folder, exc)
            if progress:
                progress(done, len(folders))
        log.info("gallery: %d samples of %d products", len(self.ids), len(set(self.codes)))
        if self.use_classifier:
            try:
                self.train()
            except Exception:
                log.exception("training the classifier")
        self._ready = True
        return n

    def _load_one(self, folder: str) -> bool:
        meta_path = os.path.join(folder, "meta.json")
        if not os.path.isfile(meta_path):
            return False
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        code = collection.sample_code(meta)
        if code is None:
            return False
        cache = os.path.join(folder, self.cache_name)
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
            save_vector(folder, vec, self.cache_name)
        self.add(meta.get("sample_id") or os.path.basename(folder), code, vec, taught=meta.get("mode") == "teach")
        return True

    def learn_folder(self, folder: str) -> bool:
        """Add one sample just written to disk; False when it is not one to learn from."""
        return self._load_one(folder)

    # ---- asking
    def count(self, code: str) -> int:
        with self._lock:
            return sum(1 for c in self.codes if c == code)

    def sold(self, code: str) -> int:
        """Samples of it from real sales, without the ones shown in the teaching screen."""
        with self._lock:
            return sum(1 for i, c in zip(self.ids, self.codes) if c == code and i not in self.taught)

    def rank(self, vector: np.ndarray, top_k: int = 3, exclude: Optional[str] = None) -> List[Candidate]:
        """Products, best first: the classifier's probability if there is one,
        else each product's closest sample (cosine)."""
        with self._lock:
            if not self.ids:
                return []
            clf = self.clf if self.use_classifier else None
            if clf is not None and exclude is None:
                p = clf.proba(np.asarray(vector, np.float32).reshape(-1))
                order = np.argsort(-p)[:top_k]
                return [Candidate(clf.codes[i], round(float(p[i]), 4)) for i in order]
            sims = self.vectors @ _unit(vector)
            best: Dict[str, float] = {}
            for i in np.argsort(-sims):
                if self.ids[i] == exclude:
                    continue
                best.setdefault(self.codes[i], float(sims[i]))
        ranked = sorted(best.items(), key=lambda kv: -kv[1])[:top_k]
        return [Candidate(c, round(s, 4)) for c, s in ranked]


def save_vector(folder: str, vector: np.ndarray, cache_name: str = CACHE_NAME) -> None:
    try:
        np.save(os.path.join(folder, cache_name), np.asarray(vector, np.float32))
    except Exception as exc:                                # pragma: no cover
        log.warning("could not cache embedding in %s: %s", folder, exc)


def shortlist(cands: List[Candidate], until: float = 0.9) -> int:
    """How many candidates to offer: the fewest whose probabilities add up to ``until``.

    A sure answer is one button, a doubtful one a choice of two or three. Scores
    that are not probabilities (nearest-neighbour similarities) offer them all.
    """
    total = 0.0
    for n, c in enumerate(cands, 1):
        total += max(0.0, float(c.score))
        if total >= until:
            return n
    return len(cands)


def confident(cands: List[Candidate], gallery: Gallery, min_score: float, min_margin: float,
              min_samples: int) -> bool:
    """Whether the first candidate may be billed without asking.

    Needs a high score, a clear lead over the runner-up, and enough samples of
    that product that one lucky match cannot do it. Only sales count: the rule
    was measured on sales spread over days, and twenty pictures of one pastry
    taken in two minutes are not that.
    """
    if not cands:
        return False
    top = cands[0]
    second = cands[1].score if len(cands) > 1 else -1.0
    return (top.score >= min_score and top.score - second >= min_margin
            and gallery.sold(top.product_code) >= min_samples)
