"""
collection.py
-------------
Collect labelled training data while the bakery till is in normal use.

Pastry is sold in a box that fills up one kind at a time. So every time the
scale settles at a HIGHER weight than it last settled at, something has just
been added, and the cashier knows what it was. The picture from before the
addition and the picture from after, side by side, show exactly that one
item - which is the thing a model must learn to name.

So, for each addition the cashier labels, this saves:

    <root>/<YYYY-MM-DD>/<sample_id>/
        before_0.jpg .. before_2.jpg   frames from the last settled weight
        after_0.jpg  .. after_2.jpg    frames from the new settled weight
        meta.json                      product code and name, both weights,
                                       the weight added, times, camera state

and queues it for upload to the support server, where training happens.

Nothing here depends on Qt. The app feeds it weight readings and frames and
asks it what is pending; tests drive it the same way.
"""
from __future__ import annotations

import base64
import csv
import datetime as dt
import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except Exception:                       # pragma: no cover - the app always has it
    cv2 = None

log = logging.getLogger("collection")

#: weight must hold within this band for SETTLE_SECONDS to count as settled
SETTLE_BAND_KG = 0.002
SETTLE_SECONDS = 0.8
#: an addition smaller than this is noise, a crumb, or a hand resting on the box
MIN_ADDITION_KG = 0.005
#: frames kept per side of an addition
FRAMES_PER_SIDE = 3
FRAME_SPACING_S = 0.25
JPEG_QUALITY = 90


@dataclass
class Product:
    code: str
    name_fa: str
    name_en: str = ""
    unit: str = "kg"
    group: str = ""
    price_per_kg: float = 0.0       # 0 until Adad supplies prices


def load_products(path: str) -> List[Product]:
    """The product list, in file order. Codes are the ones Adad will use."""
    out: List[Product] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            code = (row.get("product_code") or "").strip()
            if code:
                try:
                    price = float((row.get("price_per_kg") or "0").replace(",", "").strip() or 0)
                except ValueError:
                    raise ValueError(f"product {code}: price_per_kg is not a number in {path}")
                out.append(Product(code, (row.get("name_fa") or "").strip(), (row.get("name_en") or "").strip(),
                                   (row.get("unit") or "kg").strip(), (row.get("group") or "").strip(), price))
    seen = set()
    for p in out:
        if p.code in seen:
            raise ValueError(f"product code {p.code} appears twice in {path}")
        seen.add(p.code)
    return out


PRODUCT_COLUMNS = ["product_code", "name_fa", "name_en", "unit", "group", "price_per_kg"]
#: codes made up here for a pastry Adad has no id for. Adad's ids are plain
#: numbers, so a letter in front can never clash with one it hands out later.
NEW_CODE_PREFIX = "N"


def new_product_code(products: List[Product]) -> str:
    used = {p.code for p in products}
    n = 1
    while f"{NEW_CODE_PREFIX}{n}" in used:
        n += 1
    return f"{NEW_CODE_PREFIX}{n}"


def save_product(src: str, dst: str, product: Product) -> None:
    """Add ``product`` to the list in ``src``, or change the one with its code, and write it to ``dst``.

    The two differ the first time: the list that came with the program is
    read-only, the shop's own copy next to the exe is what gets edited. Columns
    this app does not know are kept. The byte-order mark is for Excel, which
    shows Persian names as rubbish without it.
    """
    with open(src, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    columns += [c for c in PRODUCT_COLUMNS if c not in columns]
    price = product.price_per_kg
    values = {"product_code": product.code, "name_fa": product.name_fa, "name_en": product.name_en,
              "unit": product.unit, "group": product.group,
              "price_per_kg": str(int(price)) if float(price).is_integer() else str(price)}
    row = next((r for r in rows if (r.get("product_code") or "").strip() == product.code), None)
    if row is None:
        rows.append(values)
    else:
        row.update(values)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    tmp = dst + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, columns, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, dst)
    log.info("product %s (%s) saved in %s", product.code, product.name_fa, dst)


@dataclass
class Settled:
    weight_kg: float
    at: float
    frames: List[np.ndarray]


@dataclass
class Addition:
    """An increase in settled weight, waiting for the cashier to say what it was."""
    sample_id: str
    before: Settled
    after: Settled
    vector: Optional[np.ndarray] = None     # its embedding, once a suggestion was computed

    @property
    def added_kg(self) -> float:
        return self.after.weight_kg - self.before.weight_kg


class Collector:
    """Turns a stream of weights and frames into labelled before/after samples."""

    def __init__(self, root: str, till: str = "", extra_meta: Optional[Callable[[], Dict]] = None):
        self.root = root
        self.till = till
        self.extra_meta = extra_meta or (lambda: {})
        self.frames: Deque[Tuple[float, np.ndarray]] = deque(maxlen=40)
        self._recent: Deque[Tuple[float, float]] = deque(maxlen=200)   # (time, kg)
        self.baseline: Optional[Settled] = None
        self.pending: Optional[Addition] = None
        self.discarded = 0          # additions that were never labelled
        self.saved = 0
        self._settled_at_kg: Optional[float] = None

    def restart(self) -> None:
        """Forget what was on the scale: the next settled weight is only a starting point."""
        self.baseline = self.pending = self._settled_at_kg = None
        self._recent.clear()
        self.frames.clear()

    # ---- feeding
    def add_frame(self, frame: np.ndarray, at: Optional[float] = None) -> None:
        if frame is not None:
            self.frames.append((at if at is not None else time.time(), frame))

    def add_weight(self, kg: float, stable: bool = True, at: Optional[float] = None) -> Optional[Addition]:
        """Feed one reading. Returns a new Addition when one has just settled."""
        now = at if at is not None else time.time()
        self._recent.append((now, float(kg)))
        settled = self._settled(now, stable)
        if settled is None:
            # moving: the next settle is a new event, even at the same weight
            self._settled_at_kg = None
            return None
        # act once per settle, not on every reading while it stays settled
        if self._settled_at_kg is not None and abs(settled - self._settled_at_kg) < SETTLE_BAND_KG:
            return None
        self._settled_at_kg = settled
        snap = Settled(settled, now, self._pick_frames(now))
        if self.baseline is None:
            self.baseline = snap
            return None
        change = settled - self.baseline.weight_kg
        if change >= MIN_ADDITION_KG:
            if self.pending is not None:
                # a second addition settled before the first was labelled: the
                # first can no longer be told apart from the second
                self.discarded += 1
                log.info("addition %s discarded: another settled before it was labelled", self.pending.sample_id)
            self.pending = Addition(new_sample_id(), self.baseline, snap)
            self.baseline = snap
            return self.pending
        # a removal, a re-tare, or a change too small to be an item
        self.baseline = snap
        if change <= -MIN_ADDITION_KG and self.pending is not None:
            # something came off before the label: the before/after pair is no
            # longer what the box looks like
            self.discarded += 1
            self.pending = None
        return None

    def _settled(self, now: float, stable: bool) -> Optional[float]:
        if not stable:
            return None
        window = [kg for t, kg in self._recent if now - t <= SETTLE_SECONDS]
        span = now - min((t for t, _ in self._recent if now - t <= SETTLE_SECONDS), default=now)
        if len(window) < 3 or span < SETTLE_SECONDS * 0.75:
            return None
        if max(window) - min(window) > SETTLE_BAND_KG:
            return None
        return float(np.median(window))

    def _pick_frames(self, now: float) -> List[np.ndarray]:
        """The latest frames, spaced out a little, newest last."""
        picked: List[np.ndarray] = []
        last_t = None
        for t, f in reversed(self.frames):
            if last_t is None or last_t - t >= FRAME_SPACING_S:
                picked.append(f)
                last_t = t
            if len(picked) >= FRAMES_PER_SIDE:
                break
        return list(reversed(picked))

    # ---- labelling
    def label(self, product: Product, extra: Optional[Dict] = None) -> str:
        """Save the pending addition as ``product``. Returns the sample folder.

        ``extra`` goes into meta.json too - in a sale, what the model suggested
        and whether it billed the item by itself, so accuracy in real use can be
        measured from the samples alone.
        """
        if self.pending is None:
            raise RuntimeError("nothing is waiting for a label")
        add, self.pending = self.pending, None
        return self._save(add, product, extra or {})

    def skip(self) -> None:
        if self.pending is not None:
            self.discarded += 1
            self.pending = None

    def _save(self, add: Addition, product: Product, extra: Dict) -> str:
        day = dt.datetime.fromtimestamp(add.after.at).strftime("%Y-%m-%d")
        folder = os.path.join(self.root, day, add.sample_id)
        os.makedirs(folder, exist_ok=True)
        names = []
        for side, frames in (("before", add.before.frames), ("after", add.after.frames)):
            for i, f in enumerate(frames):
                name = f"{side}_{i}.jpg"
                ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                if ok:
                    with open(os.path.join(folder, name), "wb") as fh:
                        fh.write(buf.tobytes())
                    names.append(name)
        meta = {
            "sample_id": add.sample_id,
            "till": self.till,
            "product_code": product.code,
            "product_name_fa": product.name_fa,
            "product_name_en": product.name_en,
            "weight_before_kg": round(add.before.weight_kg, 4),
            "weight_after_kg": round(add.after.weight_kg, 4),
            "added_kg": round(add.added_kg, 4),
            "settled_before_at": dt.datetime.fromtimestamp(add.before.at).isoformat(timespec="seconds"),
            "settled_after_at": dt.datetime.fromtimestamp(add.after.at).isoformat(timespec="seconds"),
            "labelled_at": dt.datetime.now().isoformat(timespec="seconds"),
            "files": names,
        }
        meta.update(self.extra_meta())
        meta.update(extra)
        tmp = os.path.join(folder, "meta.json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, os.path.join(folder, "meta.json"))    # meta.json last: a sample is complete or absent
        self.saved += 1
        log.info("sample %s saved: %s %+.3f kg", add.sample_id, product.code, add.added_kg)
        return folder


def sample_code(meta: Dict) -> Optional[str]:
    """Which product a saved sample teaches, or None when it must not be learnt from.

    Adad's samples carry its product id, which is what the product list is
    keyed by. Its product codes are mostly empty and, where they exist, are
    another product's id (Danish pastry is id 3 with code "1", which is the
    id of a different pastry), so the id wins whenever a sample has one.

    ``auto_added`` marks a line Adad billed on the model's own word. Nobody
    said that name was right, and a model fed its own answers only grows surer
    of its mistakes, so those are kept but not learnt from.
    """
    if meta.get("line_removed") or meta.get("rejected") or meta.get("auto_added"):
        return None
    code = meta.get("product_id")
    if code is None or code == "":
        code = meta.get("product_code")
    return None if code is None else str(code)


@dataclass
class SampleRef:
    """A sample on disk, as the teaching screen lists it."""
    sample_id: str
    folder: str
    code: str
    picture: str            # one after-frame
    taught: bool            # shown to the camera on purpose, not a sale


def list_samples(root: str) -> List[SampleRef]:
    """Every usable sample under ``root``, oldest first."""
    out: List[SampleRef] = []
    if not os.path.isdir(root):
        return out
    for day in sorted(os.listdir(root)):
        dpath = os.path.join(root, day)
        if not os.path.isdir(dpath):
            continue
        for sid in sorted(os.listdir(dpath)):
            ref = sample_ref(os.path.join(dpath, sid))
            if ref is not None:
                out.append(ref)
    return out


def sample_ref(folder: str) -> Optional[SampleRef]:
    try:
        with open(os.path.join(folder, "meta.json"), "r", encoding="utf-8") as fh:
            meta = json.load(fh)
    except (OSError, ValueError):
        return None
    code = sample_code(meta)
    after = sorted(f for f in meta.get("files", []) if f.startswith("after_"))
    if code is None or not after:
        return None
    return SampleRef(meta.get("sample_id") or os.path.basename(folder), folder, code,
                     os.path.join(folder, after[-1]), meta.get("mode") == "teach")


def reject(folder: str) -> None:
    """Stop learning from a sample (a hand in the picture, the wrong pastry). The pictures stay on disk."""
    _update_meta(folder, {"rejected": True, "rejected_at": dt.datetime.now().isoformat(timespec="seconds")})
    log.info("sample %s rejected", os.path.basename(folder))


def _update_meta(folder: str, changes: Dict) -> None:
    path = os.path.join(folder, "meta.json")
    with open(path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    meta.update(changes)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    mark = os.path.join(folder, UPLOADED_MARK)
    if os.path.exists(mark):
        os.remove(mark)                 # the server must get the change too


def relabel(folder: str, product: Product, **extra) -> None:
    """Change a saved sample's product (the cashier corrected it) and re-upload it."""
    path = os.path.join(folder, "meta.json")
    with open(path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    old = meta.get("product_code")
    changes = {"product_code": product.code, "product_name_fa": product.name_fa,
               "product_name_en": product.name_en,
               "relabelled_at": dt.datetime.now().isoformat(timespec="seconds")}
    if old != product.code:
        changes["relabelled_from"] = old
    _update_meta(folder, {**changes, **extra})
    log.info("sample %s relabelled: %s -> %s", meta.get("sample_id"), old, product.code)


def new_sample_id() -> str:
    return dt.datetime.now().strftime("%H%M%S") + "-" + uuid.uuid4().hex[:6]


# --------------------------------------------------------------------------- #
# Upload
# --------------------------------------------------------------------------- #
UPLOADED_MARK = ".uploaded"


def pending_uploads(root: str) -> List[str]:
    """Complete samples (meta.json present) not yet acknowledged by the server."""
    out = []
    if not os.path.isdir(root):
        return out
    for day in sorted(os.listdir(root)):
        dpath = os.path.join(root, day)
        if not os.path.isdir(dpath):
            continue
        for sid in sorted(os.listdir(dpath)):
            s = os.path.join(dpath, sid)
            if os.path.isfile(os.path.join(s, "meta.json")) and not os.path.exists(os.path.join(s, UPLOADED_MARK)):
                out.append(s)
    return out


def sample_body(folder: str, till: str) -> Dict:
    with open(os.path.join(folder, "meta.json"), "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    files = {}
    for name in meta.get("files", []):
        with open(os.path.join(folder, name), "rb") as fh:
            files[name] = base64.b64encode(fh.read()).decode("ascii")
    return {"till": till, "day": os.path.basename(os.path.dirname(folder)),
            "sample_id": meta["sample_id"], "meta": meta, "files": files}


class Uploader:
    """Sends saved samples to the server in the background, oldest first.

    A sample is marked uploaded only when the server says it stored it, so a
    till that is offline for a day simply catches up when it is back.
    """

    def __init__(self, root: str, till: str, post: Callable[[str, Dict], Dict], every_s: float = 30.0):
        self.root, self.till, self.post, self.every_s = root, till, post, every_s
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.sent = 0
        self.queued = 0         # as of the last look. Finding out reads the whole samples folder (0.2 s for
                                # 1237 samples), which the window must never do itself: it froze the picture
        self.last_error = ""

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="SampleUploader", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set(); self._wake.set()

    def nudge(self) -> None:
        self._wake.set()

    def run_once(self) -> int:
        """Upload everything pending; returns how many went up."""
        n = 0
        waiting = pending_uploads(self.root)
        self.queued = len(waiting)
        for folder in waiting:
            if self._stop.is_set():
                break
            try:
                reply = self.post("/samples", sample_body(folder, self.till))
            except Exception as exc:
                self.last_error = str(exc)
                log.warning("sample upload failed (%s); will retry", exc)
                break
            if not reply.get("ok"):
                self.last_error = str(reply)
                break
            open(os.path.join(folder, UPLOADED_MARK), "w").close()
            n += 1
            self.sent += 1
            self.queued -= 1
        if n:
            self.last_error = ""
        return n

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.run_once()
            self._wake.wait(self.every_s)
            self._wake.clear()
