"""
pastry_service.py
-----------------
Pastry recognition as an add-on for Adad: no window, no camera, no scale.

Adad starts this program and talks to it over its stdin and stdout, one JSON
object a line. There is no port to open and nothing to connect to from
outside, and when Adad closes, stdin ends and so does this program.

Adad sends
    {"cmd": "load", "folder": <its training_samples folder>}
    {"cmd": "suggest", "id": 7, "before": [<jpeg, base64>...], "after": [...]}
    {"cmd": "learn", "folder": <a sample folder just written>}
    {"cmd": "forget", "sample_id": "142935-d5d308"}
    {"cmd": "quit"}
and gets
    {"event": "hello", "version": ...}
    {"event": "loading", "done": 120, "total": 1237}
    {"event": "ready", "samples": 1163, "products": 139}
    {"event": "suggestion", "id": 7, "candidates": [{"product_id": "3", "p": 0.97, "samples": 41}],
     "show": 1, "auto": false, "ms": 640}
    {"event": "suggestion", "id": 7, "error": "loading"}      nothing to say yet
    {"event": "learnt", "samples": 1164, "products": 139}
    {"event": "error", "message": ...}

"auto" is true when the first candidate may be billed without asking: at least
99% sure, clearly ahead of the second, and at least 20 real sales of it seen.
On 1237 real sales that rule covered 28% of them and was right 98.3% of the time.
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import logging.handlers
import os
import queue
import sys
import threading
import time
from typing import BinaryIO, Callable, List, Optional

import numpy as np

import suggest

VERSION = "1.0.0"
TOP = 3
AUTO_MIN_SCORE, AUTO_MIN_MARGIN, AUTO_MIN_SAMPLES = 0.99, 0.08, 20
FRAMES = 1            # the after-frames are 0.3 s apart on a settled scale: one is enough

log = logging.getLogger("service")


def base_dir() -> str:
    return getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__))


def decode(pictures: List[str]) -> list:
    import cv2
    out = [cv2.imdecode(np.frombuffer(base64.b64decode(p), np.uint8), cv2.IMREAD_COLOR) for p in pictures]
    return [p for p in out if p is not None]


class Service:
    """Answers one Adad. ``make_extractor`` is called on the worker, so a slow
    start never blocks reading the pipe."""

    def __init__(self, out: BinaryIO, make_extractor: Callable[[], object]):
        self.out = out
        self.make_extractor = make_extractor
        self.gallery: Optional[suggest.Gallery] = None
        self.ready = False
        self._out_lock = threading.Lock()
        self._latest = None                      # the newest suggest id: older ones are not worth answering
        self._asks: "queue.Queue" = queue.Queue()
        self._jobs: "queue.Queue" = queue.Queue()

    # ---- talking
    def send(self, **event) -> None:
        line = (json.dumps(event) + "\n").encode("ascii")
        with self._out_lock:
            try:
                self.out.write(line)
                self.out.flush()
            except (OSError, ValueError):        # Adad is gone; the read loop ends too
                pass

    def run(self, lines: BinaryIO) -> None:
        self.send(event="hello", version=VERSION)
        for target in (self._answer_loop, self._job_loop):
            threading.Thread(target=target, daemon=True).start()
        for raw in lines:
            try:
                msg = json.loads(raw)
                cmd = msg.get("cmd")
            except (ValueError, AttributeError):
                log.warning("not a message: %r", raw[:80])
                continue
            if cmd == "quit":
                break
            if cmd == "suggest":
                self._latest = msg.get("id")
                self._asks.put(msg)
            elif cmd in ("load", "learn", "forget"):
                self._jobs.put(msg)
            else:
                log.warning("unknown command %r", cmd)

    # ---- suggesting: its own thread, so learning never makes the cashier wait
    def _answer_loop(self) -> None:
        while True:
            msg = self._asks.get()
            if msg.get("id") != self._latest:
                continue
            try:
                self._answer(msg)
            except Exception as exc:
                log.exception("suggesting")
                self.send(event="suggestion", id=msg.get("id"), error=str(exc) or type(exc).__name__)

    def _answer(self, msg: dict) -> None:
        t0 = time.perf_counter()
        ident, g = msg.get("id"), self.gallery
        if not self.ready or g is None:
            return self.send(event="suggestion", id=ident, error="loading")
        after = decode(msg.get("after") or [])
        if not after:
            return self.send(event="suggestion", id=ident, error="no picture")
        cands = []
        if g.clf is not None:                    # two products at least; before that there is nothing to choose
            cands = g.rank(g.embed_addition(decode(msg.get("before") or []), after), top_k=TOP)
        self.send(event="suggestion", id=ident,
                  candidates=[{"product_id": c.product_code, "p": c.score, "samples": g.sold(c.product_code)}
                              for c in cands],
                  show=suggest.shortlist(cands),
                  auto=suggest.confident(cands, g, AUTO_MIN_SCORE, AUTO_MIN_MARGIN, AUTO_MIN_SAMPLES),
                  ms=round(1000 * (time.perf_counter() - t0)))

    # ---- loading and learning
    def _job_loop(self) -> None:
        while True:
            msg = self._jobs.get()
            try:
                getattr(self, "_do_" + msg["cmd"])(msg)
            except Exception as exc:
                log.exception("%s", msg.get("cmd"))
                self.send(event="error", message=f"{msg.get('cmd')}: {exc}")

    def _counts(self) -> dict:
        return {"samples": len(self.gallery.ids), "products": len(set(self.gallery.codes))}

    def _do_load(self, msg: dict) -> None:
        self.ready = False
        ex = self.make_extractor()
        g = suggest.Gallery(ex.embed, ex.embed_batch, cache_name=f"gallery_{ex.backbone_id}_w1_f{FRAMES}.npy",
                            whole=True, frames=FRAMES, classifier=True, fit=suggest.LinearClassifier.fit_numpy)
        said = [0.0]

        def progress(done: int, total: int) -> None:
            if done == total or time.time() - said[0] > 0.5:
                said[0] = time.time()
                self.send(event="loading", done=done, total=total)

        t0 = time.time()
        g.load(msg["folder"], progress)
        self.gallery, self.ready = g, True
        log.info("ready in %.1fs: %s", time.time() - t0, self._counts())
        self.send(event="ready", **self._counts())

    def _do_learn(self, msg: dict) -> None:
        if self.gallery is not None and self.gallery.learn_folder(msg["folder"]):
            self.send(event="learnt", **self._counts())

    def _do_forget(self, msg: dict) -> None:
        if self.gallery is not None:
            self.gallery.remove(msg["sample_id"])
            self.send(event="learnt", **self._counts())


def setup_log() -> None:
    folder = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "AdadPastryAI")
    handler: logging.Handler
    try:
        os.makedirs(folder, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(os.path.join(folder, "pastry-ai.log"), maxBytes=1_000_000,
                                                       backupCount=1, encoding="utf-8")
    except OSError:
        handler = logging.StreamHandler(sys.stderr)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[handler])


def model_path() -> str:
    import onnx_engine
    for folder in ("models", "models-ai"):
        path = os.path.join(base_dir(), folder, onnx_engine.MODEL_FILE)
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(onnx_engine.MODEL_FILE)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", action="store_true")
    ap.add_argument("--threads", type=int, default=1)      # two were slower on a busy till
    args = ap.parse_args()
    if args.version:
        print(VERSION)
        return 0
    setup_log()

    def make():
        import onnx_engine
        return onnx_engine.OnnxExtractor(model_path(), args.threads)

    log.info("pastry-ai %s started", VERSION)
    Service(sys.stdout.buffer, make).run(sys.stdin.buffer)
    log.info("stopped")
    sys.stdout.flush()
    os._exit(0)                                  # do not wait for a picture still being worked on


if __name__ == "__main__":
    sys.exit(main())
