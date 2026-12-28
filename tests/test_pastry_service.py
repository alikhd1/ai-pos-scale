"""The add-on for Adad (pastry_service.py), driven over real pipes as Adad drives it.

    python tests/test_pastry_service.py [path to adad-pastry-ai.exe]

With the path of a built package, that is what is tested instead of the source.
"""
import base64
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FAILS = 0


def check(ok, what):
    global FAILS
    print(("PASS  " if ok else "FAIL  ") + what, flush=True)
    FAILS += not ok


PAN = np.full((240, 320, 3), 90, np.uint8)
KINDS = {"3": ((40, 60, 200), "circle"), "7": ((60, 190, 90), "square"), "9": ((200, 120, 40), "line")}


def picture(kind, rng):
    im = PAN.copy()
    colour, shape = KINDS[kind]
    x, y = int(rng.integers(90, 230)), int(rng.integers(80, 160))
    if shape == "circle":
        cv2.circle(im, (x, y), 45, colour, -1)
    elif shape == "square":
        cv2.rectangle(im, (x - 40, y - 40), (x + 40, y + 40), colour, -1)
    else:
        cv2.line(im, (x - 60, y - 30), (x + 60, y + 30), colour, 22)
    return im


def jpg(im):
    return cv2.imencode(".jpg", im)[1].tobytes()


def save(root, sid, kind, rng, **extra):
    folder = os.path.join(root, "2026-12-28", sid)
    os.makedirs(folder)
    for name, im in (("before_0.jpg", PAN), ("after_0.jpg", picture(kind, rng))):
        with open(os.path.join(folder, name), "wb") as fh:
            fh.write(jpg(im))
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"sample_id": sid, "product_id": int(kind), "files": ["before_0.jpg", "after_0.jpg"], **extra}, fh)
    return folder


class Adad:
    def __init__(self, cmd):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.q = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            self.q.put(json.loads(line))

    def say(self, **msg):
        self.p.stdin.write((json.dumps(msg) + "\n").encode())
        self.p.stdin.flush()

    def wait(self, event, timeout=300, **match):
        end = time.time() + timeout
        while time.time() < end:
            try:
                got = self.q.get(timeout=max(0.01, end - time.time()))
            except queue.Empty:
                break
            if got["event"] == event and all(got.get(k) == v for k, v in match.items()):
                return got
        raise AssertionError(f"no {event} {match} in {timeout}s")

    def ask(self, ident, after, before=PAN):
        self.say(cmd="suggest", id=ident, before=[base64.b64encode(jpg(before)).decode()],
                 after=[base64.b64encode(jpg(after)).decode()])


def main():
    exe = sys.argv[1] if len(sys.argv) > 1 else None
    if not exe and not os.path.isfile(os.path.join(ROOT, "models-ai", "dinov2_vits14.onnx")):
        print("SKIP  models-ai/dinov2_vits14.onnx is missing: run tools/export_onnx.py")
        return 0
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        for i in range(22):
            save(root, f"a{i:02}", "3", rng)
        for i in range(6):
            save(root, f"b{i:02}", "7", rng)
        save(root, "z-removed", "9", rng, line_removed=True)
        save(root, "z-auto", "9", rng, auto_added=True)
        os.makedirs(os.path.join(root, "2026-12-28", "unfinished"))
        a = Adad([exe] if exe else [sys.executable, "-X", "utf8", os.path.join(ROOT, "pastry_service.py")])
        try:
            check(bool(a.wait("hello")["version"]), "says hello")
            a.say(cmd="load", folder=root)
            a.ask(1, picture("3", rng))
            check(a.wait("suggestion", id=1).get("error") == "loading", "asked while loading: says so at once")
            ready = a.wait("ready")
            check((ready["samples"], ready["products"]) == (28, 2),
                  f"loads the usable samples only, not removed, self-billed or unfinished ones ({ready})")
            a.ask(2, picture("3", rng))
            s = a.wait("suggestion", id=2)
            top = s["candidates"][0]
            check(top["product_id"] == "3" and top["samples"] == 22, f"names the product ({s})")
            check(s["auto"] == (top["p"] >= 0.99) and 1 <= s["show"] <= 2, "auto only when at least 99% sure")
            a.ask(3, picture("7", rng))
            s = a.wait("suggestion", id=3)
            check(s["candidates"][0]["product_id"] == "7" and s["auto"] is False,
                  "a product with 6 sales is suggested, never billed by itself")
            # a new product is learnt from its sales, without a restart
            for i in range(5):
                a.say(cmd="learn", folder=save(root, f"c{i:02}", "9", rng))
            for _ in range(5):
                learnt = a.wait("learnt")
            check((learnt["samples"], learnt["products"]) == (33, 3), "learns five sales of a new product")
            for n in range(4, 24):
                a.ask(n, picture("9", rng))
                s = a.wait("suggestion", id=n)
                if s["candidates"][0]["product_id"] == "9":
                    break
                time.sleep(0.3)
            check(s["candidates"][0]["product_id"] == "9", "and then suggests it")
            a.say(cmd="forget", sample_id="c00")
            check(a.wait("learnt")["samples"] == 32, "a deleted line is forgotten")
            a.p.stdin.write(b"rubbish\n{\"cmd\": \"dance\"}\n")
            a.say(cmd="learn", folder=os.path.join(root, "nowhere"))
            a.say(cmd="suggest", id=90, before=[], after=["bm90IGEgcGljdHVyZQ=="])
            check(bool(a.wait("suggestion", id=90).get("error")), "rubbish on the pipe is survived")
            for n in range(100, 106):            # the scale settles again and again: only the last one matters
                a.ask(n, picture("3", rng))
            check(a.wait("suggestion", id=105)["candidates"][0]["product_id"] == "3", "the newest question is answered")
            a.p.stdin.close()
            check(a.p.wait(15) == 0, "ends when Adad closes")
        finally:
            a.p.kill()
    print("ALL PASSED" if not FAILS else f"{FAILS} FAILED")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
