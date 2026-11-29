"""
test_suggest.py
---------------
Suggestions for the item just added to the box, from labelled samples.

Uses a colour-histogram stand-in for the network so it runs without torch; what
is tested is the plumbing around the model:
  * only the changed region is looked at, so what is already in the box does
    not decide the answer
  * products are ranked by their nearest sample; the right one comes first
  * embeddings are cached on disk and not recomputed on the next start
  * a relabelled sample counts for its new product, on disk and in memory,
    and is queued to upload again
  * billing without asking needs score, lead and enough samples
  * prices load from the product list

Run:  python tests/test_suggest.py
"""
import os, sys, json, shutil, tempfile, traceback
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ok = {"all": True}
FAILED = []
def check(name, cond, detail=""):
    if not cond:
        ok["all"] = False
        FAILED.append((name, detail))
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))


TMP = tempfile.mkdtemp(prefix="aipos_suggest_")
try:
    import collection as C
    import suggest as S

    calls = {"n": 0}
    def fake_embed(img):
        """Colour histogram: tells a red thing from a blue thing, like a tiny network."""
        calls["n"] += 1
        h = cv2.calcHist([img], [0, 1, 2], None, [4, 4, 4], [0, 256] * 3).reshape(-1)
        return h.astype(np.float32)

    COLOURS = {"red": (30, 30, 220), "blue": (220, 60, 30), "green": (40, 200, 40)}
    rng = np.random.default_rng(3)

    def tray(already=()):
        img = np.full((240, 320, 3), 200, np.uint8)
        for (x, y, col) in already:
            cv2.circle(img, (x, y), 28, COLOURS[col], -1)
        return img

    def addition(col, already=()):
        x, y = int(rng.integers(60, 260)), int(rng.integers(60, 180))
        b = tray(already)
        a = b.copy()
        cv2.circle(a, (x, y), 30, COLOURS[col], -1)
        noise = lambda im: np.clip(im.astype(np.int16) + rng.integers(-4, 5, im.shape), 0, 255).astype(np.uint8)
        return [noise(b) for _ in range(3)], [noise(a) for _ in range(3)], (x, y)

    print("\n[1] only the change is looked at")
    b, a, (x, y) = addition("red")
    box = S.diff_box(b[0], a[0])
    check("the change is found", box is not None)
    if box:
        x0, y0, x1, y1 = box
        check("around the new item", x0 <= x - 30 and x1 >= x + 30 and y0 <= y - 30 and y1 >= y + 30
              and (x1 - x0) < 120, str(box))
    check("an unchanged frame gives no box", S.diff_box(b[0], b[1]) is None)

    print("\n[2] a gallery of labelled samples on disk")
    root = os.path.join(TMP, "samples")
    col = C.Collector(root, "till")
    prods = {c: C.Product(c, c) for c in ("red", "blue", "green")}
    for c in ("red", "blue", "green"):
        for _ in range(3):
            bb, aa, _ = addition(c)
            col.pending = C.Addition(C.new_sample_id(), C.Settled(0.1, 1.0, bb), C.Settled(0.2, 2.0, aa))
            col.label(prods[c])
    g = S.Gallery(fake_embed)
    check("all samples load", g.load(root) == 9 and g.count("red") == 3)
    check("embeddings are cached beside them",
          sum(len([f for f in fs if f == S.CACHE_NAME]) for _, _, fs in os.walk(root)) == 9)

    print("\n[3] the new item is named, whatever is already in the box")
    right = 0
    for c in ("red", "blue", "green"):
        others = [k for k in COLOURS if k != c]
        bb, aa, _ = addition(c, already=[(40, 40, others[0]), (290, 200, others[1])])
        cands = g.rank(g.embed_addition(bb, aa), 3)
        right += cands[0].product_code == c
    check("3 of 3 right with other items in the box", right == 3, f"{right}/3")
    bb, aa, _ = addition("red", already=[(40, 40, "blue"), (290, 200, "blue")])
    cands = g.rank(g.embed_addition(bb, aa), 3)
    check("three candidates, best first", len(cands) == 3 and cands[0].score >= cands[1].score >= cands[2].score)

    print("\n[4] a second start uses the cache")
    calls["n"] = 0
    g2 = S.Gallery(fake_embed)
    g2.load(root)
    check("nothing is embedded again", calls["n"] == 0 and len(g2.ids) == 9, f"calls={calls['n']}")

    print("\n[5] correcting a label")
    folder = os.path.join(root, os.listdir(root)[0], sorted(os.listdir(os.path.join(root, os.listdir(root)[0])))[0])
    meta = json.load(open(os.path.join(folder, "meta.json"), encoding="utf-8"))
    open(os.path.join(folder, C.UPLOADED_MARK), "w").close()
    new = "blue" if meta["product_code"] != "blue" else "green"
    C.relabel(folder, prods[new], corrected=True)
    meta2 = json.load(open(os.path.join(folder, "meta.json"), encoding="utf-8"))
    check("meta carries the new code and the old one", meta2["product_code"] == new
          and meta2["relabelled_from"] == meta["product_code"] and meta2["corrected"] is True)
    check("it will be uploaded again", not os.path.exists(os.path.join(folder, C.UPLOADED_MARK)))
    before = g2.count(new)
    g2.relabel(meta["sample_id"], new)
    check("and counts for the new product in memory", g2.count(new) == before + 1)
    g2.relabel(meta["sample_id"], meta["product_code"])
    C.relabel(folder, prods[meta["product_code"]])

    print("\n[6] billing without asking")
    Cd = S.Candidate
    check("a clear, well-known winner may be billed",
          S.confident([Cd("red", 0.93), Cd("blue", 0.70)], g2, 0.85, 0.08, 3))
    check("not when it is close to the runner-up",
          not S.confident([Cd("red", 0.93), Cd("blue", 0.90)], g2, 0.85, 0.08, 3))
    check("not when the score is low", not S.confident([Cd("red", 0.80), Cd("blue", 0.50)], g2, 0.85, 0.08, 3))
    check("not with too few samples of it", not S.confident([Cd("red", 0.95), Cd("blue", 0.5)], g2, 0.85, 0.08, 4))
    check("not with no candidates", not S.confident([], g2, 0.85, 0.08, 1))

    print("\n[7] a picked sample carries what was suggested")
    bb, aa, _ = addition("green")
    col.pending = C.Addition(C.new_sample_id(), C.Settled(0.1, 1.0, bb), C.Settled(0.2, 2.0, aa))
    f = col.label(prods["green"], {"mode": "sale", "auto": False,
                                    "suggested": [{"product_code": "green", "score": 0.9}]})
    m = json.load(open(os.path.join(f, "meta.json"), encoding="utf-8"))
    check("mode, auto and suggestions are saved", m["mode"] == "sale" and m["auto"] is False
          and m["suggested"][0]["product_code"] == "green")

    print("\n[8] prices")
    pl = os.path.join(TMP, "p.csv")
    open(pl, "w", encoding="utf-8").write("product_code,name_fa,price_per_kg\n1,a,\"1,250,000\"\n2,b,\n")
    ps = C.load_products(pl)
    check("a price loads, thousands separators and all", ps[0].price_per_kg == 1250000.0, str(ps[0].price_per_kg))
    check("a missing price is 0", ps[1].price_per_kg == 0.0)
    open(pl, "w", encoding="utf-8").write("product_code,name_fa,price_per_kg\n1,a,abc\n")
    try:
        C.load_products(pl)
        check("a bad price is refused", False)
    except ValueError:
        check("a bad price is refused", True)

except Exception:
    ok["all"] = False
    traceback.print_exc()
finally:
    shutil.rmtree(TMP, ignore_errors=True)

print("\n" + ("ALL CHECKS PASSED" if ok["all"] else
              (f"{len(FAILED)} CHECK(S) FAILED" if FAILED else
               "CRASHED - the run stopped part way; see the traceback above")))
for name, detail in FAILED:
    print(f"  - {name} {detail}")
sys.exit(0 if ok["all"] else 1)
