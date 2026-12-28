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
  * the classifier: ranks right, retrains in the background after a sale or a
    correction, and whole-picture / frames options embed each picture once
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
    import torch
    # as in the app (ai.num_threads): with more threads than free cores the
    # classifier's training crawls, and a test must not hang on a busy machine
    torch.set_num_threads(1)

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
    dim = g2.vectors.shape[1]
    for i in range(5):
        g2.add(f"taught{i}", "red", np.eye(dim, dtype=np.float32)[i], taught=True)
    check("pictures shown on purpose count as samples", g2.count("red") == 8 and g2.sold("red") == 3)
    check("but not towards billing without asking", not S.confident([Cd("red", 0.95), Cd("blue", 0.5)], g2, 0.85, 0.08, 4))
    g2.remove("taught0"); g2.remove("no such sample")
    check("a sample can be taken out again", g2.count("red") == 7 and len(g2.ids) == len(g2.codes) == len(g2.vectors))
    for i in range(1, 5):
        g2.remove(f"taught{i}")
    check("and the sales are left", g2.count("red") == g2.sold("red") == 3 and not g2.taught)

    print("\n[6b] how many buttons: one when sure, two or three when in doubt")
    Cd = S.Candidate
    check("a sure answer is one button", S.shortlist([Cd("a", 0.97), Cd("b", 0.02), Cd("c", 0.01)], 0.9) == 1)
    check("two close answers are a choice of two", S.shortlist([Cd("a", 0.55), Cd("b", 0.40), Cd("c", 0.03)], 0.9) == 2)
    check("a spread-out answer shows all three", S.shortlist([Cd("a", 0.40), Cd("b", 0.25), Cd("c", 0.15)], 0.9) == 3)
    check("nothing to show is nothing", S.shortlist([], 0.9) == 0)

    print("\n[7] a picked sample carries what was suggested")
    bb, aa, _ = addition("green")
    col.pending = C.Addition(C.new_sample_id(), C.Settled(0.1, 1.0, bb), C.Settled(0.2, 2.0, aa))
    f = col.label(prods["green"], {"mode": "sale", "auto": False,
                                    "suggested": [{"product_code": "green", "score": 0.9}]})
    m = json.load(open(os.path.join(f, "meta.json"), encoding="utf-8"))
    check("mode, auto and suggestions are saved", m["mode"] == "sale" and m["auto"] is False
          and m["suggested"][0]["product_code"] == "green")

    print("\n[7b] the classifier")
    g3 = S.Gallery(fake_embed, cache_name="gallery_clf.npy", classifier=True)
    g3.load(root)
    check("trained once the samples are loaded", g3.clf is not None and sorted(g3.clf.codes) == ["blue", "green", "red"])
    right = 0
    for c in ("red", "blue", "green"):
        bb, aa, _ = addition(c, already=[(40, 40, [k for k in COLOURS if k != c][0])])
        cands = g3.rank(g3.embed_addition(bb, aa), 3)
        right += cands[0].product_code == c
    check("3 of 3 right", right == 3, f"{right}/3")
    check("scores are probabilities, best first",
          abs(sum(cd.score for cd in cands) - 1) < 0.01 and cands[0].score >= cands[1].score >= cands[2].score,
          str(cands))
    bb, aa, _ = addition("red")
    g3.add("new-yellow", "yellow", g3.embed_addition(bb, aa))
    check("a confirmed sale of a new product retrains in the background",
          g3.wait_trained() and "yellow" in g3.clf.codes)
    g3.relabel("new-yellow", "red")
    check("a correction retrains too", g3.wait_trained() and "yellow" not in g3.clf.codes)
    for i in range(5):                                       # a burst of sales: runs are queued, none lost
        g3.add(f"burst-{i}", f"p{i}", g3.embed_addition(bb, aa))
    check("a burst of sales ends with every product learnt",
          g3.wait_trained() and all(f"p{i}" in g3.clf.codes for i in range(5)))
    check("a single product is not a classifier", S.LinearClassifier.fit(np.eye(3, dtype=np.float32), ["a"] * 3) is None)

    print("\n[7c] whole picture and frames")
    seen = []
    def batch(ims):
        seen.append(len(ims))
        return np.stack([fake_embed(i) for i in ims])
    gw = S.Gallery(fake_embed, batch, whole=True, frames=1)
    bb, aa, _ = addition("red")
    v = gw.embed_addition(bb, aa)
    check("frames=1, whole: two pictures in one batch (the change and the whole frame)", seen == [2], str(seen))
    check("the vector is both halves", v.shape[0] == 2 * 64 and abs(np.linalg.norm(v) - 1) < 1e-5)
    seen.clear()
    gw.embed_addition(bb, [bb[0]])                           # nothing changed: the crop is the frame itself
    check("an unchanged frame is embedded once, not twice", seen == [1], str(seen))
    seen.clear()
    S.Gallery(fake_embed, batch, whole=True, frames=0).embed_addition(bb, aa)
    check("frames=0 uses every frame", seen == [6], str(seen))
    check("each backbone keeps its own cache file", os.path.isfile(os.path.join(folder, "gallery_clf.npy"))
          and os.path.isfile(os.path.join(folder, S.CACHE_NAME)))

    print("\n[7d] Adad's samples (product id, no code; deleted lines)")
    ad = os.path.join(TMP, "adad", "2026-12-01")
    for sid, meta in (("s1", {"product_code": None, "product_id": 72}),
                      ("s2", {"product_code": "", "product_id": 3, "line_removed": True}),
                      # Adad gives a few products a code that is ANOTHER product's id
                      ("s3", {"product_code": "1", "product_id": 3})):
        os.makedirs(os.path.join(ad, sid))
        bb, aa, _ = addition("red")
        cv2.imwrite(os.path.join(ad, sid, "before_0.jpg"), bb[0]); cv2.imwrite(os.path.join(ad, sid, "after_0.jpg"), aa[0])
        meta.update(sample_id=sid, files=["before_0.jpg", "after_0.jpg"])
        json.dump(meta, open(os.path.join(ad, sid, "meta.json"), "w"))
    ga = S.Gallery(fake_embed)
    ga.load(os.path.join(TMP, "adad"))
    check("labelled by product id, deleted lines left out", ga.ids == ["s1", "s3"] and ga.codes[0] == "72",
          f"{ga.ids} {ga.codes}")
    check("the id wins over a product code, so the name shown is the right one", ga.codes[1] == "3", str(ga.codes))
    ours = os.path.join(TMP, "ours", "2026-12-01", "t1")
    os.makedirs(ours)
    bb, aa, _ = addition("red")
    cv2.imwrite(os.path.join(ours, "after_0.jpg"), aa[0])
    json.dump({"sample_id": "t1", "product_code": "72", "files": ["after_0.jpg"]}, open(os.path.join(ours, "meta.json"), "w"))
    go = S.Gallery(fake_embed)
    go.load(os.path.join(TMP, "ours"))
    check("a sample this app saved is labelled by the code it was sold as", go.codes == ["72"], str(go.codes))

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
