"""
test_collection.py
------------------
Collection mode: settled weight increases become labelled before/after samples.

The cases that matter in a bakery, driven with a scripted scale and camera:
  * adding a pastry produces exactly one pending addition, with the right weight
  * weight that is still moving does not count, nor does a few grams of noise
  * the before frames come from before, the after frames from after
  * labelling writes the images and meta.json - meta last, so a sample on disk
    is either complete or absent
  * a second addition before the first is labelled discards the first (they
    can no longer be told apart), and so does taking something off
  * the uploader marks a sample done only when the server says so, and a
    failing server leaves everything queued for next time
  * the product list refuses duplicate codes

Run:  python tests/test_collection.py
"""
import os, sys, json, shutil, tempfile, traceback
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ok = {"all": True}
FAILED = []
def check(name, cond, detail=""):
    if not cond:
        ok["all"] = False
        FAILED.append((name, detail))
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))


TMP = tempfile.mkdtemp(prefix="aipos_collect_")
try:
    import collection as C

    def frame(value):
        return np.full((48, 64, 3), value, np.uint8)

    class Clock:
        t = 1_700_000_000.0

    def feed(col, kg, seconds, shade, stable=True):
        """kg held for `seconds`, readings every 0.1 s, frames of `shade`."""
        out = None
        for _ in range(int(seconds * 10)):
            Clock.t += 0.1
            col.add_frame(frame(shade), at=Clock.t)
            got = col.add_weight(kg, stable, at=Clock.t)
            out = got or out
        return out

    P = C.Product("1003", "ناپلئونی", "Napoleon")

    print("\n[1] an addition settles once, with the right weight")
    col = C.Collector(os.path.join(TMP, "s1"), "till")
    feed(col, 0.250, 1.5, 10)                 # an empty box on the scale: the baseline
    check("the first settle is only a baseline", col.pending is None and col.baseline is not None)
    feed(col, 0.31, 0.3, 50, stable=False)    # pastry going in, scale moving
    check("moving weight does not count", col.pending is None)
    add = feed(col, 0.370, 1.5, 200)
    check("one addition", add is not None and col.pending is add)
    check("of the right size", add is not None and abs(add.added_kg - 0.120) < 1e-6, f"{add and add.added_kg}")
    check("before frames are from before", add is not None and all(f.mean() == 10 for f in add.before.frames),
          str([f.mean() for f in add.before.frames]) if add else "")
    check("after frames are from after", add is not None and all(f.mean() == 200 for f in add.after.frames))
    check("several frames each side", add is not None and len(add.after.frames) == C.FRAMES_PER_SIDE)
    again = feed(col, 0.370, 1.5, 200)
    check("staying settled does not repeat it", again is None)

    print("\n[2] noise is not an item")
    col2 = C.Collector(os.path.join(TMP, "s2"), "till")
    feed(col2, 0.250, 1.5, 10)
    feed(col2, 0.253, 1.5, 12)
    check("3 g is ignored", col2.pending is None)

    print("\n[3] labelling writes a complete sample")
    folder = col.label(P)
    meta = json.load(open(os.path.join(folder, "meta.json"), encoding="utf-8"))
    check("meta carries the product code", meta["product_code"] == "1003", str(meta.get("product_code")))
    check("and the weights", meta["weight_before_kg"] == 0.25 and meta["weight_after_kg"] == 0.37
          and meta["added_kg"] == 0.12, json.dumps({k: meta[k] for k in ("weight_before_kg", "weight_after_kg", "added_kg")}))
    imgs = sorted(f for f in os.listdir(folder) if f.endswith(".jpg"))
    check("before and after images are on disk", len(imgs) == 2 * C.FRAMES_PER_SIDE, str(imgs))
    check("nothing is left pending", col.pending is None and col.saved == 1)

    print("\n[4] what cannot be labelled any more is discarded")
    feed(col, 0.430, 1.5, 120)
    feed(col, 0.500, 1.5, 140)
    check("a second addition before labelling replaces the first", col.pending is not None
          and abs(col.pending.added_kg - 0.070) < 1e-6 and col.discarded == 1, f"discarded={col.discarded}")
    feed(col, 0.400, 1.5, 90)
    check("taking something off drops the pending one", col.pending is None and col.discarded == 2)

    print("\n[5] upload: done only when the server says so")
    sent = []
    up = C.Uploader(os.path.join(TMP, "s1"), "till", lambda path, body: sent.append((path, body)) or {"ok": True})
    check("one sample is queued", len(C.pending_uploads(os.path.join(TMP, "s1"))) == 1)
    check("it goes up", up.run_once() == 1 and sent[0][0] == "/samples")
    body = sent[0][1]
    check("with its images and meta", len(body["files"]) == 2 * C.FRAMES_PER_SIDE and body["meta"]["product_code"] == "1003")
    check("and is not sent again", up.run_once() == 0 and len(C.pending_uploads(os.path.join(TMP, "s1"))) == 0)
    feed(col, 0.480, 1.5, 150); col.label(P)
    def broken(path, body):
        raise OSError("no network in the shop")
    up2 = C.Uploader(os.path.join(TMP, "s1"), "till", broken)
    check("a failing server sends nothing", up2.run_once() == 0)
    check("it knows how many wait, without the window counting them", up2.queued == 1 and up.queued == 0)
    check("and leaves it queued", len(C.pending_uploads(os.path.join(TMP, "s1"))) == 1)

    print("\n[6] the product list")
    good = C.load_products(os.path.join(ROOT, "data", "products_pastry.csv"))
    check("the shipped list loads", len(good) >= 20 and good[0].code == "1001", str(len(good)))
    dup = os.path.join(TMP, "dup.csv")
    open(dup, "w", encoding="utf-8").write("product_code,name_fa\n1,a\n1,b\n")
    try:
        C.load_products(dup)
        check("duplicate codes are refused", False, "accepted")
    except ValueError:
        check("duplicate codes are refused", True)

    print("\n[7] editing the product list")
    src, dst = os.path.join(TMP, "bundled.csv"), os.path.join(TMP, "shop", "data", "list.csv")
    open(src, "w", encoding="utf-8").write("product_code,name_fa,shelf\n72,بامیه,A3\n3,دانمارکی,B1\n")
    was = open(src, "rb").read()
    plist = C.load_products(src)
    code = C.new_product_code(plist)
    check("a new code can never be one of Adad's ids", code == "N1" and not code.isdigit(), code)
    C.save_product(src, dst, C.Product(code, "ناپلئونی", price_per_kg=3200000))
    got = {p.code: p for p in C.load_products(dst)}
    check("the new pastry is in the shop's list with its price", got["N1"].name_fa == "ناپلئونی"
          and got["N1"].price_per_kg == 3200000 and len(got) == 3)
    check("the list that came with the program is untouched", open(src, "rb").read() == was)
    check("the next code is another one", C.new_product_code(list(got.values())) == "N2")
    C.save_product(dst, dst, C.Product("72", "بامیه ویژه", price_per_kg=1500000.5))
    got = {p.code: p for p in C.load_products(dst)}
    check("an edit changes that pastry only", got["72"].name_fa == "بامیه ویژه" and got["72"].price_per_kg == 1500000.5
          and got["3"].name_fa == "دانمارکی" and len(got) == 3)
    check("columns it does not know are kept", "A3" in open(dst, encoding="utf-8-sig").read())
    check("Excel can read it", open(dst, "rb").read(3) == b"\xef\xbb\xbf")

    print("\n[8] throwing a sample out")
    root = os.path.join(TMP, "s1")
    refs = C.list_samples(root)
    check("samples are listed", len(refs) == 2 and all(os.path.isfile(r.picture) for r in refs), str(len(refs)))
    up.run_once()
    pictures = sorted(os.listdir(refs[0].folder))
    C.reject(refs[0].folder)
    check("a rejected one is listed no more", [r.sample_id for r in C.list_samples(root)] == [refs[1].sample_id])
    check("its pictures stay on disk", all(f in os.listdir(refs[0].folder) for f in pictures if f.endswith(".jpg")))
    check("and the server is told", C.pending_uploads(root) == [refs[0].folder])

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
