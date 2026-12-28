"""
test_benchmark.py
-----------------
The recognition benchmark: what is written per item, and how it adds up.

Run:  python tests/test_benchmark.py
"""
import os, sys, tempfile, shutil, traceback, datetime as dt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import benchmark as B

ok = {"all": True}
FAILED = []
def check(name, cond, detail=""):
    if not cond:
        ok["all"] = False
        FAILED.append((name, detail))
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))


TMP = tempfile.mkdtemp(prefix="aipos_bench_")
G = [("72", "بامیه", 0.8), ("3", "دانمارکی", 0.15), ("9", "زبان", 0.05)]
try:
    print("\n[1] one row")
    r = B.row(B.SALE, "s1", "3", "دانمارکی", 120.04, G, auto=0, model_ms=500, settled_to_buttons_ms=900, confirm_s=2.0,
              samples_of_product=7)
    check("the right one was second", r["rank"] == 2 and r["guess1"] == "بامیه" and r["guess1_pct"] == 80.0)
    check("not among the guesses is 0", B.row(B.SALE, "x", "55", "?", 1, G)["rank"] == 0)
    check("no guess at all is empty, not wrong", B.row(B.SALE, "x", "55", "?", 1, [])["rank"] == "")

    print("\n[2] on disk")
    path = os.path.join(TMP, "benchmark.csv")
    b = B.Benchmark(path)
    b.add(r)
    b.add(B.row(B.SALE, "s2", "72", "بامیه", 80, G, auto=1, model_ms=700, settled_to_buttons_ms=1100, samples_of_product=30))
    b.add(B.row(B.SALE, "s3", "3", "دانمارکی", 80, G, auto=1, model_ms=600, corrected_from="بامیه", samples_of_product=8))
    b.add(B.row(B.SALE, "s4", "55", "کشمشی", 80, G, auto=0, model_ms=600, samples_of_product=0))
    b.add(B.row(B.SALE, "s5", "55", "کشمشی", 80, [], auto=0, samples_of_product=1))
    b.add(B.row(B.TEACH, "t1", "55", "کشمشی", 80, G, model_ms=600))
    raw = open(path, "rb").read()
    check("Excel can read it: one mark, at the start", raw.startswith(b"\xef\xbb\xbf") and raw.count(b"\xef\xbb\xbf") == 1)
    again = B.Benchmark(path)
    check("it is read back the same after a restart", again.rows == b.rows and len(again.rows) == 6)

    print("\n[3] added up")
    f = B.figures(again.since(0))
    check("teaching is not a sale", f["n"] == 5 and len(again.since(None, B.TEACH)) == 1)
    check("accuracy over the items it guessed at", f["judged"] == 4 and f["top1"] == 0.25 and f["top3"] == 0.75, str(f))
    check("half the automatic ones were corrected", f["auto"] == 0.4 and f["auto_right"] == 0.5)
    check("median times", f["model_ms"] == 600 and f["wait_ms"] == 1000 and f["confirm_s"] == 2.0)
    check("by how much it knew of the product", [(k, v["n"]) for k, v in B.by_experience(again.since(0))]
          == [("0-4", 2), ("5-19", 2), ("20+", 1)])
    again.rows[0]["time"] = (dt.datetime.now() - dt.timedelta(days=8)).isoformat(sep=" ", timespec="seconds")
    check("today, the week and everything differ", (len(again.since(0)), len(again.since(6)), len(again.since(None))) == (4, 4, 5))
    check("nothing measured is a dash, not a crash", B.describe(B.figures([])).startswith("0 items"), B.describe(B.figures([])))

    print("\n[4] the file is open in Excel")
    real, path2 = open, os.path.join(TMP, "locked.csv")
    b = B.Benchmark(path2)
    def locked(p, mode="r", *a, **k):
        if str(p) == path2 and "a" in mode:
            raise PermissionError("in use")
        return real(p, mode, *a, **k)
    B.open = locked
    b.add(r)
    check("the row waits", not os.path.isfile(path2) and len(b.rows) == 1)
    del B.open
    b.add(dict(r, sample_id="s9"))
    check("and is written with the next one", [x["sample_id"] for x in B.Benchmark(path2).rows] == ["s1", "s9"])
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
