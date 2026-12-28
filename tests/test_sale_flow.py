"""
test_sale_flow.py
-----------------
The sale, end to end in the real window with the real model. Nothing is set
up first: no tray outline, no empty-tray picture, no training dialog.

A box fills up one item at a time. For each settled weight increase the
window must:
  * suggest the product, best first, from the labelled samples on disk, and
    name it on the camera picture
  * offer one button when it is sure and two or three when it is not
  * on a tap, put exactly that weight on the invoice and save the sample
    with what was suggested
  * on a tap of another candidate (before the next item goes in), change the
    invoice line and the saved label, not add a second line
  * bill a confident suggestion by itself only when auto-add is switched on
  * bill the next item by its own weight, not the box's total

Run:  python tests/test_sale_flow.py
"""
import os, sys, json, time, tempfile, shutil, traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import cv2

ok = {"all": True}
FAILED = []
def check(name, cond, detail=""):
    if not cond:
        ok["all"] = False
        FAILED.append((name, detail))
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))


TMP = tempfile.mkdtemp(prefix="aipos_sale_")
import app as A
import collection as C
from PyQt6.QtWidgets import QApplication
from settings_manager import SettingsManager
from translations import set_language
from scale_driver import WeightReading

A.msg_error = lambda p, t: print("   (error box)", t)
A.msg_info = lambda p, t: None
A.ask = lambda p, t: True

# three products that look different: a red disc, a blue square, a green bar
SHAPES = {
    "7001": lambda img, x, y: cv2.circle(img, (x, y), 34, (30, 30, 210), -1),
    "7002": lambda img, x, y: cv2.rectangle(img, (x - 32, y - 32), (x + 32, y + 32), (200, 70, 20), -1),
    "7003": lambda img, x, y: cv2.rectangle(img, (x - 50, y - 14), (x + 50, y + 14), (40, 190, 40), -1),
}
rng = np.random.default_rng(11)
box_items = []                     # what is in the box: (code, x, y)


def frame():
    img = np.full((480, 640, 3), 185, np.uint8)
    cv2.rectangle(img, (120, 80), (520, 400), (150, 150, 150), 3)          # the box
    for code, x, y in box_items:
        SHAPES[code](img, x, y)
    noise = rng.integers(-3, 4, img.shape)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def place(code):
    box_items.append((code, int(rng.integers(170, 470)), int(rng.integers(130, 350))))


products = os.path.join(TMP, "products.csv")
with open(products, "w", encoding="utf-8") as fh:
    fh.write("product_code,name_fa,name_en,unit,group,price_per_kg\n"
             "7001,دایره قرمز,Red disc,kg,test,1000000\n"
             "7002,مربع آبی,Blue square,kg,test,2000000\n"
             "7003,نوار سبز,Green bar,kg,test,500000\n")
samples = os.path.join(TMP, "samples")

# labelled samples from an earlier day: three of each
col = C.Collector(samples, "till")
plist = {p.code: p for p in C.load_products(products)}
for code in SHAPES:
    for _ in range(3):
        box_items.clear()
        before = [frame() for _ in range(3)]
        place(code)
        after = [frame() for _ in range(3)]
        col.pending = C.Addition(C.new_sample_id(), C.Settled(0.2, 1.0, before), C.Settled(0.3, 2.0, after))
        col.label(plist[code])
box_items.clear()

settings = SettingsManager(os.path.join(TMP, "config.json"))
settings.set("general.invoice_dir", os.path.join(TMP, "invoices"))
settings.set("printer.interface", "file"); settings.set("printer.file_path", os.path.join(TMP, "receipt.bin"))
settings.set("support.enabled", False)
settings.set("collection.auto_add", False)
settings.set("collection.upload", False)
settings.set("collection.products", products)
settings.set("collection.root", samples)
settings.save()
set_language("fa")

qapp = QApplication([]); qapp.setStyleSheet(A.STYLE)
win = A.MainWindow(settings)
win.show()
weight = {"kg": 0.0}


def _feed():
    """The scale and camera threads: a reading and a frame every 0.1 s, whatever the UI is doing."""
    import threading
    def run():
        while not stop_feed.is_set():
            if win.collector is not None:
                win.collector.add_frame(frame())
            win.bus.weight.emit(WeightReading(weight["kg"], True))
            time.sleep(0.1)
    threading.Thread(target=run, daemon=True).start()


import threading
stop_feed = threading.Event()


def pump(sec):
    end = time.time() + sec
    while time.time() < end:
        qapp.processEvents()
        time.sleep(0.02)


def wait(cond, timeout, what):
    end = time.time() + timeout
    while time.time() < end:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.05)
    check(what, False, "timeout")
    return False


def add_item(code, grams):
    """Put an item in and wait (up to 20 s, for a loaded machine) until it settles as a new addition."""
    before = win.collector.pending.sample_id if win.collector.pending else None
    place(code)
    weight["kg"] = round(weight["kg"] + grams / 1000.0, 4)
    end = time.time() + 20
    while time.time() < end:
        pump(0.1)
        p = win.collector.pending
        if p is not None and p.sample_id != before:
            return


def latest_meta():
    metas = []
    for day in os.listdir(samples):
        for sid in os.listdir(os.path.join(samples, day)):
            p = os.path.join(samples, day, sid, "meta.json")
            if os.path.isfile(p):
                metas.append((os.path.getmtime(p), json.load(open(p, encoding="utf-8"))))
    return max(metas, key=lambda t: t[0])[1]


try:
    print("\n[1] setup")
    wait(lambda: win.gallery is not None, 300, "model and samples load")
    check("the sale is on with no setup", win.collector is not None)
    check("the old tray and training controls are gone",
          not any(hasattr(win, n) for n in ("train_btn", "tray_btn", "empty_btn", "engine", "db", "tray")))
    check("all 9 samples are in the gallery", win.gallery is not None and len(win.gallery.ids) == 9,
          str(win.gallery and len(win.gallery.ids)))
    win.collect_timer.stop()          # this test feeds its own frames...
    win.stop_scale()                  # ...and its own weights
    win.start_scale = lambda: None    # a scale search finishing late must not bring one back
    _feed()
    weight["kg"] = 0.150              # an empty box
    pump(1.5)
    check("the empty box is only a baseline", win.collector.pending is None and not win.lines)

    print("\n[2] an item goes in: suggested, then billed by a tap")
    add_item("7002", 120)
    check("it is pending", win.collector.pending is not None)
    wait(lambda: bool(win._cands), 30, "suggestions arrive")
    codes = [c.product_code for c in win._cands]
    check("the blue square comes first", codes[:1] == ["7002"], str([(c.product_code, c.score) for c in win._cands]))
    shown = sum(b.isVisible() for b in win.cand_btns)
    check("as many buttons as it takes to cover what is likely", shown == win._shown and 1 <= shown <= 3,
          f"{shown} shown, shortlist {win._shown}")
    check("the picture names it, as a question", "مربع آبی" in win.video.label and win.video.label.endswith("?"),
          win.video.label)
    win.cand_btns[0].click()
    check("once billed the picture says so", win.video.label.startswith("\u2713") and "مربع آبی" in win.video.label,
          win.video.label)
    check("and every suggestion stays on show, to correct it with one tap",
          sum(b.isVisible() for b in win.cand_btns) == len(win._cands))
    check("one invoice line", len(win.lines) == 1)
    ln = win.lines[0]
    check("for the added weight, not the box", abs(ln.weight_kg - 0.120) < 0.002, f"{ln.weight_kg}")
    check("at its price", ln.item_id == "7002" and ln.price_per_kg == 2000000)
    m = latest_meta()
    check("the sample is saved as a sale with its suggestions", m["product_code"] == "7002" and m["mode"] == "sale"
          and m["suggested"][0]["product_code"] == "7002" and m["auto"] is False)
    check("and joins the gallery", len(win.gallery.ids) == 10)

    print("\n[3] the cashier changes their mind before the next item")
    other = next(i for i, c in enumerate(win._cands) if c.product_code != "7002")
    new_code = win._cands[other].product_code
    win.cand_btns[other].click()
    check("still one line", len(win.lines) == 1)
    check("now the other product", win.lines[0].item_id == new_code and win.lines[0].price_per_kg == plist[new_code].price_per_kg)
    m = latest_meta()
    check("and the saved sample says so", m["product_code"] == new_code and m["relabelled_from"] == "7002")
    win.cand_btns[next(i for i, c in enumerate(win._cands) if c.product_code == "7002")].click()
    check("changed back", win.lines[0].item_id == "7002" and latest_meta()["product_code"] == "7002")

    print("\n[4] the next item is billed by its own weight")
    add_item("7001", 85)
    wait(lambda: bool(win._cands) and win._cands_for == win.collector.pending.sample_id
         if win.collector.pending else False, 30, "suggestions for the second item")
    check("the red disc comes first, with the square still in the box",
          win._cands and win._cands[0].product_code == "7001", str([(c.product_code, c.score) for c in win._cands]))
    win.cand_btns[0].click()
    check("two lines", len(win.lines) == 2)
    check("85 g, not the box's 355 g", abs(win.lines[1].weight_kg - 0.085) < 0.002, f"{win.lines[1].weight_kg}")
    check("the earlier line can no longer be changed", win._last_pick["sample_id"] == latest_meta()["sample_id"])

    print("\n[4b] a sure answer is one button, and Enter takes it")
    settings.set("collection.auto_min_score", 0.0)
    settings.set("collection.auto_min_margin", 0.0)
    settings.set("collection.auto_min_samples", 3)
    add_item("7002", 70)
    wait(lambda: bool(win._cands) and win.collector.pending is not None
         and win._cands_for == win.collector.pending.sample_id, 30, "suggestions for the third item")
    check("one button", sum(b.isVisible() for b in win.cand_btns) == 1, str(sum(b.isVisible() for b in win.cand_btns)))
    check("no question mark on the picture", win.video.label and not win.video.label.endswith("?"), win.video.label)
    check("not billed yet: auto-add is off", len(win.lines) == 2)
    win._collect_confirm()
    check("Enter bills the first suggestion", len(win.lines) == 3 and win.lines[2].item_id == win._cands[0].product_code)

    print("\n[5] auto-add")
    settings.set("collection.auto_add", True)
    settings.set("collection.auto_min_score", 0.0)
    settings.set("collection.auto_min_margin", 0.0)
    settings.set("collection.auto_min_samples", 3)
    add_item("7003", 60)
    wait(lambda: len(win.lines) == 4, 30, "a confident suggestion is billed by itself")
    if len(win.lines) == 4:
        check("as the right product", win.lines[3].item_id == "7003", win.lines[3].item_id)
        check("and the sample says it was automatic", latest_meta()["auto"] is True)
    settings.set("collection.auto_min_samples", 99)
    add_item("7003", 40)
    wait(lambda: bool(win._cands) and win.collector.pending is not None
         and win._cands_for == win.collector.pending.sample_id, 30, "suggestions for the fourth item")
    check("too few samples: it asks instead", len(win.lines) == 4 and win.collector.pending is not None)

    print("\n[6] something taken out")
    box_items.pop()
    weight["kg"] = round(weight["kg"] - 0.040, 4)
    wait(lambda: win.collector.pending is None, 20, "the removal settles")
    check("the unlabelled item is dropped, nothing billed", win.collector.pending is None and len(win.lines) == 4)

    print("\n[7] picked by hand from the list, then checkout")
    add_item("7001", 50)
    check("it is pending", win.collector.pending is not None)
    win.collect_search.setText("نوار")
    check("the search narrows the list", win.collect_list.count() == 1, str(win.collect_list.count()))
    win.collect_list.setCurrentRow(0)
    win.collect_save_btn.click()
    check("the product chosen in the list is billed", len(win.lines) == 5 and win.lines[4].item_id == "7003")
    win.checkout()
    check("checkout empties the invoice", not win.lines)
    check("and clears the picture and the buttons", win.video.label == "" and not any(b.isVisible() for b in win.cand_btns))
    inv = [f for _d, _s, fs in os.walk(os.path.join(TMP, "invoices")) for f in fs if f.startswith("invoice_")]
    check("the invoice is on disk", len(inv) == 1, str(inv))

    print("\n[8] the benchmark")
    import csv
    rows = list(csv.DictReader(open(os.path.join(TMP, "benchmark.csv"), encoding="utf-8-sig", newline="")))
    check("one row per billed item", len(rows) == 5, str(len(rows)))
    check("a changed mind that was changed back is right, not corrected", rows[0]["product_code"] == "7002"
          and rows[0]["rank"] == "1" and rows[0]["corrected_from"] == "", str(rows[0]))
    check("with the guesses and their percentages", rows[0]["guess1"] == "مربع آبی" and float(rows[0]["guess1_pct"]) > 0)
    check("and the times", all(float(rows[0][k]) > 0 for k in ("model_ms", "settled_to_buttons_ms"))
          and float(rows[0]["settled_to_buttons_ms"]) >= float(rows[0]["model_ms"]) and rows[0]["confirm_s"] != "",
          str({k: rows[0][k] for k in ("model_ms", "settled_to_buttons_ms", "confirm_s")}))
    check("it knew 3 samples of it then", rows[0]["samples_of_product"] == "3" and rows[0]["samples_total"] == "9")
    check("only the automatic one is marked so", [r["auto"] for r in rows] == ["0", "0", "0", "1", "0"])
    dlg = A.SettingsDialog(win, settings, win._make_printer, win.bus)
    check("the settings show it added up", dlg.bench_total.item(0, 1).text() == "5" and dlg.bench_products.rowCount() == 3,
          dlg.bench_total.item(0, 1).text())
    dlg.reject()

except Exception:
    ok["all"] = False
    traceback.print_exc()
finally:
    stop_feed.set()
    try:
        win.close()
    except Exception:
        pass
    shutil.rmtree(TMP, ignore_errors=True)

print("\n" + ("ALL CHECKS PASSED" if ok["all"] else
              (f"{len(FAILED)} CHECK(S) FAILED" if FAILED else
               "CRASHED - the run stopped part way; see the traceback above")))
for name, detail in FAILED:
    print(f"  - {name} {detail}")
sys.stdout.flush(); sys.stderr.flush()
os._exit(0 if ok["all"] else 1)
