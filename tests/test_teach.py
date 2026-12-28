"""
test_teach.py
-------------
Introducing a pastry and teaching it, in the real window with the real model.

The shop starts with NO samples at all. Three products are shown to the camera
in the teaching screen, one of them added there first, and then sold: the model
must name them. While the screen is open nothing may reach the invoice, and
closing it with a pastry still on the scale must not bill that pastry.

Run:  python tests/test_teach.py
"""
import os, sys, time, tempfile, shutil, traceback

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
             "7002,مربع آبی,Blue square,kg,test,2000000\n")
samples = os.path.join(TMP, "samples")

settings = SettingsManager(os.path.join(TMP, "config.json"))
settings.set("general.invoice_dir", os.path.join(TMP, "invoices"))
settings.set("printer.interface", "file"); settings.set("printer.file_path", os.path.join(TMP, "receipt.bin"))
settings.set("support.enabled", False)
settings.set("collection.auto_add", True)          # to see that taught pictures alone never bill
settings.set("collection.auto_min_score", 0.0)
settings.set("collection.auto_min_margin", 0.0)
settings.set("collection.auto_min_samples", 5)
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
            c = (win.teaching or win).collector
            if c is not None:
                c.add_frame(frame())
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



def on_scale(code, grams=100):
    box_items.clear(); place(code); weight["kg"] = grams / 1000.0


def off_scale():
    box_items.clear(); weight["kg"] = 0.0


def choose(dlg, code):
    for i in range(dlg.list.count()):
        if dlg.list.item(i).data(A.Qt.ItemDataRole.UserRole) == code:
            dlg.list.setCurrentRow(i)
            return True
    return False


def emptied(c):
    return lambda: c.baseline is not None and c.baseline.weight_kg < 0.005


def teach(dlg, code, times):
    """Put it on and take it off, ``times`` times; returns how many pictures came of it."""
    had = len(dlg.pictures(code))
    for k in range(times):
        n = len(dlg.samples)
        on_scale(code)
        wait(lambda: len(dlg.samples) == n + 1, 20, f"picture {k + 1} of {code}")
        off_scale()
        wait(emptied(dlg.collector), 20, "the scale empties")
    return len(dlg.pictures(code)) - had


try:
    print("\n[1] a shop with no samples")
    wait(lambda: win.gallery is not None, 300, "model loads")
    win.collect_timer.stop(); win.stop_scale(); win.start_scale = lambda: None
    _feed()
    pump(1.5)
    check("nothing is known", win.gallery is not None and not win.gallery.ids)

    print("\n[2] the screen")
    win.lines.append(A.InvoiceLine("x", 0.1, 0, "7001", 0.0))
    win.open_teaching()
    check("not in the middle of an order", win.teaching is None)
    win.lines.clear()
    win.open_teaching()
    dlg = win.teaching
    check("it opens", dlg is not None and dlg.isVisible())
    wait(lambda: dlg._loaded, 20, "samples counted")
    check("the products are listed", dlg.list.count() == 2)
    check("nothing is chosen, so nothing can be taken", dlg.product() is None and not dlg.shot_btn.isEnabled())
    pump(1.5)
    on_scale("7001"); pump(2.5)
    check("and a pastry on the scale teaches nothing", not dlg.samples and not C.list_samples(samples))
    off_scale(); pump(1.5)

    print("\n[3] a new pastry")
    form = A.ProductDialog(dlg, win.collect_products)
    form.name.setText("دایره قرمز"); form.accept()
    check("a name that is taken is refused", form.product is None and "7001" in form.problem.text(), form.problem.text())
    form.name.setText("  نوار   سبز "); form.price.setValue(500000); form.accept()
    check("it gets a code of its own", form.product is not None and form.product.code == "N1" and form.product.name_fa == "نوار سبز")
    dlg.save_product(form.product)
    SHAPES["N1"] = SHAPES["7003"]
    check("it is in the list, chosen", dlg.list.count() == 3 and dlg.product() is not None and dlg.product().code == "N1")
    check("on disk", [p.code for p in C.load_products(products)] == ["7001", "7002", "N1"])
    check("and can be sold", any(p.code == "N1" for p in win.collect_products) and win.collect_list.count() == 3)

    print("\n[4] teaching by putting it on the scale")
    check("five pictures", teach(dlg, "N1", 5) == 5)
    refs = C.list_samples(samples)
    check("saved as taught samples of it", len(refs) == 5 and all(r.taught and r.code == "N1" for r in refs))
    check("shown under the picture", dlg.strip.count() == 5, str(dlg.strip.count()))
    check("the bar is full", dlg.progress.value() == dlg.GOAL)
    for code in ("7001", "7002"):
        check(f"{code} chosen", choose(dlg, code))
        check(f"five of {code}", teach(dlg, code, 5) == 5)
    wait(lambda: len(win.gallery.ids) == 15, 60, "all are learnt")
    check("it says what it had made of the last one", "%" in dlg.guess.text() or "٪" in dlg.guess.text(), dlg.guess.text())
    check("nothing reached the invoice", not win.lines and win.collector.pending is None)

    print("\n[5] the button")
    on_scale("7002")
    wait(lambda: len(dlg.samples) == 16, 20, "the picture on settling")
    pump(1.0)
    dlg.shot_btn.click()
    check("the same picture again is refused", len(dlg.samples) == 16, dlg.prompt.text())
    box_items.clear(); place("7002"); pump(1.5)
    dlg.shot_btn.click()
    check("after moving it, one more", len(dlg.samples) == 17)
    wait(lambda: len(win.gallery.ids) == 17, 60, "it is learnt")

    print("\n[6] a wrong picture")
    bad = dlg.strip.item(0).data(A.Qt.ItemDataRole.UserRole)
    check("the newest is in front", bad == dlg.samples[-1].sample_id)
    dlg.strip.item(0).setSelected(True)
    dlg.reject_btn.click()
    check("is thrown out everywhere", len(dlg.samples) == 16 and bad not in win.gallery.ids
          and len(C.list_samples(samples)) == 16 and dlg.strip.count() == 6, str(dlg.strip.count()))

    print("\n[7] closed with the pastry still on the scale")
    dlg.close_btn.click()
    pump(2.5)
    check("back to selling", win.teaching is None)
    check("what is on the scale is not billed", not win.lines and win.collector.pending is None)
    off_scale(); pump(2.0)
    win.gallery.wait_trained(120)

    print("\n[8] what was taught is recognised in a sale")
    for code in ("N1", "7001", "7002"):
        on_scale(code, 150)
        wait(lambda: win.collector.pending is not None and win._cands_for == win.collector.pending.sample_id, 30, "suggestions")
        check(f"{code} comes first", bool(win._cands) and win._cands[0].product_code == code,
              str([(c.product_code, c.score) for c in win._cands]))
        check("asked, not billed by itself: taught pictures are not sales", win.collector.pending is not None and not win.lines)
        win._collect_skip()
        off_scale()
        wait(emptied(win.collector), 20, "the scale empties")

    print("\n[9] the benchmark has the teaching too, apart from the sales")
    check("a row per picture", len(win.bench.since(None, "teach")) == 17 and not win.bench.since(None), str(len(win.bench.rows)))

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
