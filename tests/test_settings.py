"""
test_settings.py
----------------
A config.json written by an older build must not hold the simple sale back.

Older builds wrote every default into config.json, so the file on a till pins
whatever those defaults were. The tray outline, the empty-tray picture and the
trained-item recogniser are gone, and "sure enough to bill unasked" is now a
measured threshold - an old file must end up with the new values while the
shop's own choices (scale port, printer, sample folder) are kept.

Run:  python tests/test_settings.py
"""
import os, sys, json, tempfile, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from settings_manager import SettingsManager, DEFAULTS

ok = {"all": True}
FAILED = []
def check(name, cond, detail=""):
    if not cond:
        ok["all"] = False
        FAILED.append((name, detail))
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail else ""))


TMP = tempfile.mkdtemp(prefix="aipos_settings_")
try:
    print("\n[1] a config.json from the build with the tray outline and trained items")
    path = os.path.join(TMP, "config.json")
    old = {
        "general": {"language": "fa", "store_name": "قنادی", "auto_add": True, "auto_add_min_confidence": 0.8},
        "camera": {"device_index": 1, "tray_points": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]], "tray_mask": True,
                   "roi_ratio": 0.6, "lock_exposure": True, "exposure": -8},
        "ai": {"confidence_threshold": 0.65, "db_file": "items_db.pkl", "num_threads": 2,
               "model_file": "models/mobilenet_v2-b0353104.pth"},
        "scale": {"port": "COM2", "baudrate": 9600},
        "pos": {"weighing_mode": "cumulative", "multi_item_mode": "interlock", "refuse_on_intrusion": True,
                "weight_tolerance_kg": 0.03},
        "collection": {"enabled": True, "sell": True, "backbone": "dinov2", "root": "D:\\samples_adad",
                       "products": "data/products_adad.csv", "auto_add": False, "auto_min_score": 0.85,
                       "auto_min_samples": 5, "frames": 1},
        "printer": {"printer_name": "POS-80"},
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(old, fh, ensure_ascii=False)
    s = SettingsManager(path)
    check("the shop's scale port is kept", s.get("scale.port") == "COM2")
    check("its printer too", s.get("printer.printer_name") == "POS-80")
    check("and where its samples are", s.get("collection.root") == "D:\\samples_adad")
    check("and the camera it chose, with its exposure", s.get("camera.device_index") == 1 and s.get("camera.exposure") == -8)
    check("its own tolerance is kept", s.get("pos.weight_tolerance_kg") == 0.03)
    check("the measured 'sure' threshold replaces the old default",
          s.get("collection.auto_min_score") == DEFAULTS["collection"]["auto_min_score"]
          and s.get("collection.auto_min_samples") == DEFAULTS["collection"]["auto_min_samples"],
          f"{s.get('collection.auto_min_score')} / {s.get('collection.auto_min_samples')}")
    check("billing a sure answer is on", s.get("collection.auto_add") is True)
    gone = ["camera.tray_points", "camera.tray_mask", "camera.roi_ratio", "ai.db_file", "ai.model_file",
            "ai.confidence_threshold", "pos.multi_item_mode", "pos.refuse_on_intrusion", "pos.weighing_mode",
            "collection.enabled", "collection.sell", "collection.backbone", "general.auto_add"]
    left = [k for k in gone if s.get(k, "<gone>") != "<gone>"]
    check("the settings of the removed parts are gone", not left, str(left))
    check("the thread count survives", s.get("ai.num_threads") == 2)
    on_disk = json.load(open(path, encoding="utf-8"))
    check("the file itself was cleaned, once", on_disk["general"].get("config_version") == 2
          and "tray_points" not in on_disk["camera"] and "db_file" not in on_disk["ai"])

    check("the product list the shop chose is kept", s.get("collection.products") == "data/products_adad.csv")
    older = os.path.join(TMP, "older.json")
    json.dump({"collection": {"products": "data/products_pastry.csv", "root": "samples"}}, open(older, "w"))
    check("the old placeholder list gives way to the real one",
          SettingsManager(older).get("collection.products") == "data/products_adad.csv")
    mine = os.path.join(TMP, "mine.json")
    json.dump({"collection": {"products": "D:\\lists\\mine.csv"}}, open(mine, "w"))
    check("a list of the shop's own does not", SettingsManager(mine).get("collection.products") == "D:\\lists\\mine.csv")

    print("\n[2] after that, what the shop sets is left alone")
    s.set("collection.auto_add", False)
    s.set("collection.auto_min_score", 0.97)
    s.save()
    s2 = SettingsManager(path)
    check("switching auto-add off sticks", s2.get("collection.auto_add") is False)
    check("and so does its own threshold", s2.get("collection.auto_min_score") == 0.97)

    print("\n[3] a new till needs no setup at all")
    fresh = SettingsManager(os.path.join(TMP, "new", "config.json"))
    check("the real product list is the default", fresh.get("collection.products") == "data/products_adad.csv")
    check("and it exists in the repository", os.path.isfile(os.path.join(ROOT, "data", "products_adad.csv")))
    check("nothing about a tray or trained items is in it",
          not any(k in fresh.section("camera") for k in ("tray_points", "tray_mask"))
          and list(fresh.section("ai")) == ["num_threads"], str(list(fresh.section("ai"))))
finally:
    shutil.rmtree(TMP, ignore_errors=True)

print("\n" + ("ALL CHECKS PASSED" if ok["all"] else f"{len(FAILED)} CHECK(S) FAILED"))
for name, detail in FAILED:
    print(f"  - {name} {detail}")
sys.exit(0 if ok["all"] else 1)
