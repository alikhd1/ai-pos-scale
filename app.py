"""
app.py
------
AI POS Scale - main application (PyQt6).

Left  : live camera, with a box and a name on the pastry that was just put on
        the scale, and one to three buttons to confirm which pastry it is.
Right : live weight, the product list for picking by hand, the sales invoice,
        grand total, Clear, Checkout & Print, Settings.

Every confirmed sale is kept as a labelled picture the model learns from. A new
pastry can also be introduced and shown to the camera on purpose (F7).

Run from source :  python app.py            (add --lang en for English UI)
Head-less check :  python app.py --selftest (writes selftest_report.txt)
Virtual camera  :  python app.py --video some_clip.avi
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from typing import Dict, List, Optional, Tuple

import numpy as np

from settings_manager import SettingsManager, app_dir, data_path, resource_path, is_frozen
from translations import tr, set_language, is_rtl
from scale_driver import (ScaleReader, list_serial_ports, diagnose_scale, find_scale, make_scale,
                          resolve_source, BAUDRATES, WeightReading, printable, hexdump,
                          SOURCE_AUTO, SOURCE_HID, SOURCE_SERIAL, SOURCE_SIMULATE)
from hid_scale import list_hid_scales
from remote_support import RemoteSupport, encode_frame, log_tail, ACTIONS as SUPPORT_ACTIONS
import support_config
import collection
import suggest
import benchmark
import diagnostics

log = logging.getLogger("app")

APP_VERSION = "1.4"

#: distinguishes "the setting is None" from "there is no such setting"
_MISSING = object()


def _head_on_disk() -> Dict[str, str]:
    """Branch and commit the checkout is at right now, read from .git."""
    info: Dict[str, str] = {}
    head = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".git", "HEAD")
    try:
        with open(head, "r", encoding="utf-8") as fh:
            ref = fh.read().strip()
        if ref.startswith("ref:"):
            info["branch"] = ref.split("/")[-1]
            with open(os.path.join(os.path.dirname(head), ref[5:].strip()), "r", encoding="utf-8") as fh:
                info["commit"] = fh.read().strip()[:10]
        else:
            info["commit"] = ref[:10]            # detached head
    except OSError:
        info["commit"] = "unknown (not a git checkout)"
    return info


#: the code this process actually loaded, fixed at import. Reading .git on
#: every call reported the commit on disk instead, which after a pull and
#: before the restart is the NEW commit while the OLD code is still running.
_RUNNING_BUILD = _head_on_disk()


def build_id() -> Dict[str, str]:
    """Which code is actually running, and whether newer code is waiting.

    Read out of .git rather than by running git: this is called from a
    background thread on a till, and spawning a process there to ask about
    ourselves is not worth the risk or the wait.
    """
    info = {"version": APP_VERSION, "frozen": str(is_frozen())}
    info.update(_RUNNING_BUILD)
    disk = _head_on_disk().get("commit")
    if disk and disk != info.get("commit"):
        info["on_disk"] = disk
        info["restart_pending"] = "yes"
    return info


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def setup_logging(verbose: bool = False) -> str:
    log_path = data_path("aipos.log")
    handlers: List[logging.Handler] = [logging.FileHandler(log_path, encoding="utf-8")]
    if not is_frozen():
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass
        handlers.append(logging.StreamHandler(sys.stdout))
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", handlers=handlers)
    return log_path


# --------------------------------------------------------------------------- #
# Session heartbeat (detects Windows restarts / crashes between runs)
# --------------------------------------------------------------------------- #
SESSION_LOCK = "session.lock"
CRASH_HISTORY = "crash_history.txt"


INSTANCE_LOCK = "instance.lock"
#: a remote update starts the replacement before the old copy has finished
#: closing, so a new instance waits rather than refusing and leaving the shop
#: with no till and no way in to fix it
INSTANCE_WAIT_S = 25.0


def acquire_single_instance(wait_s: float = INSTANCE_WAIT_S):
    """Take the one-instance lock, or return None if another copy holds it.

    A real lock, not a marker file: the operating system drops it when the
    process ends, including a crash or a kill, so there is nothing to clean up
    and nothing to go stale.
    """
    path = data_path(INSTANCE_LOCK)
    try:
        handle = open(path, "a+b")
    except OSError as exc:
        log.warning("cannot open %s (%s); continuing without the single-instance lock", path, exc)
        return True                               # never block the till over this

    def take() -> bool:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    deadline = time.time() + max(0.0, wait_s)
    while True:
        if take():
            handle.seek(0)
            handle.truncate()
            handle.write(f"{os.getpid()} {dt.datetime.now():%Y-%m-%d %H:%M:%S}".encode())
            handle.flush()
            return handle                         # keep it alive for the process's lifetime
        if time.time() >= deadline:
            handle.close()
            return None
        time.sleep(0.5)


def session_begin() -> Optional[str]:
    """Write the heartbeat file; return the previous heartbeat if the last session did not end cleanly."""
    lock = data_path(SESSION_LOCK)
    previous = None
    if os.path.isfile(lock):
        try:
            with open(lock, "r", encoding="utf-8") as fh:
                previous = fh.read().strip() or "?"
        except OSError:
            previous = "?"
        try:
            with open(data_path(CRASH_HISTORY), "a", encoding="utf-8") as fh:
                fh.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  previous session not closed cleanly; last heartbeat {previous}\n")
        except OSError:
            pass
    session_heartbeat()
    return previous


def session_heartbeat() -> None:
    try:
        with open(data_path(SESSION_LOCK), "w", encoding="utf-8") as fh:
            fh.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    except OSError:
        pass


def session_end() -> None:
    try:
        os.remove(data_path(SESSION_LOCK))
    except OSError:
        pass


def windows_shutdown_events(max_events: int = 8) -> List[str]:
    """Recent shutdown/restart related events from the Windows System log.

    41 = Kernel-Power (power loss / hard reset / thermal), 1001 = BugCheck (blue
    screen, usually a driver), 6008 = unexpected shutdown, 1074 = a program or
    user requested the restart (e.g. Windows Update).
    """
    if not sys.platform.startswith("win"):
        return []
    query = "*[System[(EventID=41 or EventID=1001 or EventID=6008 or EventID=1074)]]"
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.run(["wevtutil", "qe", "System", f"/q:{query}", f"/c:{max_events}", "/rd:true", "/f:text"],
                             capture_output=True, text=True, timeout=25, creationflags=flags, encoding="utf-8", errors="replace")
    except Exception as exc:
        return [f"(event log query failed: {exc})"]
    events, cur = [], {}
    for line in (out.stdout or "").splitlines():
        s = line.strip()
        if s.startswith("Event["):
            if cur:
                events.append(cur)
            cur = {}
        elif s.startswith("Date:"):
            cur["date"] = s[5:].strip()
        elif s.startswith("Event ID:"):
            cur["id"] = s[9:].strip()
        elif s.startswith("Description:"):
            cur["desc"] = ""
        elif "desc" in cur and s and len(cur["desc"]) < 300:
            cur["desc"] += (" " if cur["desc"] else "") + s
    if cur:
        events.append(cur)
    meaning = {"41": "Kernel-Power: power lost / hard reset / thermal", "1001": "BugCheck: blue screen (driver crash)",
               "6008": "unexpected shutdown", "1074": "restart requested by a program/user (e.g. Windows Update)"}
    return [f"{e.get('date', '?')[:19]}  ID {e.get('id', '?')} ({meaning.get(e.get('id', ''), '')})  {e.get('desc', '')[:160]}" for e in events]


# --------------------------------------------------------------------------- #
# Helpers shared by GUI and self-test
# --------------------------------------------------------------------------- #
def dino_weights_path(settings: SettingsManager) -> str:
    """Configured DINOv2 checkpoint if present, else the copy bundled by build.bat ('' = hub cache / download)."""
    configured = settings.resolve("collection.dino_weights") if settings.get("collection.dino_weights") else ""
    if configured and os.path.isfile(configured):
        return configured
    bundled = resource_path("models/dinov2_vits14_pretrain.pth")
    return bundled if os.path.isfile(bundled) else configured


def products_path(settings: SettingsManager) -> str:
    """The product list: next to the exe first (a list the shop edited), else the bundled copy."""
    path = settings.get("collection.products") or "data/products_adad.csv"
    if os.path.isabs(path):
        return path
    beside = data_path(path)
    return beside if os.path.isfile(beside) else resource_path(path)


def products_write_path(settings: SettingsManager) -> str:
    """Where an edited product list goes: never into the bundle, which the next version replaces."""
    return data_path(settings.get("collection.products") or "data/products_adad.csv")


def samples_root(settings: SettingsManager) -> str:
    root = settings.get("collection.root") or "samples"
    return root if os.path.isabs(root) else data_path(root)


def receipt_labels() -> dict:
    return {"invoice": tr("invoice_no"), "date": tr("date"), "item": tr("col_item"), "weight": tr("receipt_kg"),
            "price": tr("col_price"), "total": tr("col_total"), "grand_total": tr("grand_total"), "items": tr("items")}


SOURCE_CLASS = {SOURCE_HID: "HidScaleReader", SOURCE_SERIAL: "ScaleReader", SOURCE_SIMULATE: "SimulatedScale"}


def scale_mode_reason(settings: SettingsManager) -> str:
    """Single source of truth for which scale object exists and why.

    Used by the status pill's tooltip, the self-test report and the head-less
    wiring test, so "what the settings dialog tested" and "what the main window
    actually built" can never drift apart again without a test failing.
    """
    source, reason = resolve_source(settings.section("scale"))
    return f"{SOURCE_CLASS.get(source, source)}: {reason}"


def scale_is_simulated(settings: SettingsManager) -> bool:
    return resolve_source(settings.section("scale"))[0] == SOURCE_SIMULATE


# --------------------------------------------------------------------------- #
# Head-less self-test (also used by build.bat and on the target machine)
# --------------------------------------------------------------------------- #
def run_selftest(settings: SettingsManager, video_file: str = "") -> int:
    import urllib.request
    import remote_support
    from rtk_camera import diagnose, open_camera, find_camera
    from scale_driver import parse_weight, list_serial_ports, diagnose_scale
    from printer_driver import ReceiptPrinter, Invoice, InvoiceLine, list_windows_printers

    lines: List[str] = [f"AI POS Scale self-test  {dt.datetime.now():%Y-%m-%d %H:%M:%S}",
                        f"build: {build_id()}",
                        f"frozen={is_frozen()}  app_dir={app_dir()}", f"config={settings.path}", ""]
    ok = True

    def section(title):
        lines.append(f"--- {title} ---")

    section("system")
    if sys.platform.startswith("win"):
        wv = sys.getwindowsversion()
        lines.append(f"Windows {wv.major}.{wv.minor} build {wv.build}, CPU cores: {os.cpu_count()}")
    hist = data_path(CRASH_HISTORY)
    if os.path.isfile(hist):
        with open(hist, "r", encoding="utf-8", errors="replace") as fh:
            tail = fh.read().splitlines()[-5:]
        lines.append("unclean shutdowns recorded by this app (last 5):")
        lines += [f"  {t}" for t in tail]
    else:
        lines.append("unclean shutdowns recorded by this app: none")
    events = windows_shutdown_events()
    lines.append("Windows System log, recent shutdown/restart events (newest first):")
    lines += [f"  {e}" for e in events] if events else ["  none found"]

    section("camera")
    lines.append(diagnose(settings.get("camera.sdk_dll", "RTKCamSDK.dll")))
    cam = settings.section("camera")
    res = open_camera(cam["backend"], int(cam["device_index"]), int(cam["width"]), int(cam["height"]), cam["sdk_dll"],
                      video_file or cam.get("video_file", ""))
    lines.append(f"backend={res.backend}  {res.description}")
    lines += [f"  note: {n}" for n in res.notes]
    frame = None
    deadline = time.time() + 3
    while frame is None and time.time() < deadline:
        frame = res.source.read()
    res.source.close()
    # the placeholder picture the app shows when there is no camera is still a
    # frame, so reporting "frame: OK" for it would hide exactly the fault we
    # are looking for
    live = frame is not None and res.backend != "none"
    lines.append(f"frame: {'OK ' + str(frame.shape) if live else 'NONE (no camera)'}")
    if not live:
        # the useful question on a dead camera is not "did it fail" but "what
        # was tried and is the camera on a different index"
        lines.append("no picture on the configured camera, searching every device index:")
        found = find_camera()
        lines += [f"  {line}" for line in found["report"].splitlines()]
        if found["found"]:
            lines.append(f"  >>> set camera.device_index to {found['index']} (or press "
                         f"\"{tr('find_camera')}\" on the main screen)")
        ok = False

    section("ai")
    try:
        import dino_engine
        t0 = time.time()
        dx = dino_engine.DinoExtractor(dino_weights_path(settings), int(settings.get("ai.num_threads", 1)))
        lines.append(f"DINOv2-S loaded in {time.time() - t0:.1f}s from {dx.weights_path}")
        test_img = frame if live else np.full((480, 640, 3), 90, np.uint8)
        emb = dx.embed(test_img)
        samples = []
        for _ in range(5):
            t = time.perf_counter()
            dx.embed(test_img)
            samples.append((time.perf_counter() - t) * 1000)
        lines.append(f"embedding dim={emb.shape[0]} norm={np.linalg.norm(emb):.3f}, "
                     f"{float(np.median(samples)):.0f} ms per picture (a sale looks at two)")
        cs = settings.section("collection")
        path = products_path(settings)
        products = collection.load_products(path)
        lines.append(f"product list: {len(products)} products ({path})")
        root = samples_root(settings)
        n = len(collection.pending_uploads(root)) if os.path.isdir(root) else 0
        days = len(os.listdir(root)) if os.path.isdir(root) else 0
        lines.append(f"samples: {root} ({days} days" + (f", {n} not uploaded yet)" if cs.get("upload", True) else ")"))
    except Exception as exc:
        ok = False
        lines.append(f"AI FAILED: {exc}")
        lines.append(traceback.format_exc())

    section("scale")
    sc = settings.section("scale")
    lines.append(f"ports: {list_serial_ports() or 'none'}")
    sample = parse_weight(b"ST,GS,+  1.234kg\r\n")
    lines.append(f"parser: {'OK' if sample and abs(sample.weight_kg - 1.234) < 1e-6 else 'FAILED'}")
    lines.append(f"mode: {scale_mode_reason(settings)}")
    try:
        hid_scales = list_hid_scales()
        lines.append(f"USB HID scales: {len(hid_scales)}" + "".join(f"\n  {d}" for d in hid_scales))
    except Exception as exc:
        lines.append(f"USB HID enumeration failed: {exc}")
    source, _reason = resolve_source(sc)
    if source == SOURCE_SIMULATE:
        if (sc.get("port") or "").strip() and str(sc.get("source") or "") in ("", "simulate") and sc.get("simulate"):
            ok = False
            lines.append("  PROBLEM: a COM port is configured but simulation is ON, so the app shows a "
                         "simulated weight while the settings dialog tests the real port.")
    elif source == SOURCE_HID:
        from hid_scale import test_hid_scale
        rep = test_hid_scale(sc.get("hid_path", ""), 3.0)
        lines.append(f"USB HID scale: {'OK ' if rep['ok'] else 'PROBLEM '}{rep['message']}")
        lines += [f"  {r}" for r in rep.get("raw", [])[:4]]
        if not rep["ok"]:
            ok = False
    else:
        rep = diagnose_scale(sc, quick=True)
        lines.append(f"hardware scale on {sc['port']}: {'OK ' if rep['ok'] else 'PROBLEM '}{rep['summary']}")
        lines += [f"  {ln}" for ln in rep["report"].splitlines()]

    section("printer")
    pr = settings.section("printer")
    lines.append(f"windows printers: {list_windows_printers() or 'none'}")
    lines.append(f"configured: interface={pr['interface']} printer={pr.get('printer_name') or '-'} port={pr.get('port') or '-'} "
                 f"paper={pr['paper_width']}mm mode={pr['mode']}")
    try:
        cfg = dict(pr, interface="file", file_path=data_path("selftest_receipt.bin"))
        printer = ReceiptPrinter(cfg, settings.section("general"), receipt_labels())
        inv = Invoice(1, [InvoiceLine("Test / آزمایش", 1.234, 25000)], store_name=settings.get("general.store_name"),
                      currency=settings.get("general.currency"))
        lines.append("ESC/POS job: " + printer.print_invoice(inv))
        printer.preview_image(inv).save(data_path("selftest_receipt.png"))
    except Exception as exc:
        ok = False
        lines.append(f"printer FAILED: {exc}")

    section("remote support")
    sup = settings.section("support")
    url = (sup.get("url") or "").strip() or support_config.DEFAULT_URL
    token = (sup.get("token") or "").strip() or support_config.DEFAULT_TOKEN
    lines.append(f"enabled={bool(sup.get('enabled'))}  url={url or '(none)'}  "
                 f"key={'built into this build' if not (sup.get('token') or '').strip() else 'from config.json'}"
                 f"  every {sup.get('interval_min', 10)} min")
    bundle = remote_support.ca_bundle()
    lines.append(f"TLS trust: {bundle or 'the machine certificate store (certifi is NOT bundled)'}")
    if bundle is None:
        # the exact failure this was built to prevent, so it must be loud
        lines.append("  WARNING: without the shipped bundle this till depends on the Windows "
                     "certificate store, which is what made the support channel fail before.")
        ok = False
    if not url or not token:
        lines.append("no support service configured, nothing to check")
    else:
        # only a reachability check: posting a snapshot here would register the
        # build machine as a till every time anybody runs the self-test
        try:
            context = remote_support.ssl_context(str(sup.get("ca_file") or ""))
            t0 = time.time()
            with urllib.request.urlopen(url.rstrip("/") + "/healthz", timeout=20, context=context) as resp:
                body = resp.read(4096).decode("utf-8", errors="replace").strip()
            lines.append(f"reached {url} in {time.time() - t0:.1f}s: HTTP {resp.status} {body}")
        except Exception as exc:
            lines.append(f"CANNOT REACH {url}: {remote_support.explain_tls_error(exc, url)}")
            ok = False

    lines.append("")
    lines.append("RESULT: " + ("OK" if ok else "PROBLEMS FOUND"))
    report = "\n".join(lines)
    with open(data_path("selftest_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(report)
    try:
        print(report)
    except Exception:
        pass
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #
import cv2
from PyQt6.QtCore import Qt, QTimer, QObject, pyqtSignal, QRectF, QBuffer, QThread, QSize
from PyQt6.QtGui import (QImage, QPainter, QPen, QColor, QFont, QKeySequence, QShortcut, QFontDatabase,
                         QGuiApplication, QIcon, QPixmap)
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout,
                             QGridLayout, QTableWidget, QTableWidgetItem, QHeaderView, QSlider, QDoubleSpinBox,
                             QSpinBox, QComboBox, QLineEdit, QDialog, QDialogButtonBox, QFormLayout, QTabWidget,
                             QCheckBox, QMessageBox, QFrame, QProgressBar, QSizePolicy, QAbstractItemView,
                             QFileDialog, QPlainTextEdit, QStatusBar, QSplitter, QListWidget, QListWidgetItem)

from rtk_camera import open_camera, find_camera, CameraThread
from printer_driver import (ReceiptPrinter, Invoice, InvoiceLine, list_windows_printers, default_windows_printer,
                            fmt_money, fmt_weight)


class Bus(QObject):
    """Thread-safe bridge: worker threads emit, GUI slots receive."""
    weight = pyqtSignal(object)                  # WeightReading
    camera_ready = pyqtSignal(object)            # CameraOpenResult
    camera_found = pyqtSignal(object)            # find_camera() report
    scale_found = pyqtSignal(object)             # find_scale() report
    run_on_ui = pyqtSignal(object)               # a callable to run on the GUI thread
    toast = pyqtSignal(str, bool)                # message, is_error
    print_done = pyqtSignal(bool, str)
    dialog_result = pyqtSignal(str, str, bool)   # kind, text, is_error  (settings dialog workers)


STYLE = """
QMainWindow, QDialog { background: #14171c; }
QWidget { color: #e8eaf0; font-size: 15px; }
QLabel#title { font-size: 20px; font-weight: 600; color: #9fb3ff; }
QLabel#weight { font-size: 54px; font-weight: 700; color: #7CFC9A; font-family: Consolas, 'Segoe UI', monospace; }
QLabel#total { font-size: 34px; font-weight: 700; color: #ffd166; }
QLabel#detected { font-size: 26px; font-weight: 700; color: #ffffff; }
QLabel#banner { font-size: 16px; font-weight: 700; color: #14171c; background: #ffcc4d; border-radius: 8px; padding: 8px; }
QPushButton { background: #2b3140; border: 1px solid #3b4252; border-radius: 8px; padding: 10px 14px; font-weight: 600; }
QPushButton:hover { background: #363d4f; }
QPushButton:pressed { background: #1f2430; }
QPushButton:disabled { color: #7a8194; background: #232833; }
QPushButton#primary { background: #2f6fed; border-color: #2f6fed; font-size: 18px; padding: 14px; }
QPushButton#primary:hover { background: #3b7cff; }
QPushButton#success { background: #1f9d55; border-color: #1f9d55; font-size: 18px; padding: 14px; }
QPushButton#success:hover { background: #26b463; }
QPushButton#danger { background: #a1343e; border-color: #a1343e; }
QPushButton#danger:hover { background: #c03f4b; }
QPushButton#warn { background: #8a6d1f; border-color: #8a6d1f; }
QTableWidget { background: #1b1f27; alternate-background-color: #20252f; gridline-color: #2c3340; border: 1px solid #2c3340; border-radius: 6px; }
QHeaderView::section { background: #262c38; padding: 8px; border: none; font-weight: 600; }
QTableWidget::item { padding: 6px; }
QTableWidget::item:selected { background: #2f6fed; }
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox, QPlainTextEdit, QListWidget { background: #1b1f27; border: 1px solid #3b4252; border-radius: 6px; padding: 6px; }
QComboBox QAbstractItemView { background: #1b1f27; selection-background-color: #2f6fed; }
QTabWidget::pane { border: 1px solid #2c3340; border-radius: 6px; }
QTabBar::tab { background: #232833; padding: 10px 18px; margin-right: 2px; border-top-left-radius: 6px; border-top-right-radius: 6px; }
QTabBar::tab:selected { background: #2f6fed; }
QProgressBar { background: #1b1f27; border: 1px solid #3b4252; border-radius: 6px; text-align: center; height: 20px; }
QProgressBar::chunk { background: #2f6fed; border-radius: 5px; }
QSlider::groove:horizontal { height: 8px; background: #2b3140; border-radius: 4px; }
QSlider::handle:horizontal { width: 22px; margin: -8px 0; background: #9fb3ff; border-radius: 11px; }
QStatusBar { background: #0f1115; color: #9aa3b5; font-size: 13px; }
QCheckBox::indicator, QRadioButton::indicator { width: 20px; height: 20px; }
"""
PILL = "padding:3px 10px;border-radius:10px;background:%s;font-size:13px"
PILL_NEUTRAL, PILL_OK, PILL_WARN, PILL_BAD = "#2a2f3a", "#1f9d55", "#8a6d1f", "#a1343e"
#: the name tag on the camera picture: sure / a choice is needed / still looking
COL_SURE, COL_UNSURE, COL_WAIT = "#38d67a", "#ffcc4d", "#9fb3ff"
COL_UNKNOWN = COL_WAIT
WEIGHT_FRESH, WEIGHT_UNSTABLE, WEIGHT_STALE = "color:#7CFC9A", "color:#ffcc4d", "color:#6f7a8f"


# ------------------------------------------------------------------ helpers
def np_to_qimage(frame: np.ndarray) -> QImage:
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    frame = np.ascontiguousarray(frame)
    h, w = frame.shape[:2]
    return QImage(frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888).copy()


def msg_info(parent, text):
    QMessageBox.information(parent, tr("info"), text)


def msg_error(parent, text):
    QMessageBox.critical(parent, tr("error"), text)


def ask(parent, text) -> bool:
    return QMessageBox.question(parent, tr("confirm"), text,
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes


# ------------------------------------------------------------ video view
class VideoWidget(QWidget):
    """The camera picture, with a box and a name on the pastry that was just added."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image: Optional[QImage] = None
        self.caption = ""
        self.box: Optional[Tuple[int, int, int, int]] = None     # x0, y0, x1, y1 in picture pixels
        self.label = ""
        self.colour = COL_UNKNOWN

    def set_frame(self, frame: np.ndarray):
        self.image = np_to_qimage(frame)
        self.update()

    def mark(self, label: str = "", box: Optional[Tuple[int, int, int, int]] = None, colour: str = COL_UNKNOWN):
        """Name what is on the scale; with no label the picture is left bare."""
        self.label, self.box, self.colour = label, (box if label else None), colour
        self.update()

    def _map(self) -> Tuple[float, float, float]:
        iw, ih = self.image.width(), self.image.height()
        scale = min(self.width() / iw, self.height() / ih)
        return (self.width() - iw * scale) / 2, (self.height() - ih * scale) / 2, scale

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor("#0b0d11"))
        if self.image is None:
            p.setPen(QColor("#5a6275"))
            p.setFont(QFont("Segoe UI", 16))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, tr("no_camera"))
            return
        iw, ih = self.image.width(), self.image.height()
        ox, oy, scale = self._map()
        dw, dh = iw * scale, ih * scale
        p.drawImage(QRectF(ox, oy, dw, dh), self.image)
        if self.label:
            colour = QColor(self.colour)
            if self.box is not None:
                x0, y0, x1, y1 = self.box
                rect = QRectF(ox + x0 * scale, oy + y0 * scale, (x1 - x0) * scale, (y1 - y0) * scale)
                p.setPen(QPen(colour, 3))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(rect, 6, 6)
            else:
                rect = QRectF(ox + dw * 0.25, oy + dh * 0.2, dw * 0.5, 0)
            font = QFont(self.font())
            font.setPointSize(15)
            font.setBold(True)
            p.setFont(font)
            fm = p.fontMetrics()
            tw, th = fm.horizontalAdvance(self.label) + 20, fm.height() + 10
            tx = min(max(ox + 2, rect.center().x() - tw / 2), ox + dw - tw - 2)
            ty = rect.top() - th - 4
            if ty < oy + 2:                       # no room above the box: put the name inside it
                ty = rect.top() + 4
            tag = QRectF(tx, ty, tw, th)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(colour.red(), colour.green(), colour.blue(), 235))
            p.drawRoundedRect(tag, 6, 6)
            p.setPen(QColor("#0b0d11"))
            p.drawText(tag, Qt.AlignmentFlag.AlignCenter, self.label)
        if self.caption:
            p.setFont(QFont("Segoe UI", 9))
            p.setPen(QColor(230, 230, 230, 200))
            p.drawText(QRectF(ox + 8, oy + 6, dw - 16, 20), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.caption)
        p.end()


class SettingsDialog(QDialog):
    def __init__(self, parent, settings: SettingsManager, printer_factory, bus: Bus):
        super().__init__(parent)
        self.settings, self.printer_factory, self.bus = settings, printer_factory, bus
        self.setWindowTitle(tr("settings"))
        self.resize(960, 720)
        self._monitor: Optional[ScaleReader] = None
        self._suggestion: Optional[dict] = None
        self._found: Optional[dict] = None
        self._diag_running = False
        tabs = QTabWidget()
        tabs.addTab(self._general_tab(), tr("tab_general"))
        tabs.addTab(self._camera_tab(), tr("tab_camera"))
        tabs.addTab(self._scale_tab(), tr("tab_scale"))
        tabs.addTab(self._printer_tab(), tr("tab_printer"))
        tabs.addTab(self._benchmark_tab(), tr("tab_benchmark"))
        tabs.addTab(self._support_tab(), tr("tab_support"))
        lay = QVBoxLayout(self)
        lay.addWidget(tabs)
        note = QLabel(tr("restart_note"))
        note.setStyleSheet("color:#9aa3b5")
        lay.addWidget(note)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(self.save)
        box.rejected.connect(self.reject)
        lay.addWidget(box)
        self.bus.dialog_result.connect(self.on_dialog_result)

    def on_dialog_result(self, kind: str, text: str, is_error: bool):
        if kind == "support":
            self.sup_test_btn.setEnabled(True)
            (msg_error if is_error else msg_info)(self, text)
            return
        if kind == "scale_line":
            self._append_scale(text)
        elif kind == "scale_done":
            self._diag_running = False
            self.diag_btn.setEnabled(True)
            self.find_btn.setEnabled(True)
            self.apply_btn.setEnabled(self._suggestion is not None)
            self._append_scale(("PROBLEM: " if is_error else "OK: ") + text)
            # The bug this fixes: a diagnosis that succeeds returns no "suggestion",
            # so the only code that ever left simulation on was unreachable exactly
            # when the hardware worked first time.
            if not is_error and self.source.currentData() == SOURCE_SIMULATE:
                self.source.setCurrentIndex([SOURCE_AUTO, SOURCE_HID, SOURCE_SERIAL,
                                             SOURCE_SIMULATE].index(SOURCE_SERIAL))
                self._append_scale("-> " + tr("sim_unticked"))
        elif kind == "scale_found":
            self._diag_running = False
            self.find_btn.setEnabled(True)
            self.diag_btn.setEnabled(True)
            self._append_scale(("PROBLEM: " if is_error else "OK: ") + text)
            if self._found:
                self._apply_found()
                msg_info(self, tr("find_scale_found", label=self._found["label"]))
            else:
                msg_error(self, tr("find_scale_none"))
        elif kind == "print":
            (msg_error if is_error else msg_info)(self, text)

    def done(self, result: int):
        self._stop_monitor()
        try:
            self.bus.dialog_result.disconnect(self.on_dialog_result)
        except (TypeError, RuntimeError):
            pass
        super().done(result)

    # -- general
    def _general_tab(self):
        w = QWidget()
        f = QFormLayout(w)
        g, pos, cs = self.settings.section("general"), self.settings.section("pos"), self.settings.section("collection")
        self.lang = QComboBox()
        self.lang.addItem("فارسی (Persian)", "fa")
        self.lang.addItem("English", "en")
        self.lang.setCurrentIndex(0 if g["language"] == "fa" else 1)
        self.store = QLineEdit(g["store_name"])
        self.currency = QLineEdit(g["currency"])
        self.cur_dec = QSpinBox()
        self.cur_dec.setRange(0, 4)
        self.cur_dec.setValue(int(g["currency_decimals"]))
        self.auto_add = QCheckBox(tr("auto_add"))
        self.auto_add.setChecked(bool(cs.get("auto_add", True)))
        self.auto_score = QSpinBox()
        self.auto_score.setRange(50, 100)
        self.auto_score.setSuffix(" %")
        self.auto_score.setValue(int(round(100 * float(cs.get("auto_min_score", 0.99)))))
        f.addRow(tr("language"), self.lang)
        f.addRow(tr("store_name"), self.store)
        f.addRow(tr("currency"), self.currency)
        f.addRow(tr("currency_decimals"), self.cur_dec)
        f.addRow("", self.auto_add)
        f.addRow(tr("auto_min_score"), self.auto_score)
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setRange(0.001, 1.0)
        self.tolerance.setDecimals(3)
        self.tolerance.setSingleStep(0.005)
        self.tolerance.setValue(float(pos.get("weight_tolerance_kg", 0.02)))
        self.block_mismatch = QCheckBox(tr("block_mismatch"))
        self.block_mismatch.setChecked(bool(pos.get("block_checkout_on_mismatch", True)))
        f.addRow(tr("weight_tolerance"), self.tolerance)
        f.addRow("", self.block_mismatch)
        return w

    # -- how well it recognises
    def _benchmark_tab(self):
        """Read-only: benchmark.csv, added up."""
        w = QWidget()
        v = QVBoxLayout(w)
        bench = getattr(self.parent(), "bench", None)
        rows = bench.since(None) if bench else []

        def pct(x): return "—" if x is None else f"{100 * x:.0f}%"
        def num(x, d=0): return "—" if x is None else f"{x:.{d}f}"

        def table(first: str, data) -> QTableWidget:
            heads = [first] + [tr(k) for k in ("bench_n", "bench_top1", "bench_top3", "bench_auto", "bench_auto_right",
                                               "bench_model", "bench_wait", "bench_confirm")]
            t = QTableWidget(len(data), len(heads))
            t.setHorizontalHeaderLabels(heads)
            t.verticalHeader().setVisible(False)
            t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            t.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
            for i, (name, f) in enumerate(data):
                cells = [name, str(f["n"]), pct(f["top1"]), pct(f["top3"]), pct(f["auto"]), pct(f["auto_right"]),
                         num(f["model_ms"]), num(f["wait_ms"]), num(f["confirm_s"], 1)]
                for k, text in enumerate(cells):
                    t.setItem(i, k, QTableWidgetItem(text))
            hh = t.horizontalHeader()
            hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
            hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            return t

        self.bench_total = table(tr("bench_period"), (
            [(tr("bench_today"), benchmark.figures(bench.since(0) if bench else [])),
             (tr("bench_week"), benchmark.figures(bench.since(6) if bench else [])),
             (tr("bench_all"), benchmark.figures(rows))]
            + [(tr("bench_band", band=b), f) for b, f in benchmark.by_experience(rows)]))
        self.bench_products = table(tr("col_item"), benchmark.groups(rows, lambda r: r.get("product_name") or "?"))
        note = QLabel(tr("bench_note"))
        note.setWordWrap(True)
        note.setStyleSheet("color:#9aa3b5")
        path = QLabel(bench.path if bench else "")
        path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        path.setWordWrap(True)
        v.addWidget(self.bench_total, 3)
        v.addWidget(self.bench_products, 4)
        v.addWidget(note)
        v.addWidget(path)
        return w

    # -- camera
    def _camera_tab(self):
        w = QWidget()
        f = QFormLayout(w)
        c = self.settings.section("camera")
        self.backend = QComboBox()
        keys = ["auto", "rtk", "opencv"]
        for key in keys:
            self.backend.addItem(tr(f"backend_{key}"), key)
        self.backend.setCurrentIndex(keys.index(c["backend"]) if c["backend"] in keys else 0)
        rtk_note = QLabel(tr("rtk_note"))
        rtk_note.setWordWrap(True)
        rtk_note.setStyleSheet("color:#9aa3b5;font-size:13px")
        self.dev_index = QSpinBox()
        self.dev_index.setRange(0, 9)
        self.dev_index.setValue(int(c["device_index"]))
        self.resolution = QComboBox()
        for res in ("640x480", "800x600", "1280x720", "1920x1080"):
            self.resolution.addItem(res)
        self.resolution.setEditable(True)
        self.resolution.setCurrentText(f"{c['width']}x{c['height']}")
        self.mirror = QCheckBox(tr("mirror"))
        self.mirror.setChecked(bool(c["mirror"]))
        self.rotate = QComboBox()
        for r in (0, 90, 180, 270):
            self.rotate.addItem(f"{r}°", r)
        rot = int(c.get("rotate", 0))
        self.rotate.setCurrentIndex((0, 90, 180, 270).index(rot) if rot in (0, 90, 180, 270) else 0)
        self.video = QLineEdit(c.get("video_file", ""))
        browse = QPushButton(tr("browse"))
        browse.clicked.connect(self._browse_video)
        vrow = QHBoxLayout()
        vrow.addWidget(self.video)
        vrow.addWidget(browse)
        f.addRow(tr("backend"), self.backend)
        f.addRow("", rtk_note)
        f.addRow(tr("device_index"), self.dev_index)
        f.addRow(tr("resolution"), self.resolution)
        f.addRow("", self.mirror)
        f.addRow(tr("rotate"), self.rotate)
        f.addRow(tr("video_file"), vrow)
        return w

    def _browse_video(self):
        path, _ = QFileDialog.getOpenFileName(self, tr("video_file"), "", "Video (*.avi *.mp4 *.mkv *.mov);;All (*)")
        if path:
            self.video.setText(path)

    # -- scale
    def _scale_tab(self):
        w = QWidget()
        outer = QVBoxLayout(w)
        f = QFormLayout()
        s = self.settings.section("scale")
        self.source = QComboBox()
        for key in (SOURCE_AUTO, SOURCE_HID, SOURCE_SERIAL, SOURCE_SIMULATE):
            self.source.addItem(tr(f"source_{key}"), key)
        current = str(s.get("source") or (SOURCE_SIMULATE if s.get("simulate") else SOURCE_AUTO))
        keys = [SOURCE_AUTO, SOURCE_HID, SOURCE_SERIAL, SOURCE_SIMULATE]
        self.source.setCurrentIndex(keys.index(current) if current in keys else 0)
        self.hid = QComboBox()
        self._scan_hid()
        hid_rescan = QPushButton(tr("scan_ports"))
        hid_rescan.clicked.connect(self._scan_hid)
        hrow = QHBoxLayout(); hrow.addWidget(self.hid); hrow.addWidget(hid_rescan)
        self.port = QComboBox()
        self.port.setEditable(True)
        scan = QPushButton(tr("scan_ports"))
        scan.clicked.connect(self._scan_ports)
        self._scan_ports()
        self.port.setCurrentText(s["port"])
        prow = QHBoxLayout(); prow.addWidget(self.port); prow.addWidget(scan)
        self.baud = QComboBox()
        for b in BAUDRATES:
            self.baud.addItem(str(b), b)
        self.baud.setCurrentText(str(s["baudrate"]))
        self.bits = QComboBox()
        for b in (8, 7):
            self.bits.addItem(str(b), b)
        self.bits.setCurrentText(str(s["bytesize"]))
        self.parity = QComboBox()
        for label, val in (("None", "N"), ("Even", "E"), ("Odd", "O"), ("Mark", "M"), ("Space", "S")):
            self.parity.addItem(label, val)
        pv = str(s["parity"]).upper()[:1]
        self.parity.setCurrentIndex("NEOMS".index(pv) if pv in "NEOMS" else 0)
        self.stop = QComboBox()
        for v in (1, 1.5, 2):
            self.stop.addItem(str(v), v)
        self.stop.setCurrentText(str(s["stopbits"]))
        self.poll = QLineEdit(s.get("poll_command", ""))
        self.poll.setPlaceholderText(r"e.g. W\r\n  or  \x05  (empty = continuous stream)")
        self.unit = QComboBox()
        for u in ("auto", "kg", "g", "lb"):
            self.unit.addItem(u)
        self.unit.setCurrentText(s.get("unit", "auto"))
        self.implied = QSpinBox()
        self.implied.setRange(0, 4)
        self.implied.setValue(int(s.get("implied_decimals", 0)))
        self.hold = QDoubleSpinBox()
        self.hold.setRange(1, 60)
        self.hold.setValue(float(s.get("hold_last_s", 5.0)))
        self.stable_only = QCheckBox(tr("stable_only"))
        self.stable_only.setChecked(bool(s.get("stable_only", False)))
        f.addRow(tr("scale_source"), self.source)
        f.addRow(tr("hid_device"), hrow)
        f.addRow(tr("com_port"), prow)
        f.addRow(tr("baudrate"), self.baud)
        f.addRow(tr("data_bits"), self.bits)
        f.addRow(tr("parity"), self.parity)
        f.addRow(tr("stop_bits"), self.stop)
        f.addRow(tr("poll_command"), self.poll)
        f.addRow(tr("unit"), self.unit)
        f.addRow(tr("implied_decimals"), self.implied)
        f.addRow(tr("scale_hold"), self.hold)
        f.addRow("", self.stable_only)
        outer.addLayout(f)
        brow = QHBoxLayout()
        self.find_btn = QPushButton(tr("find_scale"))
        self.find_btn.setObjectName("primary")
        self.find_btn.clicked.connect(self._find_scale)
        self.monitor_btn = QPushButton(tr("start_monitor"))
        self.monitor_btn.clicked.connect(self._toggle_monitor)
        self.diag_btn = QPushButton(tr("diagnose_scale"))
        self.diag_btn.clicked.connect(self._diagnose)
        self.apply_btn = QPushButton(tr("apply_suggestion"))
        self.apply_btn.setEnabled(False)
        self.apply_btn.clicked.connect(self._apply_suggestion)
        copy_btn = QPushButton(tr("copy_report"))
        copy_btn.clicked.connect(self._copy_report)
        for b in (self.find_btn, self.monitor_btn, self.diag_btn, self.apply_btn, copy_btn):
            brow.addWidget(b)
        outer.addLayout(brow)
        outer.addWidget(QLabel(tr("serial_monitor")))
        self.scale_result = QPlainTextEdit()
        self.scale_result.setReadOnly(True)
        self.scale_result.setMinimumHeight(150)
        self.scale_result.setMaximumBlockCount(400)
        self.scale_result.setStyleSheet("font-family: Consolas, monospace; font-size: 13px")
        self.scale_result.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        outer.addWidget(self.scale_result, 1)
        return w

    def _scan_hid(self):
        cur = self.hid.currentData()
        self.hid.clear()
        try:
            devices = list_hid_scales()
        except Exception:
            devices = []
        if not devices:
            self.hid.addItem(tr("hid_none"), "")
        for d in devices:
            self.hid.addItem(f"{d.product or 'scale'} [{d.vid:04X}:{d.pid:04X}]", d.path)
        if cur:
            i = self.hid.findData(cur)
            if i >= 0:
                self.hid.setCurrentIndex(i)

    def _find_scale(self):
        """Search USB HID devices and every COM port, then offer what answered."""
        if self._diag_running:
            return
        self._stop_monitor()
        self._found = None
        self._diag_running = True
        self.find_btn.setEnabled(False)
        self.diag_btn.setEnabled(False)
        self._append_scale("=== " + tr("find_scale_running") + " ===")

        def work():
            try:
                res = find_scale(progress=lambda line: self.bus.dialog_result.emit("scale_line", line, False))
                self._found = res.get("best") if res.get("found") else None
                message = (tr("find_scale_found", label=res["best"]["label"]) if res.get("found")
                           else tr("find_scale_none"))
                self.bus.dialog_result.emit("scale_found", message, not res.get("found"))
            except Exception as exc:
                self.bus.dialog_result.emit("scale_found", str(exc), True)

        self._diag_thread = threading.Thread(target=work, daemon=True)
        self._diag_thread.start()

    def _apply_found(self):
        cfg = (self._found or {}).get("config") or {}
        if not cfg:
            return
        source = cfg.get("source", SOURCE_SERIAL)
        keys = [SOURCE_AUTO, SOURCE_HID, SOURCE_SERIAL, SOURCE_SIMULATE]
        self.source.setCurrentIndex(keys.index(source) if source in keys else 0)
        if cfg.get("hid_path"):
            self._scan_hid()
            i = self.hid.findData(cfg["hid_path"])
            if i >= 0:
                self.hid.setCurrentIndex(i)
        if cfg.get("port"):
            self.port.setCurrentText(cfg["port"])
            self.baud.setCurrentText(str(cfg.get("baudrate", 9600)))
            self.bits.setCurrentText(str(cfg.get("bytesize", 8)))
            self.parity.setCurrentIndex("NEOMS".index(cfg.get("parity", "N")))
            self.stop.setCurrentText(str(cfg.get("stopbits", 1)))
            self.poll.setText(cfg.get("poll_command", ""))
        self._append_scale("applied: " + json.dumps({k: v for k, v in cfg.items() if k != "hid_path"}))

    def _scan_ports(self):
        cur = self.port.currentText()
        self.port.clear()
        for dev, desc in list_serial_ports():
            self.port.addItem(dev, dev)
            self.port.setItemData(self.port.count() - 1, f"{dev} - {desc}", Qt.ItemDataRole.ToolTipRole)
        self.port.setCurrentText(cur)

    def _scale_config(self) -> dict:
        cfg = self.settings.section("scale")
        source = self.source.currentData()
        cfg.update({"source": source, "hid_path": self.hid.currentData() or "",
                    "port": self.port.currentText().strip(), "baudrate": int(self.baud.currentText()),
                    "bytesize": int(self.bits.currentText()), "parity": self.parity.currentData(),
                    "stopbits": float(self.stop.currentText()), "poll_command": self.poll.text(),
                    "unit": self.unit.currentText(), "implied_decimals": self.implied.value(),
                    "hold_last_s": float(self.hold.value()), "stable_only": self.stable_only.isChecked(),
                    "simulate": source == SOURCE_SIMULATE, "enabled": True})
        return cfg

    def _append_scale(self, text: str):
        self.scale_result.appendPlainText(text)

    def _toggle_monitor(self):
        if self._monitor is not None:
            self._stop_monitor()
            return
        if self._diag_running:
            return
        cfg = self._scale_config()
        if not cfg["port"]:
            self._append_scale("no COM port selected")
            return
        reader = ScaleReader(cfg)

        def on_frame(frame: bytes, reading):
            parsed = f"  ->  {reading.weight_kg:.3f} kg{'' if reading.stable else ' (unstable)'}" if reading else "  ->  (no weight parsed)"
            self.bus.dialog_result.emit("scale_line", f"{time.strftime('%H:%M:%S')}  {printable(frame):<40} hex: {hexdump(frame, 16)}{parsed}", False)

        reader.subscribe_frames(on_frame)
        reader.start()
        self._monitor = reader
        self.monitor_btn.setText(tr("stop_monitor"))
        self._append_scale(f"--- monitor {cfg['port']} @ {cfg['baudrate']} {cfg['bytesize']}{cfg['parity']}{cfg['stopbits']:g} ---")
        QTimer.singleShot(1500, self._monitor_status)

    def _monitor_status(self):
        if self._monitor is None:
            return
        h = self._monitor.health()
        if h["status"] == "error":
            self._append_scale(f"port error: {h['error']}")
        elif h["bytes"] == 0:
            self._append_scale("port open, waiting for data ... (nothing received yet)")
            QTimer.singleShot(3000, self._monitor_status)
        elif h.get("unstable"):
            self._append_scale(f"note: {h['unstable']} of {h['readings']} readings are flagged unstable (motion)")

    def _stop_monitor(self):
        if self._monitor is not None:
            try:
                self._monitor.stop()
            except Exception:
                pass
            self._monitor = None
            self.monitor_btn.setText(tr("start_monitor"))

    def _diagnose(self):
        if self._diag_running:
            return
        self._stop_monitor()
        cfg = self._scale_config()
        self._suggestion = None
        self.apply_btn.setEnabled(False)
        self._diag_running = True
        self.diag_btn.setEnabled(False)
        self._append_scale("=== " + tr("diag_running") + " ===")

        def work():
            try:
                rep = diagnose_scale(cfg, progress=lambda line: self.bus.dialog_result.emit("scale_line", line, False))
                self._suggestion = rep.get("suggestion")
                self.bus.dialog_result.emit("scale_done", rep["summary"], not rep["ok"])
            except Exception as exc:
                self.bus.dialog_result.emit("scale_done", str(exc), True)

        self._diag_thread = threading.Thread(target=work, daemon=True)
        self._diag_thread.start()

    def _apply_suggestion(self):
        sug = self._suggestion or {}
        if "baudrate" in sug:
            self.baud.setCurrentText(str(sug["baudrate"]))
        if "bytesize" in sug:
            self.bits.setCurrentText(str(sug["bytesize"]))
        if "parity" in sug:
            self.parity.setCurrentIndex("NEOMS".index(sug["parity"]))
        if "stopbits" in sug:
            self.stop.setCurrentText(str(sug["stopbits"]))
        if "poll_command" in sug:
            self.poll.setText(sug["poll_command"])
        self.source.setCurrentIndex([SOURCE_AUTO, SOURCE_HID, SOURCE_SERIAL, SOURCE_SIMULATE].index(SOURCE_SERIAL))
        self._append_scale("applied: " + json.dumps(sug))

    def _copy_report(self):
        QGuiApplication.clipboard().setText(self.scale_result.toPlainText())
        self._append_scale(tr("report_copied"))

    # -- printer
    def _printer_tab(self):
        w = QWidget()
        f = QFormLayout(w)
        p = self.settings.section("printer")
        self.p_enabled = QCheckBox(tr("enable_printer"))
        self.p_enabled.setChecked(bool(p["enabled"]))
        self.iface = QComboBox()
        keys = ["windows", "serial", "file", "none"]
        for key in keys:
            self.iface.addItem(tr(f"iface_{key}"), key)
        self.iface.setCurrentIndex(keys.index(p["interface"]) if p["interface"] in keys else 0)
        self.pname = QComboBox()
        self.pname.setEditable(True)
        for name in list_windows_printers():
            self.pname.addItem(name)
        self.pname.setCurrentText(p.get("printer_name") or default_windows_printer())
        self.pport = QComboBox()
        self.pport.setEditable(True)
        for dev, _d in list_serial_ports():
            self.pport.addItem(dev)
        self.pport.setCurrentText(p.get("port", ""))
        self.pbaud = QComboBox()
        for b in BAUDRATES:
            self.pbaud.addItem(str(b), b)
        self.pbaud.setCurrentText(str(p["baudrate"]))
        self.paper = QComboBox()
        self.paper.addItem("58 mm", 58)
        self.paper.addItem("80 mm", 80)
        self.paper.setCurrentIndex(1 if int(p["paper_width"]) == 80 else 0)
        self.pmode = QComboBox()
        self.pmode.addItem(tr("mode_image"), "image")
        self.pmode.addItem(tr("mode_text"), "text")
        self.pmode.setCurrentIndex(0 if p["mode"] == "image" else 1)
        self.header = QPlainTextEdit(p.get("header", ""))
        self.header.setMaximumHeight(70)
        self.footer = QPlainTextEdit(p.get("footer", ""))
        self.footer.setMaximumHeight(70)
        self.cut = QCheckBox(tr("cut_paper"))
        self.cut.setChecked(bool(p.get("cut", True)))
        test = QPushButton(tr("print_test"))
        test.clicked.connect(self._print_test)
        f.addRow("", self.p_enabled)
        f.addRow(tr("printer_interface"), self.iface)
        f.addRow(tr("printer_name"), self.pname)
        f.addRow(tr("com_port"), self.pport)
        f.addRow(tr("baudrate"), self.pbaud)
        f.addRow(tr("paper_width"), self.paper)
        f.addRow(tr("print_mode"), self.pmode)
        f.addRow(tr("header_text"), self.header)
        f.addRow(tr("footer_text"), self.footer)
        f.addRow("", self.cut)
        f.addRow("", test)
        return w

    def _printer_config(self) -> dict:
        cfg = self.settings.section("printer")
        cfg.update({"enabled": self.p_enabled.isChecked(), "interface": self.iface.currentData(),
                    "printer_name": self.pname.currentText().strip(), "port": self.pport.currentText().strip(),
                    "baudrate": int(self.pbaud.currentText()), "paper_width": self.paper.currentData(),
                    "mode": self.pmode.currentData(), "header": self.header.toPlainText(),
                    "footer": self.footer.toPlainText(), "cut": self.cut.isChecked()})
        return cfg

    def _print_test(self):
        cfg = self._printer_config()
        if cfg["interface"] == "file":
            cfg["file_path"] = data_path("test_receipt.bin")
        general = self.settings.section("general")
        general.update({"store_name": self.store.text(), "currency": self.currency.text(), "language": self.lang.currentData()})

        def work():
            try:
                msg = self.printer_factory(cfg, general).print_test()
                self.bus.dialog_result.emit("print", tr("print_test_ok") + f" ({msg})", False)
            except Exception as exc:
                self.bus.dialog_result.emit("print", tr("print_failed", error=str(exc)), True)

        threading.Thread(target=work, daemon=True).start()

    def _support_tab(self):
        """Remote support, spelled out: the owner sees exactly what leaves the till."""
        w = QWidget()
        f = QFormLayout(w)
        sup = self.settings.section("support")
        self.sup_enabled = QCheckBox(tr("support_enabled"))
        self.sup_enabled.setChecked(bool(sup.get("enabled")))
        # left blank, these fall back to what the build was made with, so the
        # placeholder has to show the value that will actually be used
        self.sup_url = QLineEdit(sup.get("url", ""))
        self.sup_url.setPlaceholderText(support_config.DEFAULT_URL or "https://example.com/pos")
        self.sup_token = QLineEdit(sup.get("token", ""))
        self.sup_token.setEchoMode(QLineEdit.EchoMode.Password)
        self.sup_token.setPlaceholderText(tr("support_builtin_token") if support_config.have_defaults() else "")
        self.sup_interval = QSpinBox()
        self.sup_interval.setRange(1, 1440)
        self.sup_interval.setValue(int(sup.get("interval_min", 10)))
        self.sup_frames = QCheckBox(tr("support_frames"))
        self.sup_frames.setChecked(bool(sup.get("send_frames", True)))
        self.sup_log = QCheckBox(tr("support_log"))
        self.sup_log.setChecked(bool(sup.get("send_log", True)))
        self.sup_actions = QCheckBox(tr("support_actions"))
        self.sup_actions.setChecked(bool(sup.get("allow_actions", True)))
        self.sup_test_btn = QPushButton(tr("support_test"))
        self.sup_test_btn.clicked.connect(self._test_support)
        note = QLabel(tr("support_builtin", url=support_config.DEFAULT_URL) + "\n\n" + tr("support_note")
                      if support_config.have_defaults() else tr("support_note"))
        note.setWordWrap(True)
        note.setStyleSheet("color:#9aa3b5")
        actions = QLabel(", ".join(sorted(SUPPORT_ACTIONS)))
        actions.setWordWrap(True)
        actions.setStyleSheet("color:#9aa3b5")
        f.addRow(self.sup_enabled)
        f.addRow(tr("support_url"), self.sup_url)
        f.addRow(tr("support_token"), self.sup_token)
        f.addRow(tr("support_interval"), self.sup_interval)
        f.addRow(self.sup_frames)
        f.addRow(self.sup_log)
        f.addRow(self.sup_actions)
        f.addRow(actions)
        f.addRow(self.sup_test_btn)
        f.addRow(note)
        return w

    def _test_support(self):
        from remote_support import RemoteSupport as _RS
        self.sup_test_btn.setEnabled(False)
        # test what is typed in the boxes, not what was last saved
        typed = {"support.enabled": True, "support.url": self.sup_url.text().strip(),
                 "support.token": self.sup_token.text().strip(),
                 "support.ca_file": self.settings.get("support.ca_file", "")}
        probe = type("TypedSettings", (), {"get": lambda _s, key, default=None: typed.get(key, default)})()
        channel = _RS(probe, lambda: {"test": True, "at": dt.datetime.now().isoformat(timespec="seconds")},
                      lambda name, args: {})

        def work():
            try:
                channel.test()
                self.bus.dialog_result.emit("support", tr("support_ok"), False)
            except Exception as exc:
                self.bus.dialog_result.emit("support", str(exc), True)

        threading.Thread(target=work, daemon=True).start()

    # -- save
    def save(self):
        s = self.settings
        s.update_section("support", {"enabled": self.sup_enabled.isChecked(),
                                     "url": self.sup_url.text().strip(),
                                     "token": self.sup_token.text().strip(),
                                     "interval_min": int(self.sup_interval.value()),
                                     "send_frames": self.sup_frames.isChecked(),
                                     "send_log": self.sup_log.isChecked(),
                                     "allow_actions": self.sup_actions.isChecked()})
        s.update_section("general", {"language": self.lang.currentData(), "store_name": self.store.text().strip(),
                                     "currency": self.currency.text().strip(), "currency_decimals": self.cur_dec.value(),
                                     })
        s.update_section("collection", {"auto_add": self.auto_add.isChecked(),
                                        "auto_min_score": self.auto_score.value() / 100.0})
        s.update_section("pos", {"weight_tolerance_kg": float(self.tolerance.value()),
                                 "block_checkout_on_mismatch": self.block_mismatch.isChecked()})
        try:
            w, h = [int(x) for x in self.resolution.currentText().lower().replace("×", "x").split("x")]
        except Exception:
            w, h = 640, 480
        s.update_section("camera", {"backend": self.backend.currentData(), "device_index": self.dev_index.value(),
                                    "width": w, "height": h, "mirror": self.mirror.isChecked(),
                                    "rotate": self.rotate.currentData(), "video_file": self.video.text().strip()})
        s.update_section("scale", self._scale_config())
        s.update_section("printer", self._printer_config())
        s.save()
        self.accept()


# ------------------------------------------------------------ main window
class ProductDialog(QDialog):
    """Name, price and (for a new one, if it has one) Adad code of a pastry."""

    def __init__(self, parent, products: List[collection.Product], product: Optional[collection.Product] = None,
                 decimals: int = 0):
        super().__init__(parent)
        self.products, self.old = products, product
        self.product: Optional[collection.Product] = None
        self.setWindowTitle(tr("teach_edit") if product else tr("teach_new"))
        self.setMinimumWidth(420)
        f = QFormLayout(self)
        self.name = QLineEdit(product.name_fa if product else "")
        self.price = QDoubleSpinBox()
        self.price.setRange(0, 1e10)
        self.price.setDecimals(decimals)
        self.price.setGroupSeparatorShown(True)
        self.price.setValue(product.price_per_kg if product else 0)
        self.code = QLineEdit(product.code if product else "")
        self.code.setEnabled(product is None)            # the saved pictures are filed under it
        self.code.setPlaceholderText(tr("teach_code_hint"))
        self.problem = QLabel("")
        self.problem.setStyleSheet("color:#ff8a8a")
        self.problem.setWordWrap(True)
        f.addRow(tr("name"), self.name)
        f.addRow(tr("price_per_kg"), self.price)
        f.addRow(tr("teach_code"), self.code)
        f.addRow(self.problem)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        box.accepted.connect(self.accept)
        box.rejected.connect(self.reject)
        f.addRow(box)

    def accept(self):
        name, code = " ".join(self.name.text().split()), self.code.text().strip()
        if not name:
            self.problem.setText(tr("teach_need_name"))
            return
        others = [p for p in self.products if self.old is None or p.code != self.old.code]
        clash = next((p for p in others if p.code == code or (p.name_fa == name and
                                                              (self.old is None or self.old.name_fa != name))), None)
        if clash is not None:
            self.problem.setText(tr("teach_exists", name=clash.name_fa, code=clash.code))
            return
        base = self.old or collection.Product(code or collection.new_product_code(self.products), name)
        self.product = collection.Product(base.code, name, base.name_en, base.unit, base.group, self.price.value())
        super().accept()


class TeachDialog(QDialog):
    """Introduce a pastry and show it to the camera.

    Choose it (or add it) and put it on the scale: every time the weight
    settles higher, the pictures from before and after become one sample of the
    chosen pastry - the same kind of sample a sale leaves, so there is one
    model and one folder. While this is open nothing goes on the invoice.
    """
    GOAL = 5            # below this a pastry is rarely named right (measured on the real sales)
    STRIP = 30          # newest pictures shown

    def __init__(self, win: "MainWindow"):
        super().__init__(win)
        self.win = win
        self.setWindowTitle(tr("teach_title"))
        self.resize(int(win.width() * 0.94), int(win.height() * 0.92))
        self.collector = collection.Collector(win.collect_root, win.collector.till,
                                              lambda: {**win._collection_meta(), "mode": "teach"})
        self.samples: List[collection.SampleRef] = []
        self._loaded = False                 # the samples on disk have been counted
        self._closed = False
        self._rejected = set()               # ids thrown out, perhaps while still being learnt
        self._before: Optional[collection.Settled] = None    # the scale before what is on it now
        self._last_shot: Optional[np.ndarray] = None         # the last picture taken with the button
        self._fid = -1

        lay = QHBoxLayout(self)
        side = QVBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText(tr("collect_search"))
        self.search.textChanged.connect(lambda _t: self._fill_list())
        self.list = QListWidget()
        self.list.setMinimumWidth(240)
        self.list.setStyleSheet("QListWidget::item{padding:7px 4px}")          # finger-sized rows
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.currentItemChanged.connect(lambda _a, _b: self._product_changed())
        row = QHBoxLayout()
        self.new_btn = QPushButton(tr("teach_new"))
        self.new_btn.setObjectName("primary")
        self.new_btn.clicked.connect(lambda: self._edit(None))
        self.edit_btn = QPushButton(tr("teach_edit"))
        self.edit_btn.clicked.connect(lambda: self._edit(self.product()))
        row.addWidget(self.new_btn, 2)
        row.addWidget(self.edit_btn, 1)
        side.addWidget(self.search)
        side.addWidget(self.list, 1)
        side.addLayout(row)
        lay.addLayout(side, 2)

        main = QVBoxLayout()
        self.prompt = QLabel("")
        self.prompt.setObjectName("detected")
        self.prompt.setWordWrap(True)
        self.prompt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video = VideoWidget()
        self.guess = QLabel("")
        self.guess.setWordWrap(True)
        self.guess.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.progress = QProgressBar()
        self.progress.setRange(0, self.GOAL)
        self.strip = QListWidget()
        self.strip.setViewMode(QListWidget.ViewMode.IconMode)
        self.strip.setFlow(QListWidget.Flow.LeftToRight)
        self.strip.setWrapping(False)
        self.strip.setMovement(QListWidget.Movement.Static)
        self.strip.setIconSize(QSize(112, 84))
        self.strip.setFixedHeight(122)
        self.strip.itemSelectionChanged.connect(self._buttons)
        self.shot_btn = QPushButton(tr("teach_shot"))
        self.shot_btn.setObjectName("success")
        self.shot_btn.clicked.connect(self.take_shot)
        self.reject_btn = QPushButton(tr("teach_reject"))
        self.reject_btn.setObjectName("danger")
        self.reject_btn.clicked.connect(self._reject_selected)
        self.close_btn = QPushButton(tr("close"))
        self.close_btn.clicked.connect(self.accept)
        row = QHBoxLayout()
        row.addWidget(self.shot_btn, 3)
        row.addWidget(self.reject_btn, 2)
        row.addWidget(self.close_btn, 1)
        main.addWidget(self.prompt)
        main.addWidget(self.video, 1)
        main.addWidget(self.guess)
        main.addWidget(self.progress)
        main.addWidget(self.strip)
        main.addLayout(row)
        lay.addLayout(main, 5)
        for b in (self.new_btn, self.edit_btn, self.shot_btn, self.reject_btn, self.close_btn):
            b.setAutoDefault(False)          # Enter in the search box must not press one
            b.setMinimumHeight(60)

        self._fill_list()
        self._product_changed()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._draw)
        self.timer.start(50)
        root = win.collect_root

        def count():
            found = collection.list_samples(root)
            win._post(lambda: self._counted(found))
        threading.Thread(target=count, name="TeachCount", daemon=True).start()

    def done(self, result: int):
        self._closed = True
        self.timer.stop()
        super().done(result)

    # ---- the list
    def product(self) -> Optional[collection.Product]:
        item = self.list.currentItem()
        code = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        return next((p for p in self.win.collect_products if p.code == code), None)

    def pictures(self, code: str) -> List[collection.SampleRef]:
        return [s for s in self.samples if s.code == code]

    def _counted(self, found):
        if self._closed:
            return
        have = {s.sample_id for s in found}
        self.samples = ([s for s in found if s.sample_id not in self._rejected]
                        + [s for s in self.samples if s.sample_id not in have])
        self._loaded = True
        self._fill_list()
        self._product_changed()

    def _fill_list(self, select: Optional[str] = None):
        current = self.product()
        want = select or (current.code if current else None)
        text = self.search.text().strip().lower()
        counts: Dict[str, int] = {}
        for s in self.samples:
            counts[s.code] = counts.get(s.code, 0) + 1
        self.list.blockSignals(True)
        self.list.clear()
        for p in self.win.collect_products:
            if text and p.code != select and text not in f"{p.code}  {p.name_fa}  {p.name_en}".lower():
                continue
            n = counts.get(p.code, 0)
            item = QListWidgetItem(tr("teach_row", name=p.name_fa, n=n) if self._loaded else p.name_fa)
            item.setData(Qt.ItemDataRole.UserRole, p.code)
            if self._loaded:
                item.setForeground(QColor(COL_SURE if n >= self.GOAL else COL_UNSURE if n else "#9aa3b5"))
            self.list.addItem(item)
            if p.code == want:
                self.list.setCurrentItem(item)
        self.list.blockSignals(False)
        if self.product() is not current:
            self._product_changed()

    def _edit(self, product: Optional[collection.Product]):
        dlg = ProductDialog(self, self.win.collect_products, product,
                            int(self.win.settings.get("general.currency_decimals", 0)))
        if product is None and not self.win.collect_products_match(self.search.text()):
            dlg.name.setText(self.search.text().strip())     # searched for, not found: that is the new one
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.save_product(dlg.product)
        dlg.deleteLater()

    def save_product(self, product: collection.Product):
        settings = self.win.settings
        try:
            collection.save_product(products_path(settings), products_write_path(settings), product)
            self.win.reload_products()
        except Exception as exc:
            log.exception("saving a product")
            msg_error(self, str(exc))
            return
        self.search.clear()
        self._fill_list(select=product.code)
        self.list.scrollToItem(self.list.currentItem())
        self._product_changed()

    # ---- what is chosen
    def _product_changed(self):
        p = self.product()
        self._last_shot = None
        self.guess.setText("")
        self.video.mark("")
        self.prompt.setText(tr("teach_ready", name=p.name_fa) if p else tr("teach_choose"))
        self._show_progress()
        self.strip.clear()
        self._buttons()
        if p is None:
            return
        refs = self.pictures(p.code)[-self.STRIP:]

        def load():
            icons = [(r, cv2.imread(r.picture, cv2.IMREAD_REDUCED_COLOR_4)) for r in refs]
            self.win._post(lambda: self._show_strip(p.code, icons))
        threading.Thread(target=load, name="TeachStrip", daemon=True).start()

    def _show_strip(self, code: str, icons):
        p = None if self._closed else self.product()
        if p is None or p.code != code:
            return
        shown = {self.strip.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.strip.count())}
        for ref, img in icons:                               # oldest first, each put in front: newest first
            if img is not None and ref.sample_id not in shown and ref.sample_id not in self._rejected:
                self._add_icon(ref, img, len(shown))
        self._buttons()

    def _add_icon(self, ref: collection.SampleRef, img: np.ndarray, behind: int = 0):
        """Newest first; ``behind`` counts the ones taken since, which stay in front."""
        item = QListWidgetItem(QIcon(QPixmap.fromImage(np_to_qimage(img))), "")
        item.setData(Qt.ItemDataRole.UserRole, ref.sample_id)
        self.strip.insertItem(behind, item)

    def _show_progress(self):
        p = self.product()
        n = len(self.pictures(p.code)) if p else 0
        self.progress.setValue(min(n, self.GOAL))
        self.progress.setFormat("" if p is None or not self._loaded else
                                tr("teach_enough", n=n) if n >= self.GOAL else tr("teach_more", n=n, goal=self.GOAL))

    def _buttons(self):
        p = self.product()
        self.edit_btn.setEnabled(p is not None)
        self.shot_btn.setEnabled(p is not None)
        self.reject_btn.setEnabled(bool(self.strip.selectedItems()))

    # ---- taking pictures
    def _draw(self):
        fid, frame = self.win._camera_frame()
        if frame is not None and fid != self._fid:
            self._fid = fid
            self.video.set_frame(frame)

    def on_weight(self, reading: WeightReading, at: float):
        added = self.collector.add_weight(reading.weight_kg, bool(reading.stable), at=at)
        if added is None:
            if self._before is not None and self.collector.baseline is not None and \
                    self.collector.baseline.weight_kg < self._before.weight_kg + collection.MIN_ADDITION_KG:
                self._before = None                          # it was taken off again
                self.video.mark("")
            return
        self.collector.skip()                                # kept here, not waiting for a label
        self._before = added.before
        self._save(added)

    def take_shot(self):
        """One more picture of what is on the scale now, after it was turned or moved."""
        w = self.win.current_weight
        real = self.win.scale is not None and not self.win.scale.is_simulated
        if real and w is not None and w.weight_kg < float(self.win.settings.get("scale.min_weight_kg", 0.005)):
            self.prompt.setText(tr("teach_empty"))
            return
        now = time.time()
        frames = self.collector._pick_frames(now)
        if frames and self._last_shot is not None and suggest.diff_box(self._last_shot, frames[-1]) is None:
            # the same picture again teaches nothing, and would only look like progress
            self.prompt.setText(tr("teach_same"))
            return
        kg = w.weight_kg if w is not None else 0.0
        before = self._before or collection.Settled(0.0, now, [])
        self._save(collection.Addition(collection.new_sample_id(), before, collection.Settled(kg, now, frames)))

    def _save(self, add: collection.Addition):
        p = self.product()
        if p is None:
            self.prompt.setText(tr("teach_choose"))
            return
        if not add.after.frames:
            self.prompt.setText(tr("no_camera"))
            return
        self.collector.pending = add
        try:
            folder = self.collector.label(p)
        except Exception as exc:
            log.exception("saving a taught picture")
            msg_error(self, str(exc))
            return
        if self.win.uploader:
            self.win.uploader.nudge()
        last = add.after.frames[-1]
        self._last_shot = last
        ref = collection.sample_ref(folder)
        self.samples.append(ref)
        self._add_icon(ref, cv2.resize(last, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
        self._fill_list()
        self._show_progress()
        self.prompt.setText("\u2713 " + tr("teach_saved", name=p.name_fa))
        self.guess.setText("")
        self.video.mark("\u2713 " + p.name_fa,
                        suggest.diff_box(add.before.frames[-1] if add.before.frames else None, last), COL_SURE)
        self._learn(add, folder, p)

    def _learn(self, add: collection.Addition, folder: str, p: collection.Product):
        """What did the model make of it - and then let it learn it."""
        g = self.win.gallery
        if g is None:
            self.win._remember_sample(add, folder, p.code, taught=True)
            return

        def work():
            try:
                t0 = time.perf_counter()
                vec = g.embed_addition(add.before.frames, add.after.frames)
                cands = g.rank(vec, 3)
                ms = 1000 * (time.perf_counter() - t0)
            except Exception:
                log.exception("learning a taught picture")
                return
            self.win._post(lambda: self._learnt(add, folder, p, vec, cands, ms))
        threading.Thread(target=work, name="Teach", daemon=True).start()

    def _learnt(self, add, folder, p, vec, cands, ms):
        if add.sample_id in self._rejected:
            return
        self.win.bench.add(self.win._bench_make(benchmark.TEACH, add, p, cands, model_ms=round(ms)))
        add.vector = vec
        self.win._remember_sample(add, folder, p.code, taught=True)
        self.win._update_model_status()
        if cands:
            top, right = cands[0], cands[0].product_code == p.code
            log.info("taught %s: the model had said %s=%.3f", p.code, top.product_code, top.score)
            if not self._closed and self.product() is not None and self.product().code == p.code:
                self.guess.setText(tr("teach_knew" if right else "teach_guessed",
                                      name=self.win._product_name(top.product_code), pct=100 * top.score))
                self.guess.setStyleSheet(f"font-size:17px;color:{COL_SURE if right else COL_UNSURE}")

    def _reject_selected(self):
        items = self.strip.selectedItems()
        ref = next((s for s in self.samples if items and s.sample_id == items[0].data(Qt.ItemDataRole.UserRole)), None)
        if ref is None or not ask(self, tr("teach_reject_ask")):
            return
        try:
            collection.reject(ref.folder)
        except Exception as exc:
            log.exception("rejecting a sample")
            msg_error(self, str(exc))
            return
        self._rejected.add(ref.sample_id)
        self.samples.remove(ref)
        if self.win.gallery is not None:
            self.win.gallery.remove(ref.sample_id)
            self.win._update_model_status()
        self.strip.takeItem(self.strip.row(items[0]))
        self._fill_list()
        self._show_progress()
        self._buttons()


class MainWindow(QMainWindow):
    def __init__(self, settings: SettingsManager, video_override: str = ""):
        super().__init__()
        self.settings = settings
        self.video_override = video_override
        self.bus = Bus()
        self.setWindowTitle(tr("app_title"))
        self.resize(1400, 860)
        self.lines: List[InvoiceLine] = []
        self.bench = benchmark.Benchmark(os.path.join(os.path.dirname(os.path.abspath(settings.path)), "benchmark.csv"))
        self._bench_row = None               # the last item's row, written once it can no longer be corrected
        self._shown_at = 0.0                 # when its suggestions were on the screen
        self.current_weight: Optional[WeightReading] = None
        self.camera_thread: Optional[CameraThread] = None
        self.camera_result = None
        self.camera_ok = False
        self.support = None
        self.scale = None
        self.printer = self._make_printer(settings.section("printer"), settings.section("general"))
        self._last_frame_id = -1
        self._tick_at = self._smooth_since = self._worst_gap = 0.0
        self._scale_conflict = False
        self.scale_source = SOURCE_SIMULATE
        self._build_ui()
        self._wire_signals()
        self._shortcuts()
        QTimer.singleShot(50, self.start_hardware)
        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self._tick)
        self.ui_timer.start(33)
        self.heartbeat = QTimer(self)
        self.heartbeat.timeout.connect(session_heartbeat)
        self.heartbeat.start(30000)

    # ---------------------------------------------------------- UI build
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(10)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter)

        # ---- left: camera
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        head = QHBoxLayout()
        t = QLabel(tr("camera_panel"))
        t.setObjectName("title")
        head.addWidget(t)
        head.addStretch(1)
        self.cam_pill = QLabel(tr("no_camera"))
        self.cam_pill.setStyleSheet(PILL % PILL_NEUTRAL)
        head.addWidget(self.cam_pill)
        self.cam_retry_btn = QPushButton(tr("camera_retry"))
        self.cam_retry_btn.setVisible(False)
        self.cam_retry_btn.clicked.connect(self.retry_camera)
        head.addWidget(self.cam_retry_btn)
        ll.addLayout(head)
        self.video = VideoWidget()
        ll.addWidget(self.video, 1)
        # what was just put on the scale, and the buttons that confirm it
        self.collect_prompt = QLabel(tr("sell_idle"))
        self.collect_prompt.setObjectName("detected")
        self.collect_prompt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.collect_prompt.setWordWrap(True)
        self.collect_prompt.setMinimumWidth(60)
        ll.addWidget(self.collect_prompt)
        cand_row = QHBoxLayout()
        self.cand_btns = []
        for i in range(3):
            b = QPushButton("")
            b.setMinimumHeight(72)
            b.setStyleSheet("QPushButton{font-size:19px;font-weight:bold}")
            b.clicked.connect(lambda _=False, k=i: self._collect_pick_candidate(k))
            b.setVisible(False)
            cand_row.addWidget(b)
            self.cand_btns.append(b)
        ll.addLayout(cand_row)
        splitter.addWidget(left)

        # ---- right: invoice
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        head = QHBoxLayout()
        t = QLabel(tr("invoice_panel"))
        t.setObjectName("title")
        head.addWidget(t)
        head.addStretch(1)
        self.inv_no_lbl = QLabel("")
        self.inv_no_lbl.setStyleSheet("color:#9aa3b5")
        head.addWidget(self.inv_no_lbl)
        rl.addLayout(head)

        wbox = QFrame()
        wbox.setStyleSheet("QFrame{background:#1b1f27;border:1px solid #2c3340;border-radius:10px}")
        wl = QGridLayout(wbox)
        self.weight_lbl = QLabel("0.000")
        self.weight_lbl.setObjectName("weight")
        self.weight_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        unit = QLabel(tr("kg"))
        unit.setStyleSheet("font-size:20px;color:#9aa3b5")
        self.scale_pill = QLabel("")
        self.scale_pill.setStyleSheet(PILL % PILL_NEUTRAL)
        self.scale_pill.setWordWrap(True)
        wl.addWidget(self.weight_lbl, 0, 0, 1, 2)
        wl.addWidget(unit, 0, 2)
        wl.addWidget(self.scale_pill, 1, 0, 1, 3, Qt.AlignmentFlag.AlignCenter)
        self.sim_box = QWidget()
        sl = QVBoxLayout(self.sim_box)
        sl.setContentsMargins(0, 0, 0, 0)
        srow = QHBoxLayout()
        srow.addWidget(QLabel(tr("simulated_weight")))
        self.sim_slider = QSlider(Qt.Orientation.Horizontal)
        self.sim_slider.setRange(0, 4000)          # 0 .. 20.000 kg in 5 g steps
        self.sim_spin = QDoubleSpinBox()
        self.sim_spin.setRange(0, 20)
        self.sim_spin.setDecimals(3)
        self.sim_spin.setSingleStep(0.005)
        srow.addWidget(self.sim_slider, 1)
        srow.addWidget(self.sim_spin)
        sl.addLayout(srow)
        # one click out of "a port is configured but simulation is on", which is
        # the state that makes the app look like the scale is dead
        self.use_real_btn = QPushButton(tr("use_real_scale", port=""))
        self.use_real_btn.setObjectName("primary")
        self.use_real_btn.setVisible(False)
        self.use_real_btn.clicked.connect(self._switch_to_real_scale)
        sl.addWidget(self.use_real_btn)
        # when no port is configured at all there is nothing to switch to, so
        # offer the search itself rather than sending the operator hunting
        # through the settings tabs for it
        self.find_scale_btn = QPushButton(tr("find_scale"))
        self.find_scale_btn.setVisible(False)
        self.find_scale_btn.clicked.connect(self.find_scale_now)
        sl.addWidget(self.find_scale_btn)
        wl.addWidget(self.sim_box, 2, 0, 1, 3)
        # tray vs invoice: the line that makes a missed or extra item obvious
        self.recon_lbl = QLabel("")
        self.recon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.recon_lbl.setStyleSheet("color:#9aa3b5;font-size:14px")
        wl.addWidget(self.recon_lbl, 3, 0, 1, 3)
        rl.addWidget(wbox)

        self._build_collection_panel(rl)

        self.banner_lbl = QLabel("")
        self.banner_lbl.setObjectName("banner")
        self.banner_lbl.setWordWrap(True)
        self.banner_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.banner_lbl.setVisible(False)
        rl.addWidget(self.banner_lbl)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels([tr("col_item"), tr("col_weight"), tr("col_price"), tr("col_total"), ""])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for c in (1, 2, 3):
            hh.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        hh.setMinimumSectionSize(40)
        self.table.setColumnWidth(4, 52)
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setDefaultSectionSize(44)
        self.table.setMinimumHeight(120)
        rl.addWidget(self.table, 3)

        tot = QHBoxLayout()
        tl = QLabel(tr("grand_total"))
        tl.setStyleSheet("font-size:20px;color:#9aa3b5")
        self.total_lbl = QLabel("0")
        self.total_lbl.setObjectName("total")
        self.total_lbl.setMinimumWidth(60)
        self.total_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        tot.addWidget(tl)
        tot.addStretch(1)
        tot.addWidget(self.total_lbl)
        rl.addLayout(tot)

        actions = QHBoxLayout()
        self.del_btn = QPushButton(tr("delete_row"))
        self.clear_btn = QPushButton(tr("clear_invoice"))
        self.clear_btn.setObjectName("danger")
        self.checkout_btn = QPushButton(tr("checkout").replace("&", "&&"))
        self.checkout_btn.setObjectName("success")
        self.settings_btn = QPushButton(tr("settings"))
        for b in (self.del_btn, self.clear_btn, self.settings_btn):
            b.setMinimumHeight(48)
            b.setMinimumWidth(60)
        self.checkout_btn.setMinimumHeight(56)
        self.checkout_btn.setMinimumWidth(100)
        actions.addWidget(self.del_btn)
        actions.addWidget(self.clear_btn)
        actions.addWidget(self.checkout_btn, 2)
        actions.addWidget(self.settings_btn)
        rl.addLayout(actions)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 4)
        splitter.setSizes([780, 620])
        splitter.setChildrenCollapsible(False)
        left.setMinimumWidth(340)
        right.setMinimumWidth(360)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status_ai = QLabel("")
        self.status_printer = QLabel("")
        for w in (self.status_ai, self.status_printer):
            self.status.addPermanentWidget(w)
        self._update_total()
        self.inv_no_lbl.setText(f"{tr('invoice_no')} #{self._peek_invoice_number():06d}")

    def _wire_signals(self):
        self.bus.weight.connect(self.on_weight)
        self.bus.camera_ready.connect(self.on_camera_ready)
        self.bus.camera_found.connect(self.on_camera_found)
        self.bus.scale_found.connect(self.on_scale_found)
        self.bus.run_on_ui.connect(lambda fn: fn())
        self.bus.toast.connect(self.on_toast)
        self.bus.print_done.connect(self.on_print_done)
        self.del_btn.clicked.connect(self.delete_selected)
        self.clear_btn.clicked.connect(self.clear_invoice)
        self.checkout_btn.clicked.connect(self.checkout)
        self.settings_btn.clicked.connect(self.open_settings)
        self.sim_slider.valueChanged.connect(lambda v: self.sim_spin.setValue(v / 200.0))
        self.sim_spin.valueChanged.connect(self._on_sim_spin)

    def _shortcuts(self):
        # Enter confirms the first suggestion (or the product selected in the list)
        QShortcut(QKeySequence(Qt.Key.Key_Return), self, activated=self._collect_confirm)
        QShortcut(QKeySequence(Qt.Key.Key_Enter), self, activated=self._collect_confirm)
        QShortcut(QKeySequence(Qt.Key.Key_Delete), self, activated=self.delete_selected)
        QShortcut(QKeySequence("F5"), self, activated=self.checkout)
        QShortcut(QKeySequence("F7"), self, activated=self.open_teaching)
        QShortcut(QKeySequence("F10"), self, activated=self.open_settings)

    # ------------------------------------------------------- hardware
    def _make_printer(self, cfg: dict, general: dict) -> ReceiptPrinter:
        return ReceiptPrinter(cfg, general, receipt_labels())

    def start_hardware(self):
        self.start_camera()
        self.start_scale()
        self.status_printer.setText(f"{tr('tab_printer')}: {self.settings.get('printer.interface')}")
        self.start_support()
        self.start_collection()

    # -------------------------------------------------------- remote support
    def start_support(self):
        """Start the outbound support channel, if the owner configured one."""
        self.stop_support()
        self.support = RemoteSupport(self.settings, self.support_snapshot, self.support_action)
        # the camera and the model are still coming up; a snapshot now would
        # describe a till that has not finished starting. Ninety seconds is
        # past a slow model load, and camera/model readiness cuts it short.
        if self.support.start(first_delay=90.0):
            self.status.showMessage(tr("support_on", url=self.support.url), 8000)

    def stop_support(self):
        support = getattr(self, "support", None)
        if support:
            support.stop()
        self.support = None

    def support_snapshot(self) -> dict:
        """Everything a remote helper needs to see, in one JSON-safe dict.

        Called from the support thread, so it only reads: the one thing it asks
        the UI thread for is the window picture, and only on request.
        """
        sc = self.settings.section("scale")
        cam_res = self.camera_result
        reading = self.current_weight
        c, g = self.collector, self.gallery
        snap = {
            "at": dt.datetime.now().isoformat(timespec="seconds"),
            "build": build_id(),
            "camera": {
                "ok": self.camera_ok,
                "backend": getattr(cam_res, "backend", None),
                "description": getattr(cam_res, "description", ""),
                "notes": list(getattr(cam_res, "notes", []) or []),
                "attempts": list(getattr(getattr(cam_res, "source", None), "attempts", []) or []),
                "settings": self.settings.section("camera"),
            },
            "scale": {
                "source": self.scale_source,
                "port": sc.get("port", ""),
                "conflict": bool(getattr(self, "_scale_conflict", False)),
                "health": self.scale.health() if self.scale else None,
                "weight_kg": None if reading is None else round(reading.weight_kg, 4),
                "stable": None if reading is None else bool(reading.stable),
                "pill": self.scale_pill.text(),
            },
            "screen": {
                "banner": self.banner_lbl.text(),
                "prompt": self.collect_prompt.text(),
                "suggestions": [b.text().replace("\n", " ") for b in self.cand_btns if b.isVisible()],
            },
            "invoice": {
                "lines": len(self.lines),
                "invoiced_kg": round(self.invoiced_weight(), 4),
                "tray_kg": None if self.tray_weight() is None else round(self.tray_weight(), 4),
                "difference_kg": None if self.weight_difference() is None else round(self.weight_difference(), 4),
            },
            "suggest": {
                "model_loaded": self._dino is not None,
                "model_error": self._model_error,
                "products": len(self.collect_products),
                "samples": len(g.ids) if g is not None else None,
                "classifier": bool(g is not None and g.clf is not None),
                "pending": c.pending is not None if c is not None else None,
                "saved": c.saved if c is not None else 0,
                "skipped": c.discarded if c is not None else 0,
                "last_ms": self._suggest_ms,
            },
        }
        if self.settings.get("support.send_frames", True):
            _fid, frame = self._camera_frame()
            snap["frame_jpeg_b64"] = encode_frame(frame)
        if self.settings.get("support.send_log", True):
            snap["log_tail"] = log_tail(data_path("aipos.log"), 200)
        return snap

    def support_action(self, name: str, args: dict) -> dict:
        """Run one of the actions in remote_support.ACTIONS. Nothing else.

        Slow work (a self-test loads a second copy of the model, a camera sweep
        takes seconds per device) stays on the support thread; only the few
        steps that touch Qt are handed to the UI thread.
        """
        if name == "ping":
            return {"pong": True, "version": APP_VERSION}
        if name == "snapshot":
            return {"snapshot": self.support_snapshot()}
        if name == "logs":
            return {"log": log_tail(data_path("aipos.log"), int(args.get("lines", 1000)))}
        if name == "selftest":
            run_selftest(self.settings)
            return {"report": log_tail(data_path("selftest_report.txt"), 400)}
        if name == "find_camera":
            found = find_camera()
            if found["found"] and args.get("apply", True):
                self._on_ui(lambda: (self.settings.set("camera.device_index", int(found["index"])),
                                     self.settings.set("camera.backend", "opencv"),
                                     self.settings.save(), self.start_camera()))
            return found
        if name == "find_scale":
            found = find_scale()
            if found.get("found") and args.get("apply", True):
                self._on_ui(lambda: self.on_scale_found(found))
            return {"found": found.get("found"), "report": found.get("report", "")[-4000:],
                    "best": (found.get("best") or {}).get("label")}
        if name == "restart_camera":
            self._on_ui(self.start_camera)
            return {"restarted": True}
        if name == "restart_scale":
            self._on_ui(self.start_scale)
            return {"restarted": True, "source": self.scale_source}
        if name == "diagnostics":
            path = diagnostics.default_path(app_dir())
            _fid, frame = self._camera_frame()
            wanted = args.get("minidumps")
            diagnostics.collect(path, frame, self.settings, note="collected remotely",
                                lines=self._suggest_report(),
                                minidumps=[str(n) for n in wanted] if isinstance(wanted, list) else None,
                                lean=bool(args.get("lean", False)))
            with open(path, "rb") as fh:
                blob = fh.read()
            return {"filename": os.path.basename(path), "bytes": len(blob),
                    "zip_b64": base64.b64encode(blob).decode("ascii")}
        if name == "get_setting":
            return {"key": args.get("key"), "value": self.settings.get(str(args.get("key", "")))}
        if name == "set_setting":
            key, value = str(args.get("key", "")), args.get("value")
            # only keys that already exist: no inventing new ones remotely
            if self.settings.get(key, _MISSING) is _MISSING:
                raise ValueError(f"no such setting: {key!r}")
            self._on_ui(lambda: (self.settings.set(key, value), self.settings.save()))
            live = self._on_ui(lambda: self._apply_setting_live(key))
            return {"key": key, "value": self.settings.get(key), "applied_live": live,
                    "note": "in effect now" if live else "saved; takes effect after a restart"}
        if name == "screenshot":
            return {"png_b64": self._on_ui(self._grab_window_png)}
        if name == "update":
            return self._update_from_git(restart=bool(args.get("restart", False)))
        raise ValueError(f"unsupported action: {name!r}")

    def _update_from_git(self, restart: bool = False) -> dict:
        """Fast-forward this checkout, refuse anything that will not compile.

        A till that does not come back up cannot be fixed from here, so the
        new code is compiled before it is allowed to run and the checkout is
        reset if it does not. That covers a bad merge or a half-pushed change;
        it cannot cover code that compiles and then misbehaves, and nothing
        short of a second machine could.
        """
        folder = os.path.dirname(os.path.abspath(__file__))
        if not os.path.isdir(os.path.join(folder, ".git")):
            raise RuntimeError(f"{folder} is not a git checkout, so there is nothing to pull")

        def git(*argv, timeout=120):
            done = subprocess.run(("git",) + argv, cwd=folder, capture_output=True, text=True,
                                  timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return done.returncode, (done.stdout + done.stderr).strip()

        _rc, before = git("rev-parse", "HEAD")
        rc, output = git("pull", "--ff-only")
        if rc != 0 and "ORIG_HEAD" in output and ("reference broken" in output or "cannot lock ref" in output):
            # a pointer git rewrites on every pull: worthless, and in the way
            stale = os.path.join(folder, ".git", "ORIG_HEAD")
            try:
                os.remove(stale)
                log.warning("removed a broken %s and retrying the pull", stale)
                rc, retry = git("pull", "--ff-only")
                output = output + "\n-- removed a broken ORIG_HEAD and retried --\n" + retry
            except OSError as exc:
                output = output + f"\n-- could not remove {stale}: {exc} --"
        _rc, after = git("rev-parse", "HEAD")
        result = {"before": before[:10], "after": after[:10], "pull": output[-1500:],
                  "changed": before != after}
        if rc != 0:
            # --ff-only refuses a diverged or dirty checkout rather than guessing
            result["ok"] = False
            result["error"] = "git pull failed; the checkout was left alone"
            return result

        bad = self._files_that_do_not_compile(folder)
        if bad:
            git("reset", "--hard", before)
            result.update(ok=False, rolled_back_to=before[:10], does_not_compile=bad,
                          error="the new code does not compile, so it was rolled back")
            log.error("update rolled back: %s", bad)
            return result

        result["ok"] = True
        result["restarting"] = bool(restart and before != after)
        if result["restarting"]:
            log.warning("restarting into %s on request", after[:10])
            QTimer.singleShot(1500, self._relaunch)
        return result

    @staticmethod
    def _files_that_do_not_compile(folder: str) -> List[str]:
        """Which .py files in ``folder`` will not even parse.

        compile() on the source rather than py_compile: writing byte-code needs
        somewhere to put it, and py_compile(cfile=os.devnull) fails outright on
        Windows - which would have marked every file broken and rolled back
        every update, the exact opposite of the intent.
        """
        bad = []
        for name in sorted(os.listdir(folder)):
            if not name.endswith(".py"):
                continue
            path = os.path.join(folder, name)
            try:
                with open(path, "rb") as fh:
                    compile(fh.read(), path, "exec")
            except Exception as exc:
                bad.append(f"{name}: {exc}")
        return bad

    def _relaunch(self):
        """Start a fresh copy of ourselves and close this one."""
        try:
            argv = [sys.executable] + ([] if is_frozen() else [os.path.abspath(__file__)]) + sys.argv[1:]
            subprocess.Popen(argv, cwd=os.path.dirname(os.path.abspath(__file__)),
                             creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
        except Exception:
            log.exception("could not relaunch after update")
            return
        self.close()

    def _apply_setting_live(self, key: str) -> bool:
        """Push one changed setting into the running app, where that is possible.

        Mirrors what saving the Settings dialog does. Returns False for keys
        that only take effect on a restart, so the caller can say so instead
        of implying the change is already live.
        """
        if key.startswith("collection."):
            self.start_collection()
            return True
        if key.startswith("pos.") or key.startswith("support."):
            # read fresh from settings every time they are used
            return True
        return False

    def _grab_window_png(self) -> str:
        buf = QBuffer()
        buf.open(QBuffer.OpenModeFlag.WriteOnly)
        self.grab().save(buf, "PNG")
        return base64.b64encode(bytes(buf.data())).decode("ascii")

    def _on_ui(self, fn, timeout: float = 90.0):
        """Run ``fn`` on the UI thread and wait for its result.

        Called from the UI thread it runs straight away: posting to the event
        loop and then blocking that same loop waiting for the answer is a
        deadlock, and it is an easy one to walk into from a test or a menu.
        """
        if QThread.currentThread() is self.thread():
            return fn()
        box: dict = {}
        done = threading.Event()

        def wrapper():
            try:
                box["value"] = fn()
            except Exception as exc:
                box["error"] = exc
            finally:
                done.set()

        # NOT QTimer.singleShot: a timer started from a worker thread is
        # silently ignored by Qt, so the wait below always timed out. A queued
        # signal is the supported way to hop threads.
        self.bus.run_on_ui.emit(wrapper)
        if not done.wait(timeout):
            raise TimeoutError("the application did not answer in time")
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def start_camera(self):
        if self.camera_thread:
            self.camera_thread.stop()
            self.camera_thread = None
        cam = self.settings.section("camera")

        def work():
            res = open_camera(cam["backend"], int(cam["device_index"]), int(cam["width"]), int(cam["height"]),
                              cam.get("sdk_dll", "RTKCamSDK.dll"), self.video_override or cam.get("video_file", ""),
                              lock_exposure=bool(cam.get("lock_exposure", False)),
                              exposure=cam.get("exposure"))
            self.bus.camera_ready.emit(res)

        threading.Thread(target=work, name="CameraOpener", daemon=True).start()

    def on_camera_ready(self, res):
        """Adopt whatever camera we got - including none at all.

        Without a camera nothing can be suggested, but the till still sells:
        the cashier picks the pastry from the list.
        """
        self.camera_result = res
        self.camera_ok = res.backend != "none"
        cam = self.settings.section("camera")
        self.camera_thread = CameraThread(res.source, float(cam.get("fps_limit", 15)), bool(cam.get("mirror")), int(cam.get("rotate", 0)))
        self.camera_thread.start()
        self.cam_pill.setText(f"{tr('camera_backend')}: {res.backend.upper()}" if self.camera_ok else tr("no_camera"))
        self.cam_pill.setStyleSheet(PILL % (PILL_NEUTRAL if self.camera_ok else PILL_BAD))
        self.cam_pill.setToolTip(res.description + ("\n" + "\n".join(res.notes) if res.notes else ""))
        self.video.caption = res.description
        self.cam_retry_btn.setVisible(not self.camera_ok)
        self.banner_lbl.setText("" if self.camera_ok else tr("camera_dead"))
        self.banner_lbl.setVisible(not self.camera_ok)
        for n in res.notes:
            log.info("camera note: %s", n)
        if cam.get("backend") in ("auto", "rtk") and res.backend == "opencv" and any("32-bit" in n for n in res.notes):
            self.status.showMessage(tr("rtk_fallback_status"), 10000)
        self._support_push()

    def _support_push(self):
        """Report now rather than at the next tick: something worth seeing changed."""
        if self.support:
            self.support.send_now()

    def retry_camera(self):
        """Look for a camera again, trying every device index this time."""
        self.cam_retry_btn.setEnabled(False)
        self.cam_pill.setText(tr("find_camera_running"))
        self.status.showMessage(tr("find_camera_running"))

        def work():
            res = find_camera()
            if res.get("found"):
                self.settings.set("camera.device_index", int(res["index"]))
                self.settings.set("camera.backend", "opencv")
                self.settings.save()
            self.bus.camera_found.emit(res)

        threading.Thread(target=work, name="CameraFinder", daemon=True).start()

    def on_camera_found(self, res):
        self.cam_retry_btn.setEnabled(True)
        log.info("find_camera:\n%s", res.get("report", ""))
        if res.get("found"):
            self.status.showMessage(tr("find_camera_found", description=res["description"]), 8000)
            self.start_camera()
        else:
            self.cam_pill.setText(tr("no_camera"))
            msg_error(self, tr("find_camera_none") + "\n\n" + res.get("report", ""))

    def find_scale_now(self):
        """Search every port and USB device, then just use what answered."""
        self.find_scale_btn.setEnabled(False)
        self.scale_pill.setText(tr("find_scale_running"))
        self.scale_pill.setStyleSheet(PILL % PILL_NEUTRAL)

        def work():
            try:
                res = find_scale()
            except Exception as exc:
                log.exception("find_scale failed")
                res = {"found": False, "report": str(exc)}
            self.bus.scale_found.emit(res)

        threading.Thread(target=work, name="ScaleFinder", daemon=True).start()

    def on_scale_found(self, res):
        self.find_scale_btn.setEnabled(True)
        log.info("find_scale:\n%s", res.get("report", ""))
        if res.get("found"):
            for key, value in ((res.get("best") or {}).get("config") or {}).items():
                self.settings.set(f"scale.{key}", value)
            self.settings.set("scale.enabled", True)
            self.settings.save()
            self.start_scale()
            self.status.showMessage(tr("find_scale_found", label=res["best"]["label"]), 8000)
        else:
            self.start_scale()
            msg_error(self, tr("find_scale_none") + "\n\n" + str(res.get("report", ""))[-1500:])

    def _camera_frame(self):
        th = self.camera_thread
        return th.get_latest() if th else (0, None)

    def stop_scale(self):
        if self.scale:
            try:
                self.scale.stop()
            except Exception:
                pass
            self.scale = None

    def start_scale(self):
        """Build the scale object the settings describe, and never do it silently.

        The single most confusing state is "a COM port is configured but
        simulation is still on": the settings dialog tests the port and reports
        success, while the main screen shows a simulated zero.  It is now amber,
        spelled out, and one click away from being fixed.
        """
        self.stop_scale()
        sc = self.settings.section("scale")
        port = (sc.get("port") or "").strip()
        source, _reason = resolve_source(sc)
        self.scale_source = source
        # the one state that looks exactly like a dead scale: a port is set
        # but simulation was left on, so Settings tests the port and the main
        # screen shows a fake zero
        self._scale_conflict = (source == SOURCE_SIMULATE and bool(port) and bool(sc.get("enabled", True))
                                and str(sc.get("source") or "simulate") in ("simulate", ""))
        self.scale = make_scale(sc)
        if source == SOURCE_SIMULATE:
            self.sim_box.setVisible(True)
            self.use_real_btn.setVisible(self._scale_conflict)
            self.use_real_btn.setText(tr("use_real_scale", port=port))
            self.find_scale_btn.setVisible(not port)
            note = f" ({port}: {tr('scale_sim_overrides_port')})" if self._scale_conflict else ""
            self.scale_pill.setText(f"{tr('scale_status')}: {tr('scale_simulated')}{note}")
            self.scale_pill.setStyleSheet(PILL % (PILL_WARN if self._scale_conflict else PILL_NEUTRAL))
        else:
            self.sim_box.setVisible(False)
            self.use_real_btn.setVisible(False)
            self.scale_pill.setText(f"{tr('scale_status')}: {tr('scale_connecting')} "
                                    + tr("scale_via", source=tr(f"source_{source}")))
        self.scale_pill.setToolTip(scale_mode_reason(self.settings))
        self.scale.subscribe(lambda r: self.bus.weight.emit(r))
        self.scale.start()
        if self.scale.is_simulated:
            self.scale.set_weight(self.sim_spin.value())

    def _switch_to_real_scale(self):
        self.settings.set("scale.simulate", False)
        self.settings.set("scale.source", SOURCE_AUTO)
        self.settings.save()
        self.start_scale()

    def _on_sim_spin(self, value: float):
        self.sim_slider.blockSignals(True)
        self.sim_slider.setValue(int(round(value * 200)))
        self.sim_slider.blockSignals(False)
        if self.scale is not None and self.scale.is_simulated:
            self.scale.set_weight(value)

    # ----------------------------------------------------------- events
    def _watch_smoothness(self):
        """Log it when the picture is not smooth, and whether the camera or this window is why."""
        now = time.perf_counter()
        if self._tick_at:
            self._worst_gap = max(self._worst_gap, now - self._tick_at)
        self._tick_at = now
        if now - self._smooth_since < 60:
            return
        if self._smooth_since:
            fps = getattr(self.camera_thread, "fps", 0.0) if self.camera_ok else None
            if self._worst_gap > 0.5 or (fps is not None and fps < 10):
                log.warning("picture not smooth in the last minute: the window stood still for up to %.0f ms, "
                            "camera %s", 1000 * self._worst_gap, "off" if fps is None else f"{fps:.0f} fps")
        self._smooth_since, self._worst_gap = now, 0.0

    def _tick(self):
        self._watch_smoothness()
        fid, frame = self._camera_frame()
        if frame is not None and fid != self._last_frame_id:
            self._last_frame_id = fid
            self.video.set_frame(frame)
        if self.scale is not None and not self.scale.is_simulated:
            self._update_scale_status()

    def _update_scale_status(self):
        h = self.scale.health()
        hold = float(self.settings.get("scale.hold_last_s", 5.0))
        reading = self.scale.latest()
        fresh = reading is not None and reading.age <= hold
        if h["status"] == "error":
            state, colour = f"{tr('scale_disconnected')}: {h.get('error', '')}", PILL_BAD
        elif h["status"] == "connecting":
            state, colour = tr("scale_connecting"), PILL_NEUTRAL
        elif fresh:
            state = tr("scale_connected") + ("" if reading.stable else f" - {tr('scale_unstable')}")
            colour = PILL_OK if reading.stable else PILL_WARN
        elif h.get("bytes", 0) == 0:
            state, colour = tr("scale_no_data"), PILL_WARN
        elif h.get("readings", 0) > 0:
            # bytes arrived and parsed, they are just old: never blame the data
            state, colour = tr("scale_stale_data"), PILL_WARN
        else:
            state, colour = tr("scale_bad_data"), PILL_WARN
        self.scale_pill.setText(f"{tr('scale_status')}: {state}")
        self.scale_pill.setStyleSheet(PILL % colour)
        self.scale_pill.setToolTip(scale_mode_reason(self.settings))
        if reading is None or reading.age > hold:
            self.weight_lbl.setText("—")
            self.weight_lbl.setStyleSheet(WEIGHT_STALE)
            self.current_weight = None
        elif reading.age > 2.0:
            self.weight_lbl.setStyleSheet(WEIGHT_STALE)

    # ------------------------------------------------------------- the sale
    def _build_collection_panel(self, layout):
        """The product list: for picking by hand what the model did not name."""
        self.collect_box = QFrame()
        self.collect_box.setStyleSheet("QFrame{background:#1b1f27;border:1px solid #2c3340;border-radius:10px}")
        cl = QVBoxLayout(self.collect_box)
        self.collect_search = QLineEdit()
        self.collect_search.setPlaceholderText(tr("collect_search"))
        self.collect_search.textChanged.connect(self._filter_collection_products)
        self.collect_list = QListWidget()
        self.collect_list.setMinimumHeight(84)
        self.collect_list.itemDoubleClicked.connect(lambda _i: self._collect_save())
        row = QHBoxLayout()
        self.collect_save_btn = QPushButton(tr("sell_pick"))
        self.collect_save_btn.setObjectName("primary")
        self.collect_save_btn.setMinimumHeight(48)
        self.collect_save_btn.clicked.connect(self._collect_save)
        self.collect_skip_btn = QPushButton(tr("collect_skip"))
        self.collect_skip_btn.setMinimumHeight(48)
        self.collect_skip_btn.clicked.connect(self._collect_skip)
        row.addWidget(self.collect_save_btn, 2)
        row.addWidget(self.collect_skip_btn, 1)
        self.collect_status = QLabel("")
        self.collect_status.setStyleSheet("color:#9aa3b5;font-size:13px")
        top = QHBoxLayout()
        top.addWidget(self.collect_search, 1)
        self.teach_btn = QPushButton(tr("teach_open"))
        self.teach_btn.clicked.connect(self.open_teaching)
        top.addWidget(self.teach_btn)
        cl.addLayout(top)
        cl.addWidget(self.collect_list, 1)
        cl.addLayout(row)
        cl.addWidget(self.collect_status)
        layout.addWidget(self.collect_box, 3)
        self.collector = None
        self.uploader = None
        self.collect_products = []
        self.collect_root = ""
        self.gallery = None              # suggest.Gallery once the model and samples are loaded
        self._dino = None                # dino_engine.DinoExtractor, loaded on first use
        self._model_error = ""           # why there are no suggestions, if the model could not be loaded
        self._suggest_ms = None          # how long the last suggestion took
        self._gallery_lock = threading.Lock()
        self._unlearnt = []              # (folder) samples saved before the gallery was ready
        self.teaching = None             # the TeachDialog while it is open: weights and frames go there
        self._gallery_for = None         # the collector a gallery was built (or is being built) for
        self._cands = []                 # suggestions for the item on the scale: [suggest.Candidate]
        self._cands_for = None           # the sample id they belong to
        self._shown = 0                  # how many of them are offered as buttons
        self._box = None                 # where in the picture the new item is
        self._last_pick = None           # dict: the last confirmed addition, still correctable
        self.collect_timer = QTimer(self)
        self.collect_timer.timeout.connect(self._collect_tick)

    def start_collection(self):
        """(Re)start the sale: the product list, the sample folder, the model."""
        self.collect_timer.stop()
        if self.uploader:
            self.uploader.stop()
        self.collector = self.uploader = None
        cs = self.settings.section("collection")
        path = products_path(self.settings)
        try:
            self.collect_products = collection.load_products(path)
        except Exception as exc:
            log.exception("product list")
            msg_error(self, f"{path}: {exc}")
            return
        root = samples_root(self.settings)
        till = socket.gethostname()
        self.collect_root = root
        self._bench_flush()
        self.gallery, self._cands, self._cands_for, self._last_pick = None, [], None, None
        self._show_candidates()
        self.collector = collection.Collector(root, till, self._collection_meta)
        if cs.get("upload", True):
            poster = RemoteSupport(self.settings, lambda: {}, lambda n, a: {})
            self.uploader = collection.Uploader(root, till, poster._post)
            self.uploader.start()
        self._filter_collection_products("")
        self._collect_refresh()
        self.collect_timer.start(150)
        log.info("sale on: %d products from %s, samples in %s", len(self.collect_products), path, root)
        self._build_gallery()

    def _collection_meta(self) -> dict:
        cam = self.camera_result
        return {"build": build_id(),
                "camera": {"description": getattr(cam, "description", ""),
                           "notes": list(getattr(cam, "notes", []) or []),
                           "lock_exposure": bool(self.settings.get("camera.lock_exposure", False))}}

    def _filter_collection_products(self, text: str):
        text = (text or "").strip().lower()
        self.collect_list.clear()
        for p in self.collect_products:
            label = f"{p.code}  {p.name_fa}"
            if not text or text in label.lower() or text in p.name_en.lower():
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, p.code)
                self.collect_list.addItem(item)

    def collect_products_match(self, text: str) -> bool:
        """Whether a search finds anything in the product list."""
        text = (text or "").strip().lower()
        return any(text in f"{p.code}  {p.name_fa}  {p.name_en}".lower() for p in self.collect_products)

    def reload_products(self):
        self.collect_products = collection.load_products(products_path(self.settings))
        self._filter_collection_products(self.collect_search.text())

    # ---- introducing and teaching a pastry
    def open_teaching(self):
        if self.collector is None or self.teaching is not None:
            return
        if self.lines:
            msg_info(self, tr("teach_invoice_open"))         # what is on the scale belongs to that order
            return
        self._sale_restart()
        self.teaching = TeachDialog(self)
        self.teaching.finished.connect(self._teaching_done)
        self.teaching.open()

    def _teaching_done(self, _result=0):
        dlg, self.teaching = self.teaching, None
        self._sale_restart()                                 # what is still on the scale is not a sale
        if dlg is not None:
            dlg.deleteLater()

    def _sale_restart(self):
        self._bench_flush()
        self.collector.restart()
        self._cands, self._cands_for, self._last_pick = [], None, None
        self._show_candidates()
        self.video.mark("")
        self.collect_prompt.setText(tr("sell_idle"))
        self._collect_refresh()

    def _product_name(self, code: str) -> str:
        return next((p.name_fa for p in self.collect_products if p.code == code), code)

    def _collect_tick(self):
        if self.collector is None:
            return
        _fid, frame = self._camera_frame()
        if frame is not None and self.camera_ok:
            (self.teaching or self).collector.add_frame(frame.copy())

    def _collect_weight(self, reading):
        c = self.collector
        if c is None:
            return
        # when the scale read it, not when this busy UI thread got round to it
        at = getattr(reading, "timestamp", None)
        if at is None or abs(time.time() - at) > 2.0:
            at = time.time()
        if self.teaching is not None:
            self.teaching.on_weight(reading, at)
            return
        added = c.add_weight(reading.weight_kg, bool(reading.stable), at=at)
        if added is not None:
            self.collect_search.clear()
            self.collect_list.setFocus()
            self._bench_flush()
            self._last_pick = None       # a newer item is on the scale: the last one is final
            self._cands, self._cands_for = [], None
            self._show_candidates()
            self._box = suggest.diff_box(added.before.frames[-1] if added.before.frames else None,
                                         added.after.frames[-1] if added.after.frames else None)
            self.video.mark("?" if added.after.frames else "", self._box, COL_WAIT)   # no camera: nothing to name
            self._suggest_for(added)
        elif c.pending is None and reading.weight_kg < float(self.settings.get("scale.min_weight_kg", 0.005)):
            self.video.mark("")          # the order was taken off the scale
        self._collect_refresh()

    def _collect_refresh(self):
        c = self.collector
        if c is None:
            return
        if c.pending is not None:
            grams = 1000 * c.pending.added_kg
            if self._cands_for == c.pending.sample_id or not self._suggesting():
                self.collect_prompt.setText(tr("sell_pending", grams=grams))
            else:
                self.collect_prompt.setText(tr("sell_thinking", grams=grams))
        elif not self.collect_prompt.text().startswith("\u2713"):
            self.collect_prompt.setText(tr("sell_idle"))
        on = c.pending is not None
        self.collect_save_btn.setEnabled(on or self._last_pick is not None)
        self.collect_skip_btn.setEnabled(on)
        queued = self.uploader.queued if self.uploader else 0
        self.collect_status.setText(tr("collect_status", saved=c.saved, sent=self.uploader.sent if self.uploader else 0,
                                       queued=queued, skipped=c.discarded))

    def _collect_save(self):
        item = self.collect_list.currentItem()
        if item is not None:
            self._collect_pick(item.data(Qt.ItemDataRole.UserRole))

    def _collect_confirm(self):
        """Enter: take the first suggestion, or failing that the product selected in the list."""
        c = self.collector
        if c is not None and c.pending is not None and self._cands and self._cands_for == c.pending.sample_id:
            self._collect_pick(self._cands[0].product_code)
        else:
            self._collect_save()

    # ---- suggestions
    def _suggesting(self) -> bool:
        return bool(self.settings.get("collection.suggest", True)) and self.gallery is not None

    def _load_dino(self):
        """The DINOv2 extractor, loaded once (a few seconds); None when it cannot be loaded."""
        if self._dino is None and not self._model_error:
            try:
                import dino_engine
                self._dino = dino_engine.DinoExtractor(dino_weights_path(self.settings),
                                                       int(self.settings.get("ai.num_threads", 1)))
            except Exception as exc:
                log.exception("DINOv2 could not be loaded: no suggestions, products are picked from the list")
                self._model_error = str(exc) or type(exc).__name__
        return self._dino

    def _build_gallery(self):
        """Load the model and every labelled sample (cached after the first time), off the UI thread."""
        if self.collector is None or not self.settings.get("collection.suggest", True):
            self.status_ai.setText("")
            return
        cs = self.settings.section("collection")
        root, gen = self.collect_root, self.collector
        self.status_ai.setText(tr("loading_model"))

        def work():
            with self._gallery_lock:
                if self._gallery_for is gen:
                    return                                   # already built / being built for this session
                self._gallery_for = gen
                dx = self._load_dino()
            if dx is None:
                self._post(lambda: (self.status_ai.setText(tr("model_failed")),
                                    self.status.showMessage(f"{tr('model_failed')}: {self._model_error}", 15000),
                                    self._collect_refresh()))
                return
            whole, frames = bool(cs.get("whole", True)), int(cs.get("frames", 1))
            # the vector depends on all three, so a change of any never reuses an old cache
            g = suggest.Gallery(dx.embed, dx.embed_batch, cache_name=f"gallery_{dx.backbone_id}_w{int(whole)}_f{frames}.npy",
                                whole=whole, frames=frames, classifier=bool(cs.get("classifier", True)))
            t0 = time.time()
            try:
                g.load(root)
            except Exception:
                log.exception("loading the samples")
                return
            log.info("suggestions ready in %.1fs: %d samples of %d products", time.time() - t0, len(g.ids),
                     len(set(g.codes)))

            def done():
                if self.collector is gen:                    # not restarted meanwhile
                    self.gallery = g
                    missed, self._unlearnt = self._unlearnt, []
                    missed = [f for f in missed if os.path.basename(f) not in g.ids]
                    if missed:                               # saved while the older ones were loading
                        threading.Thread(target=lambda: [self._learn_folder(g, f) for f in missed],
                                         name="SuggestAdd", daemon=True).start()
                    self._update_model_status()
                    if gen.pending is not None and self._cands_for != gen.pending.sample_id:
                        self._suggest_for(gen.pending)
                    self._collect_refresh()
                    self._support_push()
            self._post(done)
        threading.Thread(target=work, name="SuggestGallery", daemon=True).start()

    def _post(self, fn) -> None:
        """Hand ``fn`` to the UI thread from a worker; a window closed meanwhile is not an error."""
        try:
            self.bus.run_on_ui.emit(fn)
        except RuntimeError:
            pass

    def _update_model_status(self):
        g = self.gallery
        if g is not None:
            ms = f" | {self._suggest_ms:.0f} ms" if self._suggest_ms else ""
            self.status_ai.setText(tr("model_status", samples=len(g.ids), products=len(set(g.codes))) + ms)

    def _suggest_for(self, add):
        if not self._suggesting():
            return
        g = self.gallery
        before, after = list(add.before.frames), list(add.after.frames)
        if not after:
            return                                           # no camera: nothing to look at

        def work():
            t0 = time.perf_counter()
            try:
                vec = g.embed_addition(before, after)
                cands = g.rank(vec, 3)
            except Exception:
                log.exception("suggesting")
                return
            ms = 1000 * (time.perf_counter() - t0)
            log.info("suggestion for %s in %.0f ms: %s", add.sample_id, ms,
                     ", ".join(f"{c.product_code}={c.score:.3f}" for c in cands))
            self._post(lambda: self._on_suggestion(add, vec, cands, ms))
        threading.Thread(target=work, name="Suggest", daemon=True).start()

    def _sure(self, cands) -> bool:
        """Whether the first suggestion can be billed without asking."""
        cs = self.settings.section("collection")
        return suggest.confident(cands, self.gallery, float(cs.get("auto_min_score", 0.99)),
                                 float(cs.get("auto_min_margin", 0.08)), int(cs.get("auto_min_samples", 20)))

    def _on_suggestion(self, add, vec, cands, ms=None):
        add.vector = vec
        self._suggest_ms = ms
        self._update_model_status()
        c = self.collector
        if c is None or c.pending is not add:
            return                                           # already picked, or replaced
        self._cands, self._cands_for = cands, add.sample_id
        sure = bool(cands) and self.gallery is not None and self._sure(cands)
        # one button when the model is sure; otherwise as many as it takes to
        # cover what it thinks likely, so a doubtful answer is a choice of two or three
        self._shown = 1 if sure else suggest.shortlist(cands, float(self.settings.get("collection.show_until", 0.9)))
        self._show_candidates()
        self._shown_at = time.time()
        if cands:
            top = cands[0]
            self.video.mark(f"{self._product_name(top.product_code)}  {100 * top.score:.0f}%" + ("" if sure else " ?"),
                            self._box, COL_SURE if sure else COL_UNSURE)
        if sure and self.settings.get("collection.auto_add", True):
            self._collect_pick(cands[0].product_code, auto=True)
        self._collect_refresh()

    def _show_candidates(self):
        chosen = self._last_pick["code"] if self._last_pick else None
        # once it is billed, all three stay on show: a wrong one is corrected with one tap
        n = len(self._cands) if chosen else min(self._shown, len(self._cands))
        for i, b in enumerate(self.cand_btns):
            if i < n:
                cd = self._cands[i]
                b.setText(f"{self._product_name(cd.product_code)}\n{100 * cd.score:.0f}%")
                b.setObjectName("primary" if (cd.product_code == chosen or (not chosen and n == 1)) else "")
                b.style().unpolish(b)
                b.style().polish(b)
                b.setVisible(True)
            else:
                b.setVisible(False)

    def _collect_pick_candidate(self, k: int):
        if k < len(self._cands):
            self._collect_pick(self._cands[k].product_code)

    def _collect_pick(self, code: str, auto: bool = False):
        """The cashier (or a sure model) named the item: bill it and keep it as a sample.

        With nothing pending, a pick corrects the last one instead - its sample
        is relabelled and its invoice line changed - until the next item goes on.
        """
        c = self.collector
        product = next((p for p in self.collect_products if p.code == code), None)
        if c is None or product is None:
            return
        if c.pending is None:
            if self._last_pick is not None:
                self._correct_last(product)
            return
        add = c.pending
        cands = self._cands if self._cands_for == add.sample_id else []
        extra = {"mode": "sale", "auto": bool(auto),
                 "suggested": [{"product_code": x.product_code, "score": x.score} for x in cands]}
        try:
            folder = c.label(product, extra)
        except Exception as exc:
            log.exception("saving a sample")
            msg_error(self, str(exc))
            return
        if self.uploader:
            self.uploader.nudge()
        self._bench_flush()
        now, seen = time.time(), bool(cands)
        self._bench_row = self._bench_make(
            benchmark.SALE, add, product, cands, auto=int(auto), buttons=self._shown if seen else 0,
            model_ms=round(self._suggest_ms) if seen and self._suggest_ms else "",
            settled_to_buttons_ms=round(1000 * (self._shown_at - add.after.at)) if seen else "",
            confirm_s="" if auto or not seen else round(now - self._shown_at, 1))
        self._remember_sample(add, folder, product.code)
        grams = 1000 * add.added_kg
        score = next((x.score for x in cands if x.product_code == code), 0.0)
        line = InvoiceLine(product.name_fa, round(add.added_kg, 4), product.price_per_kg, product.code, score)
        self.lines.append(line)
        self._refresh_table()
        self.table.selectRow(self.table.rowCount() - 1)
        self.collect_prompt.setText("\u2713 " + tr("sell_auto" if auto else "sell_added", name=product.name_fa,
                                                    grams=grams))
        self.video.mark("\u2713 " + product.name_fa, self._box, COL_SURE)
        self._last_pick = {"folder": folder, "sample_id": add.sample_id, "code": code, "line": line}
        self._show_candidates()
        self._collect_refresh()

    @staticmethod
    def _learn_folder(g, folder):
        try:
            g._load_one(folder)
        except Exception:
            log.exception("learning %s", folder)

    def _remember_sample(self, add, folder, code, taught=False):
        """Add the confirmed sample to the gallery, so the next one is recognised better."""
        g = self.gallery
        if g is None:
            self._unlearnt.append(folder)
            return
        vec = getattr(add, "vector", None)
        if vec is not None:
            suggest.save_vector(folder, vec, g.cache_name)
            g.add(add.sample_id, code, vec, taught=taught)
            return
        threading.Thread(target=lambda: self._learn_folder(g, folder), name="SuggestAdd", daemon=True).start()

    def _correct_last(self, product):
        last = self._last_pick
        if product.code == last["code"]:
            return
        try:
            collection.relabel(last["folder"], product, corrected=True)
        except Exception as exc:
            log.exception("relabelling")
            msg_error(self, str(exc))
            return
        if self.gallery is not None:
            self.gallery.relabel(last["sample_id"], product.code)
        line = last["line"]
        if line is not None and any(l is line for l in self.lines):
            line.name, line.price_per_kg, line.item_id = product.name_fa, product.price_per_kg, product.code
            line.confidence = next((x.score for x in self._cands if x.product_code == product.code), 0.0)
            self._refresh_table()
        last["code"] = product.code
        if self._bench_row is not None and self._bench_row["sample_id"] == last["sample_id"]:
            r = self._bench_row
            first = r["corrected_from"] or r["product_name"]
            benchmark.settle(r, product.code, product.name_fa, self._guesses(self._cands))
            r["corrected_from"] = "" if first == product.name_fa else first
        if self.uploader:
            self.uploader.nudge()
        self.collect_prompt.setText("\u2713 " + tr("sell_changed", name=product.name_fa))
        self.video.mark("\u2713 " + product.name_fa, self._box, COL_SURE)
        self._show_candidates()
        self._collect_refresh()

    # ---- the benchmark
    def _guesses(self, cands):
        return [(c.product_code, self._product_name(c.product_code), c.score) for c in cands]

    def _bench_make(self, mode, add, product, cands, **more) -> dict:
        g = self.gallery
        return benchmark.row(mode, add.sample_id, product.code, product.name_fa, 1000 * add.added_kg,
                             self._guesses(cands), samples_of_product=g.count(product.code) if g else "",
                             samples_total=len(g.ids) if g else "", build=build_id().get("commit", APP_VERSION)[:7],
                             **more)

    def _bench_flush(self):
        """The last item is final: write it down."""
        r, self._bench_row = self._bench_row, None
        if r is not None:
            self.bench.add(r)

    def _collect_skip(self):
        if self.collector is not None:
            self.collector.skip()
            self._cands, self._cands_for = [], None
            self._show_candidates()
            self.video.mark("")
            self._collect_refresh()

    def _suggest_report(self) -> List[str]:
        """What the suggestion model knows, for a diagnostic bundle."""
        g, c = self.gallery, self.collector
        lines = [f"model loaded: {self._dino is not None}" + (f"  ERROR: {self._model_error}" if self._model_error else ""),
                 f"products in the list: {len(self.collect_products)}  ({products_path(self.settings)})",
                 f"samples folder: {self.collect_root}"]
        if g is not None:
            counts: Dict[str, int] = {}
            for code in list(g.codes):
                counts[code] = counts.get(code, 0) + 1
            lines.append(f"samples: {len(g.ids)} of {len(counts)} products, classifier trained: {g.clf is not None}")
            lines += [f"  {n:5d}  {code}  {self._product_name(code)}" for code, n in sorted(counts.items(), key=lambda kv: -kv[1])]
        lines.append(f"benchmark today: {benchmark.describe(benchmark.figures(self.bench.since(0)))}")
        lines.append(f"benchmark all:   {benchmark.describe(benchmark.figures(self.bench.since(None)))}")
        if c is not None:
            lines.append(f"this session: saved {c.saved}, skipped {c.discarded}, pending: {c.pending is not None}")
        if self._cands:
            lines.append("last suggestions: " + ", ".join(f"{x.product_code}={x.score:.3f}" for x in self._cands))
        if self._suggest_ms:
            lines.append(f"last suggestion took {self._suggest_ms:.0f} ms")
        return lines

    def on_weight(self, reading: WeightReading):
        self.current_weight = reading
        self._collect_weight(reading)
        self._update_reconciliation()
        self.weight_lbl.setText(fmt_weight(reading.weight_kg, int(self.settings.get("general.weight_decimals", 3))))
        self.weight_lbl.setStyleSheet(WEIGHT_FRESH if reading.stable else WEIGHT_UNSTABLE)

    def on_toast(self, text: str, is_error: bool):
        self.status.showMessage(text, 8000)
        if is_error:
            msg_error(self, text)

    def invoiced_weight(self) -> float:
        """Everything already on the invoice, which should also still be on the tray."""
        return float(sum(l.weight_kg for l in self.lines))

    def tray_weight(self) -> Optional[float]:
        return self.current_weight.weight_kg if self.current_weight else None

    def weight_difference(self) -> Optional[float]:
        """Tray minus invoice: what is on the scale that has not been billed."""
        tray = self.tray_weight()
        return None if tray is None else tray - self.invoiced_weight()

    def _update_reconciliation(self):
        """Show tray / invoice / new, and colour it when they disagree."""
        decimals = int(self.settings.get("general.weight_decimals", 3))
        tray, invoiced = self.tray_weight(), self.invoiced_weight()
        if tray is None:
            self.recon_lbl.setText("")
            return
        diff = tray - invoiced
        tol = float(self.settings.get("pos.weight_tolerance_kg", 0.02))
        text = (f"{tr('tray_weight')} {fmt_weight(tray, decimals)}"
                f"   |   {tr('invoiced_weight')} {fmt_weight(invoiced, decimals)}")
        colour = "#9aa3b5"
        if not self.lines:
            pass
        elif abs(diff) <= tol:
            text += f"   |   {tr('weight_matches')}"
            colour = "#7CFC9A"
        elif diff > 0:
            text += f"   |   {tr('new_weight')} {fmt_weight(diff, decimals)}"
            colour = "#ffd166"
        else:
            text += f"   |   {tr('weight_missing', diff=fmt_weight(-diff, decimals))}"
            colour = "#ff8d8d"
        self.recon_lbl.setText(text)
        self.recon_lbl.setStyleSheet(f"color:{colour};font-size:14px")

    def _refresh_table(self):
        cur_dec = int(self.settings.get("general.currency_decimals", 0))
        w_dec = int(self.settings.get("general.weight_decimals", 3))
        self.table.setRowCount(len(self.lines))
        for r, ln in enumerate(self.lines):
            unit_price = ln.price_per_piece if ln.unit == "pcs" else ln.price_per_kg
            cells = [ln.display_name, fmt_weight(ln.weight_kg, w_dec), fmt_money(unit_price, cur_dec),
                     fmt_money(ln.total, cur_dec)]
            for c, text in enumerate(cells):
                it = QTableWidgetItem(text)
                if c:
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(r, c, it)
            btn = QPushButton("✕")
            btn.setObjectName("danger")
            btn.setFixedSize(40, 34)
            btn.clicked.connect(lambda _=False, idx=r: self._delete_row(idx))
            self.table.setCellWidget(r, 4, btn)
        self._update_total()
        self._update_reconciliation()

    def _update_total(self):
        total = sum(l.total for l in self.lines)
        self.total_lbl.setText(fmt_money(total, int(self.settings.get("general.currency_decimals", 0)),
                                         self.settings.get("general.currency", "")))

    def _delete_row(self, idx: int):
        if 0 <= idx < len(self.lines):
            del self.lines[idx]
            self._refresh_table()

    def delete_selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        if not rows and self.lines:
            rows = [len(self.lines) - 1]
        for r in rows:
            self._delete_row(r)

    def clear_invoice(self):
        if self.lines and ask(self, tr("clear_confirm")):
            self.lines.clear()
            self._refresh_table()

    # invoice numbering ------------------------------------------------------
    def _counter_path(self) -> str:
        d = self.settings.resolve("general.invoice_dir") or data_path("invoices")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, "counter.json")

    def _peek_invoice_number(self) -> int:
        try:
            with open(self._counter_path(), "r", encoding="utf-8") as fh:
                return int(json.load(fh).get("next", 1))
        except Exception:
            return 1

    def _next_invoice_number(self) -> int:
        n = self._peek_invoice_number()
        with open(self._counter_path(), "w", encoding="utf-8") as fh:
            json.dump({"next": n + 1}, fh)
        return n

    def checkout(self):
        if not self.lines:
            self.status.showMessage(tr("invoice_empty"), 4000)
            return
        # The tamper check: everything billed should still be on the tray and
        # nothing else should be.  An extra unbilled item, or one swapped for a
        # heavier one after scanning, shows up here as a weight that disagrees.
        diff = self.weight_difference()
        tol = float(self.settings.get("pos.weight_tolerance_kg", 0.02))
        if diff is not None and abs(diff) > tol:
            decimals = int(self.settings.get("general.weight_decimals", 3))
            text = tr("checkout_mismatch", diff=("+" if diff > 0 else "-") + fmt_weight(abs(diff), decimals))
            log.warning("checkout weight mismatch: tray %.3f, invoice %.3f", self.tray_weight() or 0.0,
                        self.invoiced_weight())
            if self.settings.get("pos.block_checkout_on_mismatch", True):
                if not ask(self, text + "\n\n" + tr("checkout_anyway")):
                    return
            else:
                self.status.showMessage(text, 8000)
        number = self._next_invoice_number()
        inv = Invoice(number, list(self.lines), store_name=self.settings.get("general.store_name", ""),
                      currency=self.settings.get("general.currency", ""))
        d = os.path.dirname(self._counter_path())
        month_dir = os.path.join(d, inv.created.strftime("%Y-%m"))
        os.makedirs(month_dir, exist_ok=True)
        with open(os.path.join(month_dir, f"invoice_{number:06d}.json"), "w", encoding="utf-8") as fh:
            json.dump(inv.to_dict(), fh, ensure_ascii=False, indent=2)
        total_text = fmt_money(inv.grand_total, int(self.settings.get("general.currency_decimals", 0)), inv.currency)
        self.status.showMessage(tr("checkout_done", number=f"{number:06d}", total=total_text), 8000)
        printer = self.printer

        def work():
            try:
                msg = printer.print_invoice(inv)
                self.bus.print_done.emit(True, msg)
            except Exception as exc:
                log.exception("print failed")
                self.bus.print_done.emit(False, str(exc))

        threading.Thread(target=work, name="Printer", daemon=True).start()
        self.lines.clear()
        # the order is closed: its last line can no longer be changed
        self._bench_flush()
        self._cands, self._cands_for, self._last_pick = [], None, None
        self._show_candidates()
        self.video.mark("")
        self.collect_prompt.setText(tr("sell_idle"))
        self._refresh_table()
        self.inv_no_lbl.setText(f"{tr('invoice_no')} #{self._peek_invoice_number():06d}")

    def on_print_done(self, ok: bool, msg: str):
        if ok:
            self.status.showMessage(tr("printed") + f" ({msg})", 6000)
        else:
            msg_error(self, tr("print_failed", error=msg))

    # --------------------------------------------------------- settings
    def open_settings(self):
        before = self.settings.as_dict()
        self.stop_scale()                     # free the COM port for the monitor / diagnosis
        dlg = SettingsDialog(self, self.settings, self._make_printer, self.bus)
        accepted = dlg.exec() == QDialog.DialogCode.Accepted
        # a diagnosis worker may still own the port; wait for it before reopening
        diag = getattr(dlg, "_diag_thread", None)
        if diag is not None and diag.is_alive():
            self.status.showMessage(tr("diag_running"), 3000)
            diag.join(30.0)
        dlg.deleteLater()
        after = self.settings.as_dict()
        self.apply_settings(before, after, accepted)
        if accepted:
            self.status.showMessage(tr("settings_saved"), 4000)

    def apply_settings(self, before: dict, after: dict, accepted: bool = True):
        if accepted and before["camera"] != after["camera"]:
            keys = ("backend", "device_index", "width", "height", "video_file", "mirror", "rotate", "sdk_dll")
            if any(before["camera"].get(k) != after["camera"].get(k) for k in keys):
                self.start_camera()
        self.start_scale()                    # always: it was stopped for the dialog
        if accepted:
            self.printer = self._make_printer(after["printer"], after["general"])
            self.status_printer.setText(f"{tr('tab_printer')}: {after['printer']['interface']}")
            if before["general"].get("language") != after["general"].get("language"):
                msg_info(self, tr("restart_note"))
            self._update_total()
            if before["collection"] != after["collection"]:
                self._show_candidates()

    # ------------------------------------------------------------ close
    def closeEvent(self, event):
        try:
            self._bench_flush()
            self.bench.flush()
            self.stop_support()
            if self.uploader:
                self.uploader.stop()
            if self.camera_thread:
                self.camera_thread.stop()
            self.stop_scale()
        except Exception:
            log.exception("shutdown error")
        session_end()
        super().closeEvent(event)


# ------------------------------------------------------------- run app
def build_gui(settings: SettingsManager, args) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("AIPosScale")
    app.setStyleSheet(STYLE)
    if is_rtl():
        app.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    # before session_begin(), which would otherwise record the copy that is
    # still running as a session that crashed
    lock = acquire_single_instance()
    if lock is None:
        log.error("another copy of the app is already running; refusing to start a second one")
        msg_error(None, tr("already_running"))
        return 2
    app._instance_lock = lock                     # held for as long as the app lives
    families = set(QFontDatabase.families())
    for fam in ("Vazirmatn", "Vazir", "IRANSans", "Segoe UI", "Tahoma"):
        if fam in families:
            f = app.font()
            f.setFamily(fam)
            f.setPointSize(11)
            app.setFont(f)
            break
    previous = session_begin()
    win = MainWindow(settings, video_override=args.video or "")
    if previous:
        log.warning("previous session did not end cleanly (last heartbeat %s)", previous)
        QTimer.singleShot(1500, lambda: win.status.showMessage(tr("unclean_shutdown"), 15000))
    if args.screenshot:
        if args.screenshot_size:
            w, h = [int(v) for v in args.screenshot_size.lower().split("x")]
            win.resize(w, h)
        win.show()
        QTimer.singleShot(int(args.screenshot_delay * 1000), lambda: (win.grab().save(args.screenshot), win.close(), app.quit()))
        return app.exec()
    if settings.get("general.window_maximized", True):
        win.showMaximized()
    else:
        win.show()
    return app.exec()


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="AI POS Scale")
    parser.add_argument("--selftest", action="store_true", help="run hardware/AI diagnostics and exit")
    parser.add_argument("--lang", choices=["fa", "en"], help="override UI language for this run")
    parser.add_argument("--video", default="", help="use a video file as a virtual camera")
    parser.add_argument("--config", default="", help="path to config.json")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--screenshot", default="", help=argparse.SUPPRESS)
    parser.add_argument("--screenshot-delay", type=float, default=6.0, help=argparse.SUPPRESS)
    parser.add_argument("--screenshot-size", default="", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    log_path = setup_logging(args.verbose)
    settings = SettingsManager(args.config or None)
    set_language(args.lang or settings.get("general.language", "fa"))
    log.info("AI POS Scale starting (frozen=%s, config=%s, log=%s)", is_frozen(), settings.path, log_path)
    if settings.load_error:
        log.warning("config.json was unreadable (%s) - defaults restored", settings.load_error)

    if args.selftest:
        return run_selftest(settings, args.video)
    try:
        return build_gui(settings, args)
    except Exception:
        log.exception("fatal error")
        if is_frozen():
            try:
                import ctypes
                ctypes.windll.user32.MessageBoxW(0, traceback.format_exc()[-1500:], "AI POS Scale - fatal error", 0x10)
            except Exception:
                pass
        return 1


if __name__ == "__main__":
    sys.exit(main())
