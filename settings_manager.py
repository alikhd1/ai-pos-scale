"""
settings_manager.py
-------------------
Persistent JSON configuration for the AI POS Scale application.

* All hardware / UI settings live in one ``config.json`` next to the executable
  (or next to this file when running from source).
* Missing keys are filled from ``DEFAULTS`` so old config files keep working
  after upgrades.
* Writes are atomic (temp file + replace) so a power cut during save can not
  corrupt the configuration of a POS terminal.
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import threading
from typing import Any, Dict

APP_NAME = "AIPosScale"
CONFIG_FILE_NAME = "config.json"

# --------------------------------------------------------------------------- #
# Default configuration
# --------------------------------------------------------------------------- #
DEFAULTS: Dict[str, Dict[str, Any]] = {
    "general": {
        "language": "fa",                 # "fa" (Persian, RTL) or "en"
        "store_name": "فروشگاه هوشمند",
        "currency": "تومان",
        "currency_decimals": 0,
        "weight_decimals": 3,
        "invoice_dir": "invoices",        # relative to the app directory
        "auto_add": False,                # auto-add recognised item when weight is stable
        "auto_add_min_confidence": 0.80,
        "window_maximized": True,
    },
    "camera": {
        "backend": "auto",                # "auto" | "rtk" | "opencv"
        "device_index": 0,
        # Let the camera settle, then stop its auto-exposure and auto-white-
        # balance hunting, which is half of why an empty-tray reference drifts.
        # Off by default: a camera that locks at a bad value is worse than one
        # that hunts, so switch it on per machine once it is seen to help.
        "lock_exposure": False,
        # Manual exposure, fitted to the empty tray when it is captured (needs
        # lock_exposure). None: whatever the camera's auto settled on.
        "exposure": None,
        "width": 640,
        "height": 480,
        "mirror": False,
        "rotate": 0,                      # 0 / 90 / 180 / 270
        "roi_ratio": 0.60,                # centre ROI size relative to min(frame w, h) (used when tray_points is empty)
        "tray_points": [],                # normalised polygon [[x, y], ...] around the tray (Tray Area dialog)
        "tray_mask": True,                # paint the area outside the polygon grey
        "video_file": "",                 # optional video file used as a virtual camera (demo/testing)
        "sdk_dll": "RTKCamSDK.dll",       # path or bare name (searched next to the exe)
        "fps_limit": 15,                  # camera grab rate (display); lower = less CPU / heat
    },
    "ai": {
        "confidence_threshold": 0.65,
        "smoothing_frames": 5,            # temporal majority vote window
        "train_samples": 12,              # frames captured per training session
        "augment_samples": True,          # add flipped / rotated variants of each sample
        "infer_fps": 5,                   # recognitions per second (CPU budget)
        "motion_gate": True,              # skip the network while the tray image is static
        "motion_threshold": 6.0,          # mean grey-level change (0-255) that counts as motion
        "empty_threshold": 0.88,          # similarity to the empty-tray reference that means "tray empty"
        "min_train_samples": 3,           # hard minimum samples per item
        "good_train_samples": 6,          # captures beyond which accuracy stops climbing steeply
        "per_object_recognition": True,   # recognise every detected object, not the whole tray
        "max_objects": 5,                 # most objects reported in one frame
        "min_area_frac": 0.008,           # smallest object, as a fraction of the tray area
        "segment_work": 192,              # segmentation working resolution (long side)
        "threshold_percentile": 99.0,     # per-item accept threshold from the impostor distribution
        "whitened_ranking": True,         # rank with PCA-whitening, accept with the top-PC-removed score
        "drift_cap": 5,                   # operator-corrected samples kept per item (0 disables)
        "background_refresh": True,       # slowly blend the empty tray back in as the shop light drifts
        "fast_inference": True,           # TorchScript + channels-last: 2.6x faster, identical output
        "candidates": 3,                  # alternatives offered when two items look alike
        "ambiguous_margin": 0.08,         # score gap below which the operator is asked to choose
        "auto_capture": False,            # training dialog: capture automatically instead of per button press
        "auto_capture_interval_ms": 700,
        "top_k": 3,                       # per item score = mean of top-k sample similarities
        "num_threads": 1,                 # torch intra-op threads (1 is fastest on small POS CPUs)
        "db_file": "items_db.pkl",
        "model_file": "models/mobilenet_v2-b0353104.pth",
    },
    "scale": {
        "enabled": True,
        "source": "auto",                 # auto | hid | serial | simulate
                                          # auto prefers a USB HID scale, then a configured COM port
        "hid_path": "",                   # a specific USB HID scale; empty = the first one found
        "simulate": False,                # legacy flag, still honoured when "source" is absent
        "port": "",
        "baudrate": 9600,
        "bytesize": 8,
        "parity": "N",                    # N / E / O / M / S
        "stopbits": 1,                    # 1 / 1.5 / 2
        "poll_command": "",               # e.g. "W\\r\\n" or "\\x05" for request/response scales
        "poll_interval_ms": 300,
        "unit": "auto",                   # auto | kg | g | lb
        "implied_decimals": 0,            # for protocols that send "001234" meaning 1.234
        "number_index": 0,                # which number in the frame is the weight
        "stable_only": False,             # ignore readings flagged unstable
        "min_weight_kg": 0.005,
        "timeout_s": 1.0,
        "hold_last_s": 5.0,               # keep showing the last weight this long without new data
        "idle_gap_ms": 60,                # idle gap that terminates a frame for terminator-less protocols
        "assert_dtr": True,
        "assert_rts": True,
        "reconnect_s": 3.0,
    },
    "pos": {
        "weighing_mode": "cumulative",    # cumulative: items stay on the tray and each new one is the
                                          # difference; replace: the tray is cleared between items
        "weight_tolerance_kg": 0.02,      # how far the tray may differ from the invoice before complaining
        "block_checkout_on_mismatch": True,
        "multi_item_mode": "interlock",   # off | interlock (refuse to price a mixed tray) | quantity
        "refuse_on_intrusion": True,      # a hand over the tray blocks Add
        "refuse_on_unreliable": True,     # failed photometric alignment blocks Add
        "reinforce_on_manual_pick": True, # a manual item pick teaches the model today's lighting
    },
    "collection": {
        # Collect labelled training data: each settled weight increase is a
        # pastry the cashier labels, saved as before/after pictures.
        "enabled": False,
        "root": "samples",                         # relative to the app directory
        "products": "data/products_pastry.csv",   # codes shared with Adad
        "upload": True,                            # send samples to the support server
        # Sale: each addition is also an invoice line, with the model's top
        # suggestions as buttons. Every confirmed line is a new sample.
        "sell": False,
        "suggest": True,
        # Suggestion model: "dinov2" (DINOv2-S; on 1237 real sales 77% right first,
        # 88% in the top three, against 68% / 82% for "mobilenet") or "mobilenet".
        "backbone": "dinov2",
        "dino_weights": "",               # empty: models/ bundled by build.bat, else hub cache / download
        "classifier": True,               # linear classifier on the samples (False: nearest sample)
        "whole": True,                    # look at the whole picture as well as the change
        "frames": 1,                      # after-frames used per sale: each costs a network pass
        "auto_add": False,                # bill the top suggestion without a tap
        "auto_min_score": 0.85,           # ...only when it scores at least this (classifier: probability)
        "auto_min_margin": 0.08,          # ...leads the runner-up by this much
        "auto_min_samples": 5,            # ...and that product has this many samples
    },
    "support": {
        # Outbound-only remote support, for a till nobody can walk up to.
        # See remote_support.py for what it does and, more importantly, what
        # it deliberately cannot do.
        #
        # On by default, because the address and the device key are baked into
        # the build (support_config.py) and these tills are installed in shops
        # by someone who will not type them in by hand.  A build with a blank
        # support_config.py sends nothing regardless of this flag.
        "enabled": True,
        "url": "",                        # blank = the address this build was made with
        "token": "",                      # blank = the device key this build was made with
        "ca_file": "",                    # blank = the bundle we ship, then the machine's store
        "interval_min": 10,               # how often to post a snapshot
        "send_frames": True,              # include a small JPEG of the camera view
        "send_log": True,
        "allow_actions": True,            # let the service ask for the actions in ACTIONS
    },
    "printer": {
        "enabled": True,
        "interface": "windows",           # "windows" (spooler RAW) | "serial" | "file" | "none"
        "printer_name": "",
        "port": "",
        "baudrate": 9600,
        "paper_width": 80,                # 58 or 80 (mm)
        "dots_per_line": 0,               # 0 = auto (58mm -> 384, 80mm -> 576)
        "mode": "image",                  # "image" (any language / fonts) | "text" (ESC/POS text)
        "codepage": "cp437",
        "codepage_id": 0,                 # ESC t n
        "header": "به فروشگاه ما خوش آمدید",
        "footer": "از خرید شما سپاسگزاریم",
        "font_file": "",                  # empty = auto (Tahoma / Segoe UI / Arial)
        "font_size": 26,
        "cut": True,
        "feed_lines": 3,
        "open_drawer": False,
    },
}


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def is_frozen() -> bool:
    """True when running inside a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False))


def app_dir() -> str:
    """Directory holding user data (config, database, invoices).

    For a frozen exe this is the folder containing the .exe, so the data is
    editable and survives updates.  From source it is this file's folder.
    """
    if is_frozen():
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def resource_path(relative: str) -> str:
    """Path of a read-only bundled resource (DLL, model weights...).

    PyInstaller ``--add-binary``/``--add-data`` files are extracted to
    ``sys._MEIPASS`` (onefile) or placed in the app dir (onedir).  We look in
    both places and fall back to the app dir so the same code works from source.
    """
    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(os.path.join(meipass, relative))
    candidates.append(os.path.join(app_dir(), relative))
    candidates.append(os.path.abspath(relative))
    for c in candidates:
        if os.path.exists(c):
            return c
    return candidates[-1]


def data_path(relative: str) -> str:
    """Absolute path inside the writable application directory."""
    if os.path.isabs(relative):
        return relative
    return os.path.join(app_dir(), relative)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``base`` updated with ``override`` recursively (new dict)."""
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


class SettingsManager:
    """Thread-safe accessor around ``config.json``.

    Usage::

        settings = SettingsManager()          # loads (or creates) config.json
        baud = settings.get("scale.baudrate")
        settings.set("scale.port", "COM3")
        settings.save()
    """

    def __init__(self, path: str | None = None, autoload: bool = True):
        self.path = path or data_path(CONFIG_FILE_NAME)
        self._lock = threading.RLock()
        self._data: Dict[str, Any] = copy.deepcopy(DEFAULTS)
        self.load_error: str | None = None
        if autoload:
            self.load()

    # ------------------------------------------------------------------ I/O
    def load(self) -> Dict[str, Any]:
        """Load config.json (merged with defaults). Creates the file if absent."""
        with self._lock:
            loaded: Dict[str, Any] = {}
            if os.path.exists(self.path):
                try:
                    with open(self.path, "r", encoding="utf-8") as fh:
                        loaded = json.load(fh) or {}
                    if not isinstance(loaded, dict):
                        raise ValueError("config root must be a JSON object")
                    self.load_error = None
                except Exception as exc:  # corrupted file -> keep defaults, keep a backup
                    self.load_error = f"{type(exc).__name__}: {exc}"
                    try:
                        os.replace(self.path, self.path + ".corrupt")
                    except OSError:
                        pass
                    loaded = {}
            self._data = _deep_merge(DEFAULTS, loaded)
            if not os.path.exists(self.path):
                self.save()
            return copy.deepcopy(self._data)

    def save(self) -> None:
        """Atomically write the current configuration to disk."""
        with self._lock:
            directory = os.path.dirname(self.path) or "."
            os.makedirs(directory, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix="config_", suffix=".tmp", dir=directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(self._data, fh, ensure_ascii=False, indent=2)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, self.path)
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

    def reset_to_defaults(self) -> None:
        with self._lock:
            self._data = copy.deepcopy(DEFAULTS)

    # -------------------------------------------------------------- access
    def get(self, dotted_key: str, default: Any = None) -> Any:
        """``settings.get("scale.baudrate")``"""
        with self._lock:
            node: Any = self._data
            for part in dotted_key.split("."):
                if not isinstance(node, dict) or part not in node:
                    return default
                node = node[part]
            return copy.deepcopy(node)

    def set(self, dotted_key: str, value: Any) -> None:
        with self._lock:
            parts = dotted_key.split(".")
            node = self._data
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = copy.deepcopy(value)

    def section(self, name: str) -> Dict[str, Any]:
        """Deep copy of a whole section, e.g. ``settings.section("printer")``."""
        with self._lock:
            return copy.deepcopy(self._data.get(name, {}))

    def update_section(self, name: str, values: Dict[str, Any]) -> None:
        with self._lock:
            self._data[name] = _deep_merge(self._data.get(name, {}), values)

    def as_dict(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._data)

    def __getitem__(self, section: str) -> Dict[str, Any]:
        return self.section(section)

    # ------------------------------------------------------------ helpers
    def resolve(self, dotted_key: str) -> str:
        """Return an absolute filesystem path for a path-like setting."""
        value = self.get(dotted_key, "") or ""
        return data_path(value) if value else ""


if __name__ == "__main__":  # tiny manual test
    s = SettingsManager(path=os.path.join(tempfile.gettempdir(), "aipos_test_config.json"))
    s.set("scale.port", "COM7")
    s.save()
    print(json.dumps(s.as_dict(), ensure_ascii=True, indent=2)[:400], "...")
    print("config file:", s.path)
