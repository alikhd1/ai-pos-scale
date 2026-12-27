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
        "window_maximized": True,
        "config_version": 2,              # see _migrate()
    },
    "camera": {
        "backend": "auto",                # "auto" | "rtk" | "opencv"
        "device_index": 0,
        # Let the camera settle, then stop its auto-exposure and auto-white-
        # balance hunting. Off by default: a camera that locks at a bad value
        # is worse than one that hunts.
        "lock_exposure": False,
        "exposure": None,                 # manual exposure (needs lock_exposure); None: the camera's own
        "width": 640,
        "height": 480,
        "mirror": False,
        "rotate": 0,                      # 0 / 90 / 180 / 270
        "video_file": "",                 # optional video file used as a virtual camera (demo/testing)
        "sdk_dll": "RTKCamSDK.dll",       # path or bare name (searched next to the exe)
        "fps_limit": 15,                  # camera grab rate (display); lower = less CPU / heat
    },
    "ai": {
        "num_threads": 1,                 # torch intra-op threads (1 is fastest on small POS CPUs)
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
        # Pastries stay on the scale while the order is built, so the scale
        # should read what the invoice adds up to.
        "weight_tolerance_kg": 0.02,      # how far the two may differ before complaining
        "block_checkout_on_mismatch": True,
    },
    "collection": {
        # The sale itself. Each settled weight increase is one pastry: the
        # model names it from the camera picture, the cashier confirms (or it
        # is billed by itself when the model is sure), and the before/after
        # pictures are kept as a labelled sample the model learns from.
        "root": "samples",                         # where samples are kept, relative to the app directory
        "products": "data/products_adad.csv",     # product_code, name_fa, price_per_kg (codes are Adad's)
        "upload": True,                            # send samples to the support server
        "suggest": True,
        "dino_weights": "",               # empty: models/ bundled by build.bat, else hub cache / download
        "classifier": True,               # linear classifier on the samples (False: nearest sample)
        "whole": True,                    # look at the whole picture as well as the change
        "frames": 1,                      # after-frames used per sale: each costs a network pass
        # How many suggestions to show: the fewest whose probabilities add up
        # to this much (at most three). A sure answer shows one button.
        "show_until": 0.90,
        # "Sure" is also what puts a single button on show. Measured on the last
        # six days of 1163 real sales, each judged from the days before it: this
        # rule fired on 28% of sales and was right on 98.3% of those (at 0.95 and
        # 5 samples: 41% and 90.8%, which is too many wrong lines to bill unasked).
        "auto_add": True,                 # bill the top suggestion without a tap...
        "auto_min_score": 0.99,           # ...only when its probability is at least this
        "auto_min_margin": 0.08,          # ...it leads the runner-up by this much
        "auto_min_samples": 20,           # ...and that product has this many samples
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


#: settings of the tray-outline / empty-tray / trained-item recogniser that the
#: sale no longer has. Dropped from an older config.json so the file says only
#: what the app reads.
_OBSOLETE = {
    "general": ("auto_add", "auto_add_min_confidence"),
    "camera": ("roi_ratio", "tray_points", "tray_mask"),
    "pos": ("weighing_mode", "multi_item_mode", "refuse_on_intrusion", "refuse_on_unreliable",
            "reinforce_on_manual_pick"),
    "collection": ("enabled", "sell", "backbone",
                   # written out by older builds as their defaults; the measured ones replace them
                   "auto_add", "auto_min_score", "auto_min_samples"),
}


def _migrate(loaded: Dict[str, Any]) -> bool:
    """Bring a config.json written by an older build up to date, in place. True if it changed."""
    general = loaded.get("general") if isinstance(loaded.get("general"), dict) else {}
    if not loaded or int(general.get("config_version", 1) or 1) >= 2:
        return False
    for section, keys in _OBSOLETE.items():
        if isinstance(loaded.get(section), dict):
            for key in keys:
                loaded[section].pop(key, None)
    if isinstance(loaded.get("ai"), dict):
        loaded["ai"] = {k: v for k, v in loaded["ai"].items() if k in DEFAULTS["ai"]}
    # the old default product list was a placeholder; a list the shop chose is kept
    col = loaded.get("collection")
    if isinstance(col, dict) and col.get("products") == "data/products_pastry.csv":
        col.pop("products")
    loaded.setdefault("general", {})["config_version"] = 2
    return True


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
            migrated = _migrate(loaded)
            self._data = _deep_merge(DEFAULTS, loaded)
            if migrated or not os.path.exists(self.path):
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
