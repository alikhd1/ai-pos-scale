"""
diagnostics.py
--------------
Collects everything needed to debug a real till into one zip file.

Problems on a till cannot be fixed from a description: what the camera sees on
a particular shop counter is the whole problem.  This module packages that evidence:

    frame.png            the current camera frame
    suggestions.txt      the suggestion model and what it last proposed
    config.json          the settings (no secrets are stored in it)
    camera.txt           what the camera layer tried and what Windows can see
    selftest_report.txt  the last self-test, if there is one
    windows_crashes.txt  the System log's bug-check and shutdown events
    drivers.txt          the third-party drivers installed (pnputil)
    minidump/*.dmp       the latest small crash dumps, size-capped
    dumps.txt            which dumps exist, and why any were left out
    aipos.log            the tail of the log

Nothing here leaves the machine on its own: it writes a file the operator can
send on.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import platform
import sys
import zipfile
from typing import List, Optional

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

log = logging.getLogger("diagnostics")
LOG_TAIL_BYTES = 200_000


def _png(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image)
    return buf.tobytes() if ok else b""


#: crash dumps are capped so the bundle still fits through the support channel
MINIDUMP_MAX_FILES = 3
MINIDUMP_MAX_BYTES = 1_500_000
MINIDUMP_TOTAL_BYTES = 3_000_000
CRASH_EVENT_IDS = (41, 1001, 6008, 1074)


def _run(argv, timeout=30) -> str:
    """Run a read-only system query and return its text, or why it failed."""
    import subprocess
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                              errors="replace",
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        out = (done.stdout or "") + (("\n" + done.stderr) if done.stderr.strip() else "")
        return out.strip() or f"(no output, exit code {done.returncode})"
    except Exception as exc:
        return f"(could not run {argv[0]}: {exc})"


def _add_crash_evidence(z: "zipfile.ZipFile", wanted: Optional[List[str]] = None) -> None:
    """Bug checks, drivers and crash dumps - the evidence for a blue screen."""
    if not sys.platform.startswith("win"):
        return
    query = "*[System[(" + " or ".join(f"EventID={i}" for i in CRASH_EVENT_IDS) + ")]]"
    z.writestr("windows_crashes.txt",
               "# bug checks (1001), power loss (41), unexpected shutdown (6008), requested\n"
               "# restart (1074) - newest first. NB: on a machine whose time zone is wrong the\n"
               "# 'Z' times are local wall-clock, not UTC.\n\n"
               + _run(["wevtutil", "qe", "System", f"/q:{query}", "/c:20", "/rd:true", "/f:text"]))
    z.writestr("drivers.txt",
               "# third-party drivers. A user-mode program cannot cause a bug check, so after\n"
               "# the hardware these are the only suspects.\n\n"
               + _run(["pnputil", "/enum-drivers"]))

    notes: List[str] = []
    windir = os.environ.get("SystemRoot", r"C:\Windows")
    full = os.path.join(windir, "MEMORY.DMP")
    if os.path.isfile(full):
        st = os.stat(full)
        notes.append(f"{full}: {st.st_size / 1e6:.0f} MB, written "
                     f"{dt.datetime.fromtimestamp(st.st_mtime):%Y-%m-%d %H:%M:%S} - too large to send; "
                     f"it holds only the most recent crash")
    folder = os.path.join(windir, "Minidump")
    try:
        dumps = sorted((os.path.join(folder, n) for n in os.listdir(folder) if n.lower().endswith(".dmp")),
                       key=os.path.getmtime, reverse=True)
    except FileNotFoundError:
        dumps = []
        notes.append(f"{folder} does not exist: Windows is set to write only the full dump. "
                     "Startup and Recovery > 'Small memory dump' would keep one per crash.")
    except PermissionError:
        dumps = []
        notes.append(f"{folder} is not readable by this user - run the app as administrator once "
                     "to collect the dumps.")
    if wanted:
        # only names that are really in the folder: nothing from anywhere else
        keep = {w.lower() for w in wanted}
        unknown = sorted(keep - {os.path.basename(d).lower() for d in dumps})
        if unknown:
            notes.append("asked for but not present: " + ", ".join(unknown))
        dumps = [d for d in dumps if os.path.basename(d).lower() in keep]
    cap_files = len(dumps) if wanted else MINIDUMP_MAX_FILES
    cap_total = 2 * MINIDUMP_TOTAL_BYTES if wanted else MINIDUMP_TOTAL_BYTES
    sent, total = 0, 0
    for path in dumps:
        size = os.path.getsize(path)
        stamp = f"{dt.datetime.fromtimestamp(os.path.getmtime(path)):%Y-%m-%d %H:%M:%S}"
        if sent >= cap_files or size > MINIDUMP_MAX_BYTES or total + size > cap_total:
            notes.append(f"{os.path.basename(path)}: {size // 1024} KB, {stamp} - listed only, over the size cap")
            continue
        try:
            z.write(path, "minidump/" + os.path.basename(path))
            sent, total = sent + 1, total + size
            notes.append(f"{os.path.basename(path)}: {size // 1024} KB, {stamp} - included")
        except OSError as exc:
            notes.append(f"{os.path.basename(path)}: could not be read ({exc})")
    if not dumps and not any("does not exist" in n or "not readable" in n for n in notes):
        notes.append(f"{folder} is empty")
    z.writestr("dumps.txt", "\n".join(notes) + "\n")


def collect(path: str, frame: Optional[np.ndarray], settings, note: str = "",
            minidumps: Optional[List[str]] = None, lean: bool = False,
            lines: Optional[List[str]] = None) -> str:
    """Write the bundle and return its path.

    ``lines`` is what the app knows about its suggestion model, written as
    suggestions.txt.  ``lean`` leaves out the camera picture - the bulkiest
    part - so a request for crash dumps has the room to carry them.
    """
    if lean:
        frame = None
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        header = [f"AI POS Scale diagnostic bundle  {dt.datetime.now():%Y-%m-%d %H:%M:%S}",
                  f"platform: {platform.platform()}  python: {sys.version.split()[0]}",
                  f"note: {note}" if note else ""]

        if frame is not None and cv2 is not None:
            z.writestr("frame.png", _png(frame))
        else:
            header.append("NO CAMERA FRAME WAS AVAILABLE")
        if lines:
            z.writestr("suggestions.txt", "\n".join(lines))

        # settings, the self-test and the log tail
        try:
            z.writestr("config.json", json.dumps(settings.as_dict(), ensure_ascii=False, indent=2))
        except Exception:
            pass
        # a bundle sent because "the camera does not work" is useless without
        # what the camera layer actually tried and what Windows can see
        try:
            from rtk_camera import diagnose, windows_imaging_devices
            cam_lines = [diagnose(settings.get("camera.sdk_dll", "RTKCamSDK.dll")), "",
                         "camera settings: " + json.dumps(settings.section("camera"), ensure_ascii=False),
                         "", "devices Windows reports:"]
            cam_lines += [f"  {d}" for d in windows_imaging_devices()] or ["  none"]
            z.writestr("camera.txt", "\n".join(cam_lines))
        except Exception as exc:
            z.writestr("camera.txt", f"could not collect camera information: {exc}")

        _add_crash_evidence(z, minidumps)

        for name in ("selftest_report.txt", "crash_history.txt"):
            src = os.path.join(os.path.dirname(os.path.abspath(path)), name)
            if os.path.isfile(src):
                try:
                    z.write(src, name)
                except Exception:
                    pass
        log_path = os.path.join(os.path.dirname(os.path.abspath(path)), "aipos.log")
        if os.path.isfile(log_path):
            try:
                with open(log_path, "rb") as fh:
                    fh.seek(max(0, os.path.getsize(log_path) - LOG_TAIL_BYTES))
                    z.writestr("aipos.log", fh.read())
            except Exception:
                pass

        z.writestr("README.txt", "\n".join(h for h in header if h) +
                   "\n\nSend this file to support. It contains images of the tray and the"
                   "\nsettings, and no personal or payment data.\n")
    return path


def default_path(folder: str) -> str:
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(folder, f"aipos_diagnostics_{stamp}.zip")
