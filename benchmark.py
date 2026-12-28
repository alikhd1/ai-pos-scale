"""
benchmark.py
------------
How well and how fast the till recognises pastries, measured in real use.

One row per item in ``benchmark.csv`` next to the exe: what the model said,
what the item turned out to be, how long the model took, how long after the
weight settled the buttons were there, and how long the cashier took to
confirm. A row is written once the item is final (the next one went on, or the
order was closed), so a correction is already in it.

What counts as the truth is what the cashier left on the invoice. An automatic
line that was wrong and that nobody corrected therefore counts as right.

Nothing here depends on Qt.
"""
from __future__ import annotations

import csv
import datetime as dt
import logging
import os
from statistics import median
from typing import Callable, Dict, List, Optional, Tuple

log = logging.getLogger("benchmark")

SALE, TEACH = "sale", "teach"
COLUMNS = ["time", "mode", "sample_id", "product_code", "product_name", "grams",
           "samples_of_product",            # how many the model had of it before this one
           "guess1", "guess1_pct", "guess2", "guess2_pct", "guess3", "guess3_pct",
           "rank",                          # place of the right one among the guesses, 0 = not there, empty = no guess
           "buttons", "auto", "corrected_from",
           "model_ms", "settled_to_buttons_ms", "confirm_s", "samples_total", "build"]


def row(mode: str, sample_id: str, code: str, name: str, grams: float, guesses: List[Tuple[str, str, float]],
        **more) -> Dict[str, object]:
    """``guesses``: (code, name, probability), best first."""
    r: Dict[str, object] = {c: "" for c in COLUMNS}
    r.update(time=dt.datetime.now().isoformat(sep=" ", timespec="seconds"), mode=mode, sample_id=sample_id,
             grams=round(grams, 1))
    for i, (_c, n, p) in enumerate(guesses[:3], 1):
        r[f"guess{i}"], r[f"guess{i}_pct"] = n, round(100 * p, 1)
    r.update(more)
    return settle(r, code, name, guesses)


def settle(r: Dict[str, object], code: str, name: str, guesses: List[Tuple[str, str, float]]) -> Dict[str, object]:
    """Set what the item really was."""
    codes = [g[0] for g in guesses[:3]]
    r["product_code"], r["product_name"] = code, name
    r["rank"] = "" if not codes else codes.index(code) + 1 if code in codes else 0
    return r


class Benchmark:
    def __init__(self, path: str):
        self.path = path
        self.rows: List[Dict[str, str]] = []
        self._waiting: List[Dict[str, object]] = []      # not on disk yet: the file is open in Excel
        try:
            with open(path, "r", encoding="utf-8-sig", newline="") as fh:
                self.rows = list(csv.DictReader(fh))
        except FileNotFoundError:
            pass
        except Exception as exc:
            log.warning("could not read %s: %s", path, exc)

    def add(self, r: Dict[str, object]) -> None:
        self.rows.append({k: str(v) for k, v in r.items()})
        self._waiting.append(r)
        self.flush()
        if r["mode"] == SALE:
            log.info("benchmark today: %s", describe(figures(self.since(0))))

    def flush(self) -> None:
        if not self._waiting:
            return
        try:
            fresh = not os.path.isfile(self.path) or os.path.getsize(self.path) == 0
            with open(self.path, "a", encoding="utf-8-sig" if fresh else "utf-8", newline="") as fh:
                w = csv.DictWriter(fh, COLUMNS, restval="", extrasaction="ignore")
                if fresh:
                    w.writeheader()
                w.writerows(self._waiting)
            self._waiting = []
        except OSError as exc:
            log.warning("%s is not writable now (%s); %d row(s) wait", self.path, exc, len(self._waiting))

    # ---- reading it
    def since(self, days: Optional[int] = None, mode: str = SALE) -> List[Dict[str, str]]:
        """Rows of the last ``days`` days before today and today itself; None = all."""
        start = "" if days is None else (dt.date.today() - dt.timedelta(days=days)).isoformat()
        return [r for r in self.rows if r.get("mode") == mode and (r.get("time") or "") >= start]


def _num(r: Dict[str, str], key: str) -> Optional[float]:
    try:
        return float(r.get(key) or "")
    except ValueError:
        return None


def figures(rows: List[Dict[str, str]]) -> Dict[str, Optional[float]]:
    """Counts, shares (0..1) and median times; None where there is nothing to measure."""
    ranks = [int(r["rank"]) for r in rows if (r.get("rank") or "") != ""]
    auto = [r for r in rows if r.get("auto") == "1"]

    def share(part: int, whole: int) -> Optional[float]:
        return part / whole if whole else None

    def mid(key: str) -> Optional[float]:
        v = [x for x in (_num(r, key) for r in rows) if x is not None]
        return median(v) if v else None

    return {"n": len(rows), "judged": len(ranks),
            "top1": share(sum(k == 1 for k in ranks), len(ranks)),
            "top3": share(sum(k > 0 for k in ranks), len(ranks)),
            "auto": share(len(auto), len(rows)),
            "auto_right": share(sum(not r.get("corrected_from") for r in auto), len(auto)),
            "model_ms": mid("model_ms"), "wait_ms": mid("settled_to_buttons_ms"), "confirm_s": mid("confirm_s")}


def describe(f: Dict[str, Optional[float]]) -> str:
    def pct(x): return "-" if x is None else f"{100 * x:.0f}%"
    def num(x, unit): return "-" if x is None else f"{x:.0f}{unit}" if unit == " ms" else f"{x:.1f}{unit}"
    return (f"{f['n']} items, first guess right {pct(f['top1'])}, in the first three {pct(f['top3'])}, "
            f"billed by itself {pct(f['auto'])} (left uncorrected {pct(f['auto_right'])}), "
            f"model {num(f['model_ms'], ' ms')}, buttons after {num(f['wait_ms'], ' ms')}, "
            f"confirmed in {num(f['confirm_s'], ' s')}")


def groups(rows: List[Dict[str, str]], key: Callable[[Dict[str, str]], str]) -> List[Tuple[str, Dict]]:
    """Figures per group, the biggest group first."""
    by: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        by.setdefault(key(r), []).append(r)
    return [(k, figures(v)) for k, v in sorted(by.items(), key=lambda kv: -len(kv[1]))]


def by_experience(rows: List[Dict[str, str]]) -> List[Tuple[str, Dict]]:
    """By how many samples of the product the model had at the time: the learning curve."""
    bands = [("0-4", 0, 5), ("5-19", 5, 20), ("20+", 20, 10 ** 9)]
    out = []
    for label, lo, hi in bands:
        part = [r for r in rows if (n := _num(r, "samples_of_product")) is not None and lo <= n < hi]
        out.append((label, figures(part)))
    return out
