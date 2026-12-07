"""Compare survey measurements (VentLOG export, spreadsheet, hand readings) with the model.

Experimental. The model side is the airflow saved in the file (what Ventsim last solved);
measurements are matched by Unique No. Airflow direction is compared only when the
measurement carries a sign."""
from __future__ import annotations

import csv
import math
import os

from . import vsm

MAX_CSV_BYTES = 32 * 1024 * 1024

_ID_COLS = ("unique no", "unique_no", "uid", "airway", "id")
_Q_COLS = ("quantity", "airflow", "airflow_m3s", "q", "measured", "measured_m3s")
_V_COLS = ("velocity", "velocity_m3s", "velocity_ms", "v")


def read_csv(path: str) -> dict[str, float]:
    """Read measurements from a CSV with an airway column (Unique No / uid / airway) and an
    airflow column (Quantity / airflow / q, m3/s) or a velocity column (velocity / v, m/s;
    converted with the airway's area later, marked by a 'v:' prefix in the key)."""
    if os.path.getsize(path) > MAX_CSV_BYTES:
        raise ValueError(f"measurement CSV exceeds maximum allowed size ({MAX_CSV_BYTES} bytes)")
    with open(path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.DictReader(f, dialect=dialect))
    if not rows:
        raise ValueError("no rows in the measurement file")
    cols = {c.strip().lower(): c for c in rows[0] if c}
    idc = next((cols[c] for c in _ID_COLS if c in cols), None)
    qc = next((cols[c] for c in _Q_COLS if c in cols), None)
    vc = next((cols[c] for c in _V_COLS if c in cols), None)
    if idc is None or (qc is None and vc is None):
        raise ValueError("need an airway column (Unique No) and an airflow or velocity column; "
                         f"found {list(rows[0])}")
    out: dict[str, float] = {}
    for r in rows:
        uid = (r.get(idc) or "").strip()
        raw = (r.get(qc) if qc else None) or ""
        key = uid
        if not raw.strip() and vc:
            raw, key = r.get(vc) or "", "v:" + uid
        if not uid or not raw.strip():
            continue
        out[key] = float(raw.replace(",", ".")) if raw.count(",") == 1 and "." not in raw \
            else float(raw)
    return out


def compare(model: vsm.Model, measured: dict[str, float], tolerance_pct: float = 10.0,
            min_airflow: float = 0.5) -> dict:
    """Deviation of each measurement from the model airflow. Keys are Unique No (airflow,
    m3/s) or 'v:<Unique No>' (velocity, m/s, turned into airflow with the airway's area).
    An airway is flagged when the deviation exceeds tolerance_pct of the larger of the two
    values, or min_airflow m3/s for small flows, whichever is greater."""
    rows = {model.value(r, "Unique No"): r for r in model.rows()}
    out, missing, flagged = [], [], 0
    sq = 0.0
    for key, val in measured.items():
        uid = key[2:] if key.startswith("v:") else key
        r = rows.get(uid)
        if r is None:
            missing.append(uid)
            continue
        area = model.num(r, "Area")
        meas = val * area if key.startswith("v:") else val
        mq = model.num(r, "Quantity")
        diff = abs(meas) - abs(mq)
        ref = max(abs(meas), abs(mq))
        pct = 100 * diff / ref if ref else 0.0
        limit = max(tolerance_pct / 100 * ref, min_airflow)
        bad = abs(diff) > limit
        reversed_ = meas < 0 < mq or mq < 0 < meas
        flagged += bad or reversed_
        sq += (diff / ref) ** 2 if ref else 0.0
        out.append({"Unique No": uid, "Branch Name": model.value(r, "Branch Name"),
                    "measured_m3s": round(abs(meas), 3), "model_m3s": round(abs(mq), 3),
                    "difference_m3s": round(diff, 3), "difference_pct": round(pct, 1),
                    "outside_tolerance": bool(bad), "direction_reversed": bool(reversed_)})
    out.sort(key=lambda d: -abs(d["difference_pct"]))
    n = len(out)
    tm = sum(d["measured_m3s"] for d in out)
    tq = sum(d["model_m3s"] for d in out)
    return {"compared": n, "flagged": flagged, "not_in_model": missing,
            "rms_rel_error_pct": round(100 * math.sqrt(sq / n), 2) if n else None,
            "measured_total_m3s": round(tm, 3), "model_total_m3s": round(tq, 3),
            "airways": out,
            "note": "model = airflow saved in the file; to fit resistances to these readings "
                    "pass the same measurements to calibrate_airflow"}
