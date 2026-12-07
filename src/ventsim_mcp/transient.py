"""Time-dependent contaminant transport on a steady airflow (experimental).

Each airway is a chain of well-mixed cells (tanks in series) moving air at its airflow;
junctions mix the arriving air by flow. With one cell per time step of travel the airway is
pure plug flow; fewer, larger cells add the longitudinal spreading seen in real gas clouds
(``dispersion`` picks the cell length). Sources are a release rate over a time window
(m3/s of pure gas, e.g. a fire's CO, a gas outburst) or an initial concentration filling
airways (blasting fumes at a face). Airflow is held constant over the run: a fire that
changes the airflow needs the airflow re-solved first (fire_scenario)."""
from __future__ import annotations

import numpy as np

from . import thermo, vsm

MIN_Q = 1e-3


def simulate(model: vsm.Model, flow: dict[str, float] | None = None,
             releases: list[dict] | None = None, initial_ppm: dict[str, float] | None = None,
             duration_s: float = 3600.0, dt_s: float | None = None,
             monitor: list[str] | None = None, threshold_ppm: float = 0.0,
             dispersion: float = 0.0, record_every_s: float | None = None) -> dict:
    """Run the transport. ``releases``: [{"airway": uid, "rate_m3s": gas m3/s,
    "start_s": 0, "end_s": ...}]. ``initial_ppm``: {uid: ppm at t = 0}. ``dispersion`` 0..1:
    0 = plug flow, 1 = each airway one stirred tank. Returns, for every monitored airway
    (default: those reached), the peak, its time and the time the outlet last stayed above
    ``threshold_ppm``; plus the concentration history of the monitored airways."""
    net, N = thermo._network(model, flow)
    releases = releases or []
    initial_ppm = initial_ppm or {}
    if not releases and not initial_ppm:
        raise ValueError("give releases or initial_ppm")
    if not 0.0 <= dispersion <= 1.0:
        raise ValueError("dispersion must be between 0 and 1")
    uids = [u for _r, u, _a, _b, _q in net]
    known = set(uids)
    for rel in releases:
        if str(rel.get("airway")) not in known:
            raise ValueError(f"release airway {rel.get('airway')} not in the simulated stage")
    for u in initial_ppm:
        if u not in known:
            raise ValueError(f"airway {u} not in the simulated stage")
    # travel time per airway
    tau, up, down, aq, vol = [], [], [], [], []
    for r, uid, a, b, q in net:
        Q = abs(q)
        V = max(model.num(r, "Area") * model.num(r, "Length"), 1e-6)
        u_, v_ = (a, b) if q >= 0 else (b, a)
        up.append(u_)
        down.append(v_)
        aq.append(Q)
        vol.append(V)
        tau.append(V / Q if Q > MIN_Q else np.inf)
    tau_a = np.array(tau)
    moving = np.isfinite(tau_a)
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    if dt_s is None:
        finite = tau_a[moving]
        dt_s = float(np.clip(np.percentile(finite, 5) if finite.size else 1.0, 0.5, 60.0))
    elif dt_s <= 0:
        raise ValueError("dt_s must be positive")
    steps = int(np.ceil(duration_s / dt_s))
    if steps > 200000:
        raise ValueError("too many time steps; raise dt_s or shorten duration_s")
    # cells per airway: plug flow -> tau/dt cells; dispersion shrinks the count
    ncell = np.ones(len(net), int)
    for i in np.where(moving)[0]:
        n_plug = max(1, int(tau_a[i] // dt_s))
        ncell[i] = max(1, int(round(n_plug ** (1.0 - dispersion))))
    start = np.concatenate([[0], np.cumsum(ncell)[:-1]])
    total = int(ncell.sum())
    if total > 5_000_000:
        raise ValueError("model too large for this time step; raise dt_s")
    # courant number per cell: fraction of a cell's air replaced in one step
    cr = np.zeros(total)
    cell_airway = np.repeat(np.arange(len(net)), ncell)
    for i in range(len(net)):
        if moving[i]:
            cr[start[i]:start[i] + ncell[i]] = min(1.0, aq[i] * dt_s / (vol[i] / ncell[i]))
    # upstream of each cell: previous cell, or the airway's upstream node (marked < 0)
    prev = np.arange(total) - 1
    first = start
    prev[first] = -1
    up_node = np.array(up)
    last = start + ncell - 1
    # junction mixing: node conc = sum(Q * c_last) / sum(Q) over arriving airways
    inflow = np.zeros(N)
    for i in range(len(net)):
        if moving[i]:
            inflow[down[i]] += aq[i]
    w_in = np.array([aq[i] if moving[i] else 0.0 for i in range(len(net))])
    down_a = np.array(down)
    c = np.zeros(total)
    for u, ppm in initial_ppm.items():
        i = uids.index(u)
        c[start[i]:start[i] + ncell[i]] = ppm * 1e-6
    rel = []
    for r_ in releases:
        i = uids.index(str(r_["airway"]))
        rate = float(r_["rate_m3s"])
        t0 = float(r_.get("start_s", 0.0))
        t1 = float(r_.get("end_s", duration_s))
        rel.append((i, rate, t0, t1))
    mon = [str(u) for u in monitor] if monitor else None
    if mon:
        for u in mon:
            if u not in known:
                raise ValueError(f"monitor airway {u} not in the simulated stage")
    rec_every = max(1, int(round((record_every_s or max(duration_s / 200, dt_s)) / dt_s)))
    peak = np.zeros(len(net))
    t_peak = np.zeros(len(net))
    t_above = np.full(len(net), -1.0)
    first_seen = np.full(len(net), -1.0)
    hist_t, hist = [], []
    thr = threshold_ppm * 1e-6
    for k in range(1, steps + 1):
        t = k * dt_s
        node_c = np.zeros(N)
        np.add.at(node_c, down_a, w_in * c[last])
        with np.errstate(invalid="ignore", divide="ignore"):
            node_c = np.where(inflow > 0, node_c / np.where(inflow > 0, inflow, 1), 0.0)
        upstream = np.where(prev >= 0, c[np.maximum(prev, 0)], node_c[up_node[cell_airway]])
        c = c + cr * (upstream - c)
        for i, rate, t0, t1 in rel:
            if t0 < t <= t1 + 1e-9:
                # gas spread evenly over the airway's air
                c[start[i]:start[i] + ncell[i]] += rate * dt_s / vol[i]
        np.minimum(c, 1.0, out=c)
        out_c = c[last]
        better = out_c > peak
        peak = np.where(better, out_c, peak)
        t_peak = np.where(better, t, t_peak)
        t_above = np.where(out_c > thr, t, t_above)
        first_seen = np.where((first_seen < 0) & (out_c > max(thr, 1e-9)), t, first_seen)
        if k % rec_every == 0 or k == steps:
            hist_t.append(round(t, 1))
            hist.append(out_c.copy())
    reached = [i for i in range(len(net)) if peak[i] > max(thr, 1e-9)]
    show = [uids.index(u) for u in mon] if mon else sorted(reached, key=lambda i: -peak[i])[:20]
    rows = {uids[i]: net[i][0] for i in range(len(net))}
    airways = []
    for i in show:
        u = uids[i]
        clear = t_above[i]
        airways.append({"Unique No": u, "Branch Name": model.value(rows[u], "Branch Name"),
                        "peak_ppm": round(float(1e6 * peak[i]), 2), "peak_at_s": round(float(t_peak[i]), 1),
                        "first_above_s": round(float(first_seen[i]), 1) if first_seen[i] >= 0 else None,
                        "last_above_threshold_s": round(float(clear), 1) if clear >= 0 else None,
                        "still_above_at_end": bool(c[last[i]] > thr) if threshold_ppm else None})
    H = np.array(hist) if hist else np.zeros((0, len(net)))
    history = {uids[i]: [round(1e6 * float(x), 2) for x in H[:, i]] for i in show}
    above_end = int(np.sum(c[last] > thr)) if threshold_ppm else None
    all_clear = float(t_above.max()) if threshold_ppm and t_above.max() >= 0 else None
    return {"duration_s": duration_s, "dt_s": round(dt_s, 3), "cells": total,
            "airways_reached": len(reached), "threshold_ppm": threshold_ppm,
            "airways_above_threshold_at_end": above_end,
            "all_below_threshold_after_s": (None if above_end else all_clear),
            "airways": airways, "history_time_s": hist_t, "history_ppm": history,
            "note": "steady airflow, mixing at junctions, tanks-in-series along airways; no "
                    "buoyancy or layering, no gas density effect on airflow"}


def blast_clearance(model: vsm.Model, face_airways: list[str], fume_m3: float,
                    threshold_ppm: float, flow: dict[str, float] | None = None,
                    max_s: float = 4 * 3600.0, dispersion: float = 0.3,
                    dt_s: float | None = None) -> dict:
    """Re-entry time after blasting: ``fume_m3`` of gas (e.g. CO from the explosive mass x
    its fume factor) fills the face airways at t = 0, then the network is run until every
    airway is below ``threshold_ppm`` (or ``max_s``)."""
    rows = {model.value(r, "Unique No"): r for r in model.rows()}
    vol = 0.0
    for u in face_airways:
        if u not in rows:
            raise ValueError(f"airway {u} not in the model")
        vol += model.num(rows[u], "Area") * model.num(rows[u], "Length")
    if vol <= 0:
        raise ValueError("face airways have no volume")
    ppm = min(1e6, 1e6 * fume_m3 / vol)
    r = simulate(model, flow, initial_ppm={u: ppm for u in face_airways}, duration_s=max_s,
                 dt_s=dt_s, threshold_ppm=threshold_ppm, dispersion=dispersion)
    r["initial_face_ppm"] = round(ppm, 1)
    r["re_entry_after_s"] = r["all_below_threshold_after_s"]
    r["re_entry_after_min"] = (round(r["re_entry_after_s"] / 60, 1)
                               if r["re_entry_after_s"] is not None else None)
    if r["re_entry_after_s"] is None:
        r["note"] += f"; still above {threshold_ppm} ppm after {max_s} s"
    return r
