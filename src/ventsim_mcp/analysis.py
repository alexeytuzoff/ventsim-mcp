"""Analysis tools from Ventsim's analysis menu: shortest path, resistance sensitivity,
goal seek and steady-state radon. Experimental; each states what it approximates."""
from __future__ import annotations

import heapq
import math
import random

import numpy as np

from . import solver, thermo, vsm

RADON_DECAY = 2.1e-6  # 1/s, Rn-222 (3.82 day half-life); decay along an airway neglected


def _angle_deg(model: vsm.Model, r: list[str]) -> float:
    dx = model.num(r, "X2") - model.num(r, "X1")
    dy = model.num(r, "Y2") - model.num(r, "Y1")
    dz = model.num(r, "Z2") - model.num(r, "Z1")
    h = math.hypot(dx, dy)
    return 90.0 if h == 0 and dz else math.degrees(math.atan2(abs(dz), h))


def shortest_path(model: vsm.Model, src: str, dst: str, weight: str = "distance",
                  mode: str = "any", max_angle_deg: float = 30.0,
                  min_area_m2: float = 0.0) -> dict:
    """Shortest route between two airways (through their nearest ends) over the simulated
    stage. weight: 'distance' (Length), 'resistance' (Resistance Total) or 'hops'.
    mode: 'any'; 'horizontal' (only airways inclined less than max_angle_deg, Ventsim's
    Shortest Horizontal uses 30 deg); 'follow_airflow' (only along the airflow direction).
    min_area_m2 leaves out smaller airways (e.g. vent ducts, as Shortest Distance does)."""
    if weight not in ("distance", "resistance", "hops"):
        raise ValueError("weight must be distance, resistance or hops")
    if mode not in ("any", "horizontal", "follow_airflow"):
        raise ValueError("mode must be any, horizontal or follow_airflow")
    net, _N = thermo._network(model, None)
    info = {uid: (r, a, b) for r, uid, a, b, _q in net}
    if src not in info or dst not in info:
        raise ValueError("source or destination airway is not in the simulated stage")
    adj: dict[int, list] = {}
    for r, uid, a, b, q in net:
        if uid not in (src, dst):
            if mode == "horizontal" and _angle_deg(model, r) >= max_angle_deg:
                continue
            if min_area_m2 and model.num(r, "Area") < min_area_m2:
                continue
        if weight == "distance":
            w = model.num(r, "Length")
        elif weight == "resistance":
            w = model.num(r, "Resistance Total")
        else:
            w = 1.0
        w = max(w, 1e-9)
        if mode == "follow_airflow":
            u_, v_ = (a, b) if q >= 0 else (b, a)
            adj.setdefault(u_, []).append((v_, w, uid))
            continue
        adj.setdefault(a, []).append((b, w, uid))
        adj.setdefault(b, []).append((a, w, uid))
    _rs, sa, sb = info[src]
    _rd, da, db = info[dst]
    dist: dict[int, float] = {}
    prev: dict[int, tuple[int, str]] = {}
    heap: list[tuple[float, int]] = []
    for n in (sa, sb):
        dist[n] = 0.0
        heapq.heappush(heap, (0.0, n))
    targets = {da, db}
    end = None
    while heap:
        d, n = heapq.heappop(heap)
        if d > dist.get(n, math.inf):
            continue
        if n in targets:
            end = n
            break
        for m, w, uid in adj.get(n, []):
            nd = d + w
            if nd < dist.get(m, math.inf):
                dist[m] = nd
                prev[m] = (n, uid)
                heapq.heappush(heap, (nd, m))
    if end is None:
        raise ValueError("no route between the two airways")
    path: list[str] = []
    n = end
    while n in prev:
        p, uid = prev[n]
        path.append(uid)
        n = p
    path.reverse()
    seq = [src] + [u for u in path if u not in (src, dst)] + [dst]
    seq = list(dict.fromkeys(seq))
    length = sum(model.num(info[u][0], "Length") for u in seq)
    resistance = sum(model.num(info[u][0], "Resistance Total") for u in seq)
    return {"weight": weight, "mode": mode, "airways": seq, "count": len(seq),
            "length_m": round(length, 2), "resistance_sum": round(resistance, 6),
            "note": "shortest by the chosen weight over airway ends; ducts are told apart "
                    "only by min_area_m2"}


def sensitivity(model: vsm.Model, targets: list[str] | None = None, runs: int = 100,
                spread_pct: float = 10.0, seed: int = 1) -> dict:
    """Monte Carlo on resistances: each airway's resistance is multiplied by a uniform
    factor in 1 +/- spread_pct %, the network re-solved, and the flow statistics reported.
    Confidence is the share of runs whose flow lies within 5 % of the mean."""
    if runs < 2 or runs > 1000:
        raise ValueError("runs must be between 2 and 1000")
    if not (0 < spread_pct < 100):
        raise ValueError("spread_pct must be between 0 and 100 (exclusive)")
    rng = random.Random(seed)
    base = solver.solve(model)
    uids = list(base["uid"])
    tgt = targets or uids[:]
    for t in tgt:
        if t not in uids:
            raise ValueError(f"airway {t} is not in the simulated stage")
    samples: dict[str, list[float]] = {t: [] for t in tgt}
    for _ in range(runs):
        scale = {u: 1.0 + rng.uniform(-spread_pct, spread_pct) / 100.0 for u in uids}
        s = solver.solve(model, resistance_scale=scale)
        q = dict(zip(s["uid"], map(float, s["Q"])))
        for t in tgt:
            samples[t].append(abs(q[t]))
    out = {}
    for t in tgt:
        arr = np.array(samples[t])
        mean = float(arr.mean())
        std = float(arr.std(ddof=1))
        within = float(np.mean(np.abs(arr - mean) <= 0.05 * abs(mean))) if mean else 0.0
        out[t] = {"mean_m3s": round(mean, 4), "std_m3s": round(std, 4),
                  "deviation_pct": round(100 * std / mean, 2) if mean else None,
                  "min_m3s": round(float(arr.min()), 4), "max_m3s": round(float(arr.max()), 4),
                  "confidence_within_5pct": round(100 * within, 1)}
    return {"runs": runs, "spread_pct": spread_pct, "seed": seed, "airways": out,
            "note": "uniform resistance perturbation; Ventsim's own distribution and its "
                    "'Direction Confidence' are not reproduced"}


def goal_seek(model: vsm.Model, fan_uid: str, target_uid: str, target_m3s: float,
              speed_min: float = 20.0, speed_max: float = 200.0, tol: float = 0.01,
              max_iter: int = 30) -> dict:
    """Find the fan speed (% of curve speed) that gives ``target_m3s`` in airway
    ``target_uid``, by bisection. Flow is assumed to change monotonically with speed over
    the bracket."""
    def flow(speed: float) -> float:
        s = solver.solve(model, fan_speed={fan_uid: speed})
        return abs(dict(zip(s["uid"], map(float, s["Q"])))[target_uid])

    lo, hi = speed_min, speed_max
    f_lo, f_hi = flow(lo), flow(hi)
    if not (min(f_lo, f_hi) <= target_m3s <= max(f_lo, f_hi)):
        raise ValueError(f"target {target_m3s} m3/s is outside the flow range "
                         f"{min(f_lo, f_hi):.3f}-{max(f_lo, f_hi):.3f} m3/s over speeds "
                         f"{speed_min}-{speed_max}%")
    rising = f_hi > f_lo
    it, mid, f_mid = 0, lo, f_lo
    for it in range(1, max_iter + 1):
        mid = 0.5 * (lo + hi)
        f_mid = flow(mid)
        if abs(f_mid - target_m3s) <= tol:
            break
        if (f_mid < target_m3s) == rising:
            lo = mid
        else:
            hi = mid
    return {"fan": fan_uid, "target_airway": target_uid, "target_m3s": target_m3s,
            "speed_pct": round(mid, 3), "achieved_m3s": round(f_mid, 4), "iterations": it,
            "converged": abs(f_mid - target_m3s) <= tol,
            "note": "result is not saved to the model; apply it with edit_airways (Fan Speed)"}


# Radon progeny (short-lived daughters). Half-lives: DDEP / NNDC (Po-218 3.098 min,
# Pb-214 26.8 min, Bi-214 19.9 min; Po-214 164 us follows Bi-214). Rn-222 (3.82 d) decay is
# neglected over ventilation residence times.
_PROGENY_HALF_LIFE_MIN = (3.098, 26.8, 19.9)
# Equilibrium-equivalent concentration weights (EEC = sum w_i C_i), from the potential
# alpha energy of each daughter (UNSCEAR 2000, Annex B; ICRP 65).
_EEC_WEIGHTS = (0.105, 0.516, 0.379)
BQ_M3_EEC_PER_WL = 3700.0          # 1 WL = 1.3e5 MeV/l = 2.08e-5 J/m3 ~ 3700 Bq/m3 EEC
MJ_M3_PER_BQ_M3_EEC = 5.56e-6      # PAEC of 1 Bq/m3 EEC, mJ/m3 (ICRP 65 / ICRP 137)
HOURS_PER_WLM = 170.0              # 1 WLM = 1 WL for 170 h
ICRP137_MSV_PER_MJ_H_M3 = 3.0      # ICRP 137 (2017) dose coefficient, mines and most workplaces


def progeny_ratios(age_s: float) -> tuple[float, float, float]:
    """Activity of Po-218, Pb-214 and Bi-214 as a fraction of the radon activity after radon
    has been in the air for ``age_s`` seconds with no progeny at the start (Bateman ingrowth,
    no plate-out or removal)."""
    from scipy.linalg import expm
    if age_s <= 0:
        return 0.0, 0.0, 0.0
    lam = [math.log(2) / (h * 60.0) for h in _PROGENY_HALF_LIFE_MIN]
    # state [A1, A2, A3, A_Rn]; dA_i/dt = lam_i (A_{i-1} - A_i), A_Rn constant
    M = np.zeros((4, 4))
    M[0, 3], M[0, 0] = lam[0], -lam[0]
    M[1, 0], M[1, 1] = lam[1], -lam[1]
    M[2, 1], M[2, 2] = lam[2], -lam[2]
    x = expm(M * age_s) @ np.array([0.0, 0.0, 0.0, 1.0])
    return float(x[0]), float(x[1]), float(x[2])


def equilibrium_factor(age_s: float) -> float:
    """Equilibrium factor F = EEC / C_Rn for air of a given radon age."""
    return sum(w * a for w, a in zip(_EEC_WEIGHTS, progeny_ratios(age_s)))


def radon_dose(eec_bq_m3: float, hours_per_year: float = 2000.0,
               msv_per_mj_h_m3: float = ICRP137_MSV_PER_MJ_H_M3) -> dict:
    """Working level, WLM per year and effective dose (mSv/year) from an EEC in Bq/m3."""
    wl = eec_bq_m3 / BQ_M3_EEC_PER_WL
    exposure = eec_bq_m3 * MJ_M3_PER_BQ_M3_EEC * hours_per_year  # mJ h/m3
    return {"wl": wl, "wlm_year": wl * hours_per_year / HOURS_PER_WLM,
            "msv_year": exposure * msv_per_mj_h_m3}


def radon_steady(model: vsm.Model, surface_bq_s_m2: dict[str, float] | None = None,
                 point_bq_s: dict[str, float] | None = None, hours_per_year: float = 2000.0,
                 msv_per_mj_h_m3: float = ICRP137_MSV_PER_MJ_H_M3) -> dict:
    """Steady-state radon in every airway: surface exhalation (Bq/s/m2 over the airway's
    wall area Perimeter x Length) plus point sources (Bq/s), carried by the airflow and
    mixed at junctions. Concentration in Bq/m3 and pCi/l (1 pCi/l = 37 Bq/m3). Radon decay
    along an airway is neglected (transit times are minutes).

    Progeny: the air age (residence time since intake, volume/flow accumulated along the
    path, flow-weighted at junctions) at each airway's exit gives the progeny ingrowth
    (Bateman, fresh air without progeny) and the equilibrium factor F. EEC = F x C_Rn,
    working level WL = EEC / 3700, effective dose with the ICRP 137 coefficient
    (3 mSv per mJ h/m3, ~10 mSv/WLM) over ``hours_per_year`` occupancy. Radon picked up late
    in the path has had less ingrowth than the air age suggests, and plate-out on walls is
    not modelled, so F (and the dose) is an upper estimate."""
    net, N = thermo._network(model, None)
    src_bq: dict[str, float] = {}
    for r, uid, _a, _b, _q in net:
        s = 0.0
        if surface_bq_s_m2 and uid in surface_bq_s_m2:
            s += surface_bq_s_m2[uid] * model.num(r, "Perimeter") * model.num(r, "Length")
        if point_bq_s and uid in point_bq_s:
            s += point_bq_s[uid]
        if s:
            src_bq[uid] = s
    links, age_links, info = [], [], []
    for r, uid, a, b, q in net:
        u, v = (a, b) if q >= 0 else (b, a)
        aq = abs(q)
        s = src_bq.get(uid, 0.0)
        inc = s / aq if aq > thermo.MIN_MASSFLOW and s else 0.0
        vol = model.num(r, "Area") * model.num(r, "Length")
        t = vol / aq if aq > thermo.MIN_MASSFLOW else 0.0
        links.append((u, v, aq, inc))
        age_links.append((u, v, aq, t))
        info.append((uid, u, aq, inc, t))
    C = thermo._mix(N, links, {}, 0.0)
    age = thermo._mix(N, age_links, {}, 0.0)
    out = {}
    for uid, u, aq, inc, t in info:
        c = float(C[u]) + inc
        age_s = float(age[u]) + t
        f = equilibrium_factor(age_s)
        eec = f * c
        d = radon_dose(eec, hours_per_year, msv_per_mj_h_m3)
        out[uid] = {"bq_m3": round(c, 3), "pci_l": round(c / 37.0, 4), "airflow_m3s": round(aq, 4),
                    "air_age_min": round(age_s / 60.0, 3), "equilibrium_factor": round(f, 4),
                    "eec_bq_m3": round(eec, 3), "wl": round(d["wl"], 5),
                    "wlm_year": round(d["wlm_year"], 4), "msv_year": round(d["msv_year"], 3)}
    vals = out.values()
    return {"airways": out, "max_bq_m3": max((d["bq_m3"] for d in vals), default=0.0),
            "max_wl": max((d["wl"] for d in vals), default=0.0),
            "max_msv_year": max((d["msv_year"] for d in vals), default=0.0),
            "hours_per_year": hours_per_year, "msv_per_mj_h_m3": msv_per_mj_h_m3,
            "note": "steady state, well mixed at junctions; progeny from air age (Bateman, no "
                    "plate-out, radon assumed present from intake: F is an upper estimate); "
                    "dose ICRP 137, 1 WL = 3700 Bq/m3 EEC, 1 WLM = 170 WL h"}


def goal_seek_regulator(model: vsm.Model, regulator_uid: str, target_uid: str,
                        target_m3s: float | None = None, target_velocity: float | None = None,
                        target_pressure_pa: float | None = None, factor_min: float = 0.01, factor_max: float = 1e4, tol: float = 0.01,
                        max_iter: int = 60) -> dict:
    """Resistance factor on one airway (regulator, door, damper, or an airway being
    resized) that gives the target airflow, or the target velocity (m/s, times the
    airway's area), in another airway (Ventsim's Goal Seek, resistance mode). Bisection on
    log(factor); flow is assumed monotonic in the factor over the bracket."""
    if sum(x is not None for x in (target_m3s, target_velocity, target_pressure_pa)) != 1:
        raise ValueError("give exactly one of target_m3s, target_velocity, target_pressure_pa")
    base = solver.solve(model)
    uids = list(base["uid"])
    for u in (regulator_uid, target_uid):
        if u not in uids:
            raise ValueError(f"airway {u} is not in the simulated stage")
    k = uids.index(target_uid)
    row = next(r for r in model.rows() if model.value(r, "Unique No") == target_uid)
    if target_velocity is not None:
        target_m3s = abs(target_velocity) * model.num(row, "Area")
    pressure = target_pressure_pa is not None
    target = abs(float(target_pressure_pa if pressure else target_m3s))
    tol_ = tol * 10 if pressure else tol

    def flow(log_f: float) -> float:
        s = solver.solve(model, resistance_scale={regulator_uid: 10 ** log_f})
        q = float(s["Q"][k])
        if pressure:  # frictional / regulator pressure drop across the target airway
            return abs(s["branches"][k][2] * q * q)
        return abs(q)

    lo, hi = math.log10(factor_min), math.log10(factor_max)
    f_lo, f_hi = flow(lo), flow(hi)
    if not (min(f_lo, f_hi) <= target <= max(f_lo, f_hi)):
        unit = "Pa" if pressure else "m3/s"
        raise ValueError(f"target {target:.3f} {unit} is outside the range "
                         f"{min(f_lo, f_hi):.3f}-{max(f_lo, f_hi):.3f} {unit} for resistance "
                         f"factors {factor_min}-{factor_max}")
    rising = f_hi > f_lo
    it, mid, f_mid = 0, lo, f_lo
    for it in range(1, max_iter + 1):
        mid = 0.5 * (lo + hi)
        f_mid = flow(mid)
        if abs(f_mid - target) <= tol_:
            break
        if (f_mid < target) == rising:
            lo = mid
        else:
            hi = mid
    factor = 10 ** mid
    rrow = next(r for r in model.rows() if model.value(r, "Unique No") == regulator_uid)
    r0 = model.num(rrow, "Resistance Total")
    unit = "pa" if pressure else "m3s"
    return {"regulator": regulator_uid, "target_airway": target_uid,
            f"target_{unit}": round(target, 4), f"achieved_{unit}": round(f_mid, 4),
            "resistance_factor": round(factor, 5), "resistance_before": r0,
            "resistance_after": round(r0 * factor, 6), "iterations": it,
            "converged": abs(f_mid - target) <= tol_,
            "note": "not saved; apply with edit_airways (kFactor or Resistance) and confirm in "
                    "Ventsim. A factor below 1 means the airway must be opened up"}


def heat_sensitivity(model: vsm.Model, targets: list[str] | None = None, runs: int = 50,
                     spread_pct: float = 20.0, seed: int = 1) -> dict:
    """Monte Carlo on heat: each airway's heat input (as simulate_heat reads it) is
    multiplied by a uniform factor in 1 +/- spread_pct %, temperatures re-mixed, and the
    leaving wet and dry bulb statistics reported for the target airways (default: the 20
    hottest by wet bulb). Airflow is held."""
    if runs < 2 or runs > 1000:
        raise ValueError("runs must be between 2 and 1000")
    rng = random.Random(seed)
    base = thermo.temperatures(model)
    uids = [u for u, d in base.items() if d["heat_kw"]]
    tgt = targets or sorted((u for u, d in base.items() if d["massflow"] > 0.5),
                            key=lambda u: -base[u]["wb_out"])[:20]
    for t in tgt:
        if t not in base:
            raise ValueError(f"airway {t} is not in the simulated stage")
    wb: dict[str, list[float]] = {t: [] for t in tgt}
    db: dict[str, list[float]] = {t: [] for t in tgt}
    for _ in range(runs):
        extra = {u: base[u]["heat_kw"] * rng.uniform(-spread_pct, spread_pct) / 100.0
                 for u in uids}
        t_ = thermo.temperatures(model, None, extra)
        for t in tgt:
            wb[t].append(t_[t]["wb_out"])
            db[t].append(t_[t]["t_out"])
    out = {}
    for t in tgt:
        w, d = np.array(wb[t]), np.array(db[t])
        out[t] = {"wet_bulb_mean_C": round(float(w.mean()), 2),
                  "wet_bulb_std_C": round(float(w.std(ddof=1)), 3),
                  "wet_bulb_range_C": [round(float(w.min()), 2), round(float(w.max()), 2)],
                  "dry_bulb_mean_C": round(float(d.mean()), 2),
                  "dry_bulb_std_C": round(float(d.std(ddof=1)), 3)}
    return {"runs": runs, "spread_pct": spread_pct, "heat_sources": len(uids), "airways": out,
            "note": "uniform perturbation of every heat input, airflow fixed"}
