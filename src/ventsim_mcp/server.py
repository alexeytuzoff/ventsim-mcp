"""MCP server exposing Ventsim .vsm model files to an AI assistant."""
from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
import copy
import csv
import io
import json
import math
import os
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from . import checks, optimize, calib, design, edit, escape, render, solver, thermo, vsm

MAX_CACHE_MODELS = 16
WRITE_TOOLS = frozenset({
    "render_network", "export_csv", "edit_airways", "fix_model",
    "add_airways", "write_results", "import_dxf", "export_dxf",
})
_READ_ONLY_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False,
)
_WRITE_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False,
)
_TOOL_FUNCS: dict[str, object] = {}


class _VentsimFastMCP(FastMCP):
    """FastMCP subclass attaching read-only/write ToolAnnotations automatically."""

    def tool(self, *args, **kwargs):
        base_tool = super().tool

        def decorator(fn):
            is_write = fn.__name__ in WRITE_TOOLS
            opts = dict(kwargs)
            opts.setdefault("annotations", _WRITE_ANNOTATIONS if is_write else _READ_ONLY_ANNOTATIONS)
            _TOOL_FUNCS[fn.__name__] = fn
            return base_tool(*args, **opts)(fn)

        return decorator


mcp = _VentsimFastMCP("ventsim")

_cache: OrderedDict[str, tuple[float, vsm.Model]] = OrderedDict()


def _parse_bool_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _parse_roots_env() -> tuple[Path, ...]:
    raw = os.environ.get("VENTSIM_ALLOWED_ROOTS", "").strip()
    if not raw:
        return ()
    return tuple(Path(os.path.realpath(os.path.expanduser(p))) for p in raw.split(os.pathsep) if p.strip())


_ALLOW_WRITE: bool = _parse_bool_env("VENTSIM_ALLOW_WRITE")
_ALLOWED_ROOTS: tuple[Path, ...] = _parse_roots_env()


def _sync_mcp_tools() -> None:
    """Expose write tools on the MCP server only when write mode is enabled."""
    for name in sorted(WRITE_TOOLS):
        fn = _TOOL_FUNCS.get(name)
        if fn is None:
            continue
        if _ALLOW_WRITE:
            try:
                mcp.remove_tool(name)
            except Exception:
                pass
            mcp.add_tool(fn, annotations=_WRITE_ANNOTATIONS)
        else:
            try:
                mcp.remove_tool(name)
            except Exception:
                pass


def configure(*, allow_write: bool | None = None,
              allowed_roots: list[str] | tuple[str, ...] | None = None) -> None:
    """Configure runtime write policy and optional allowed root directories."""
    global _ALLOW_WRITE, _ALLOWED_ROOTS
    if allow_write is not None:
        _ALLOW_WRITE = bool(allow_write)
    if allowed_roots is not None:
        _ALLOWED_ROOTS = tuple(
            Path(os.path.realpath(os.path.expanduser(str(r)))) for r in allowed_roots if str(r).strip()
        )
    _sync_mcp_tools()


def _require_write() -> None:
    if not _ALLOW_WRITE:
        raise PermissionError(
            "write tools are disabled in read-only mode; pass --allow-write or set VENTSIM_ALLOW_WRITE=1"
        )


def _check_allowed_roots(resolved: Path) -> None:
    if not _ALLOWED_ROOTS:
        return
    norm_target = Path(os.path.normcase(str(resolved)))
    if not any(norm_target.is_relative_to(Path(os.path.normcase(str(root)))) for root in _ALLOWED_ROOTS):
        raise PermissionError(f"path {resolved} is outside allowed root(s)")


def _resolve_read_path(path: str) -> str:
    if not isinstance(path, str) or not path.strip() or "\x00" in path:
        raise ValueError("invalid file path")
    real = Path(os.path.realpath(os.path.abspath(os.path.expanduser(path))))
    _check_allowed_roots(real)
    return str(real)


def _resolve_write_path(src_path: str | None, out_path: str,
                        allowed_exts: tuple[str, ...]) -> tuple[str | None, str]:
    _require_write()
    if not isinstance(out_path, str) or not out_path.strip() or "\x00" in out_path:
        raise ValueError("invalid output file path")
    src = _resolve_read_path(src_path) if src_path is not None else None
    expanded = os.path.abspath(os.path.expanduser(out_path))
    if not any(expanded.lower().endswith(ext) for ext in allowed_exts):
        raise ValueError(f"out_path must end with {' or '.join(allowed_exts)}")
    parent = Path(os.path.realpath(os.path.dirname(expanded) or "."))
    dst = parent / os.path.basename(expanded)
    _check_allowed_roots(parent)
    _check_allowed_roots(dst)
    dst_str = str(dst)
    if src is not None and os.path.normcase(os.path.realpath(dst_str)) == os.path.normcase(src):
        raise ValueError("out_path must differ from the source file")
    if os.path.lexists(dst_str):
        raise ValueError("out_path already exists; choose a new file name")
    return src, dst_str


def _write_new_text(dst: str, text: str, *, encoding: str = "utf-8",
                    newline: str | None = None) -> None:
    flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL
             | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    fd = os.open(dst, flags, 0o666)
    with os.fdopen(fd, "w", encoding=encoding, newline=newline) as f:
        f.write(text)


def _csv_safe_cell(value: str) -> str:
    """Neutralize spreadsheet formula prefixes while preserving negative numeric values."""
    s = str(value)
    stripped = s.lstrip(" ")
    if not stripped:
        return s
    first = stripped[0]
    if first in ("=", "+", "@", "\t", "\r"):
        return "'" + s
    if first == "-":
        try:
            v = float(stripped)
            if math.isfinite(v):
                return s
        except ValueError:
            pass
        return "'" + s
    return s


# SI value * factor = imperial value (US mining practice)
_FT, _INWG = 3.28084, 0.00401463
IMPERIAL = {
    "Quantity": (2118.88, "cfm"), "Velocity m/s": (196.85, "fpm"),
    **{c + s: (_FT, "ft") for c in "XYZ" for s in "12"},
    "Width": (_FT, "ft"), "Height": (_FT, "ft"), "Length": (_FT, "ft"),
    "Perimeter": (_FT, "ft"), "Area": (10.7639, "ft2"),
    "Pressure Branch": (_INWG, "in. w.g."), "Pressure Fan": (_INWG, "in. w.g."),
    "Static Pressure": (_INWG, "in. w.g."), "Fan Power": (1.34102, "hp"),
    "Resistance Total": (_INWG / 2118.88 ** 2 * 1e10, "in. w.g. per (100 kcfm)^2"),
}


def _to_units(w: dict, units: str) -> dict:
    u = (units or "SI").lower()
    if u in ("si", "metric"):
        return w
    if u != "imperial":
        raise ValueError("units must be 'SI' or 'imperial'")
    out = dict(w)
    for k, (f, _u) in IMPERIAL.items():
        if isinstance(out.get(k), (int, float)) and not isinstance(out.get(k), bool):
            out[k] = round(out[k] * f, 4)
    if "Velocity m/s" in out:
        out["Velocity fpm"] = out.pop("Velocity m/s")
    out["units"] = "imperial: Quantity cfm, Velocity fpm, lengths ft, Area ft2, pressures in. w.g., Fan Power hp"
    return out


def _load(path: str, stage: int | None = None) -> vsm.Model:
    path = _resolve_read_path(path)
    mtime = os.path.getmtime(path)
    hit = _cache.get(path)
    if hit and hit[0] == mtime:
        _cache.move_to_end(path)
        model = hit[1]
    else:
        model = vsm.parse(path)
        _cache[path] = (mtime, model)
        _cache.move_to_end(path)
        while len(_cache) > MAX_CACHE_MODELS:
            _cache.popitem(last=False)
    if stage is None:
        return model
    present = {k for b in vsm._stage_bits(model) for k in range(31) if b >> k & 1}
    if int(stage) not in present:
        raise ValueError(f"stage {stage} not in the model (stages: {sorted(present)}; see list_stages)")
    view = copy.copy(model)  # shares the lines, own stage choice
    view.__dict__ = dict(model.__dict__)
    view.__dict__["_active_stage"] = int(stage)
    return view


@mcp.tool()
def model_summary(path: str) -> dict:
    """Summarise a Ventsim .vsm file: title, version, airway/fan counts, total length."""
    return vsm.summary(_load(path))


@mcp.tool()
def list_airways(
    path: str,
    name_contains: str = "",
    min_velocity: float | None = None,
    sort_by: str = "Unique No",
    descending: bool = False,
    limit: int = 50,
    units: str = "SI",
) -> list[dict]:
    """List airways. Filter by name/notes text or minimum velocity (m/s); sort by any
    returned field (e.g. 'Quantity', 'Length', 'Velocity m/s', 'Pressure Branch').
    units='imperial' returns cfm, fpm, ft, ft2, in. w.g. and hp (filters stay in SI)."""
    ws = vsm.airways(_load(path))
    if name_contains:
        s = name_contains.lower()
        ws = [w for w in ws if s in (w["Branch Name"] + " " + w["Notes"]).lower()]
    if min_velocity is not None:
        ws = [w for w in ws if (w["Velocity m/s"] or 0) >= min_velocity]
    if ws and sort_by not in ws[0]:
        raise ValueError(f"sort_by must be one of {list(ws[0])}")

    def key(w):
        v = w[sort_by]
        return (v is None, v if v is not None else 0)

    if sort_by != "Unique No" or descending:
        ws.sort(key=key, reverse=descending)
    return [_to_units(w, units) for w in ws[: max(1, min(limit, 500))]]


@mcp.tool()
def get_airway(path: str, unique_no: str) -> dict:
    """Every column of one airway (by 'Unique No'), including heat and gas fields."""
    m = _load(path)
    for r in m.rows():
        if m.value(r, "Unique No") == str(unique_no):
            return {c: r[i] for i, c in enumerate(m.columns) if c and i < len(r) and r[i] != ""}
    raise ValueError(f"no airway with Unique No {unique_no}")


@mcp.tool()
def list_fans(path: str) -> list[dict]:
    """Airways that carry a fan, with duty airflow, fan pressure and power."""
    return vsm.fans(_load(path))


@mcp.tool()
def check_flow_balance(path: str, tolerance: float = 0.5, limit: int = 30) -> dict:
    """Mass-balance check of simulated airflow at every junction (mass flow expressed as
    m3/s of standard 1.2 kg/m3 air when the file has it, else volume flow).

    Only airways of the simulated stage are used. Junctions are found by matching airway
    end coordinates. Nodes touched by a single
    airway (portals, dead ends) are skipped. A large imbalance usually means the model
    needs to be re-simulated, contains recirculation fans, or has disconnected nodes."""
    m = _load(path)
    net: dict[int, float] = defaultdict(float)
    deg: dict[int, int] = defaultdict(int)
    where: dict[int, tuple] = {}
    # balance mass flow where Ventsim saved it (heated air expands), else volume
    use_mass = any(m.num(r, "Dry Massflow") for r in m.rows())
    for r, (a, b), active in zip(m.rows(), vsm.node_ids(m), vsm.active_mask(m)):
        if not active:
            continue
        q = m.num(r, "Quantity")
        if use_mass:
            q = m.num(r, "Dry Massflow") / 1.2 * (1 if q >= 0 else -1)
        net[a] -= q  # leaves node a
        net[b] += q  # arrives at node b
        deg[a] += 1
        deg[b] += 1
        where.setdefault(a, tuple(round(m.num(r, c), 2) for c in ("X1", "Y1", "Z1")))
        where.setdefault(b, tuple(round(m.num(r, c), 2) for c in ("X2", "Y2", "Z2")))
    bad = [
        {"x": where[k][0], "y": where[k][1], "z": where[k][2], "imbalance_m3s": round(v, 3),
         "airways": deg[k]}
        for k, v in net.items()
        if deg[k] > 1 and abs(v) > tolerance
    ]
    bad.sort(key=lambda d: -abs(d["imbalance_m3s"]))
    return {
        "junctions_checked": sum(1 for k in net if deg[k] > 1),
        "unbalanced": len(bad),
        "worst": bad[:limit],
    }


@mcp.tool()
def velocity_check(path: str, max_velocity: float = 20.0, min_velocity: float = 0.0,
                   limit: int = 50) -> dict:
    """Find airways whose simulated air velocity (m/s) is above max_velocity or, if
    min_velocity > 0, below it while still carrying air (e.g. dust/gas settling limits).
    Airways with zero airflow are ignored."""
    over, under = [], []
    for w in vsm.airways(_load(path)):
        v = w["Velocity m/s"]
        if not v:
            continue
        item = {k: w[k] for k in ("Unique No", "Branch Name", "Quantity", "Area", "Velocity m/s")}
        if v > max_velocity:
            over.append(item)
        elif min_velocity and v < min_velocity:
            under.append(item)
    over.sort(key=lambda d: -d["Velocity m/s"])
    under.sort(key=lambda d: d["Velocity m/s"])
    return {"over_max": len(over), "under_min": len(under),
            "highest": over[:limit], "lowest": under[:limit]}


@mcp.tool()
def fan_summary(path: str) -> dict:
    """Totals for all fans: count by model, airflow, total fan power (kW)."""
    fs = vsm.fans(_load(path))
    by_model: dict[str, dict] = {}
    for f in fs:
        name = f["Fan Name"] or f["Fan Type"]
        n = f["Fan Numbers"] or 1
        e = by_model.setdefault(name, {"airways": 0, "fans": 0, "power_kw": 0.0})
        e["airways"] += 1
        e["fans"] += n
        e["power_kw"] = round(e["power_kw"] + (f["Fan Power"] or 0), 2)
    return {"total_power_kw": round(sum(e["power_kw"] for e in by_model.values()), 2),
            "by_model": by_model}


@mcp.tool()
def fan_duty_check(path: str, only_problems: bool = False) -> dict:
    """Where every fan of the simulated stage runs on its curve: airflow per fan, position
    between the first and last curve point (0..1), margin to the stall peak, static
    efficiency as saved by Ventsim and a status: ok, near_stall (within 10 % of the peak
    flow), stall_region (left of the pressure peak), beyond_curve, below_curve, no_flow,
    fixed_flow (airflow fixed, the curve is not used), off or no_curve. Uses the results
    saved in the file."""
    fans = solver.fan_duty(_load(path))
    counts: dict[str, int] = defaultdict(int)
    for f in fans:
        counts[f["status"]] += 1
    if only_problems:
        fans = [f for f in fans if f["status"] not in ("ok", "off", "fixed_flow")]
    return {"fans": len(fans), "by_status": dict(counts), "items": fans}


@mcp.tool()
def compare_models(path_a: str, path_b: str, min_change: float = 0.1, limit: int = 50) -> dict:
    """Compare two saved versions of a model by Unique No: added/removed airways and
    those whose airflow (m3/s) or branch pressure (Pa) changed by more than min_change."""
    a = {w["Unique No"]: w for w in vsm.airways(_load(path_a))}
    b = {w["Unique No"]: w for w in vsm.airways(_load(path_b))}
    changed = []
    for k in a.keys() & b.keys():
        dq = (b[k]["Quantity"] or 0) - (a[k]["Quantity"] or 0)
        dp = (b[k]["Pressure Branch"] or 0) - (a[k]["Pressure Branch"] or 0)
        if abs(dq) > min_change or abs(dp) > min_change:
            changed.append({"Unique No": k, "Branch Name": b[k]["Branch Name"],
                            "airflow_a": a[k]["Quantity"], "airflow_b": b[k]["Quantity"],
                            "delta_airflow": round(dq, 3), "delta_pressure": round(dp, 3)})
    changed.sort(key=lambda d: -abs(d["delta_airflow"]))
    return {"added": sorted(b.keys() - a.keys(), key=int), "removed": sorted(a.keys() - b.keys(), key=int),
            "changed": len(changed), "largest_changes": changed[:limit]}


@mcp.tool()
def what_if(path: str, resistance_scale: dict[str, float] | None = None,
            fans_off: list[str] | None = None, fan_speed: dict[str, float] | None = None,
            limit: int = 30, compressible: bool = False) -> dict:
    """EXPERIMENTAL what-if airflow estimate. Re-solves the network with the stored fan
    curves and resistances, scaling resistance of given airways (Unique No -> factor, e.g.
    {"12": 50} for a new door), switching fans off (list of Unique No) and/or changing fan
    speed (Unique No -> speed in %, e.g. {"6": 90}; affinity laws), and returns
    the airflow change per airway relative to an unmodified solve of the same model.
    'baseline_fit' tells you how well the solver reproduces the flows saved by Ventsim
    (mean_rel_error = total absolute flow error / total flow). If 'reliable' is false, or
    junctions are unbalanced in the saved flows (ducting or leakage links the solver cannot
    see), do not trust the numbers. compressible=True matches Ventsim's 'Compressible
    Airflows' setting: densities follow absolute pressure (depth), mass is conserved and
    resistance and fan pressure scale with density. Always confirm in Ventsim."""
    m = _load(path)
    base = solver.solve(m, compressible=compressible)
    mod = solver.solve(m, resistance_scale or {}, set(fans_off or []),
                       fan_speed={str(k): float(v) for k, v in (fan_speed or {}).items()},
                       compressible=compressible)
    act = [r for r, k in zip(m.rows(), vsm.active_mask(m)) if k]
    stored = [m.num(r, "Quantity") for r in act]
    names = [m.value(r, "Branch Name") for r in act]
    total = sum(abs(s) for s in stored)
    rel = [sum(abs(abs(b) - abs(s)) for b, s in zip(base["Q"], stored)) / total] if total else []
    out = []
    for uid, name, s, b, q in zip(base["uid"], names, stored, base["Q"], mod["Q"]):
        d = float(q - b)
        if abs(d) > 0.01:
            out.append({"Unique No": uid, "Branch Name": name, "stored_airflow": round(s, 3),
                        "estimated_airflow": round(s + d, 3), "delta": round(d, 3)})
    out.sort(key=lambda x: -abs(x["delta"]))
    return {"baseline_fit": {"mean_rel_error": round(float(rel[0]), 4) if rel else None,
                             "max_abs_error_m3s": round(float(max((abs(abs(b) - abs(s)) for b, s in zip(base["Q"], stored)), default=0)), 3),
                             "residual_m3s": round(mod["residual"], 4),
                             "converged": mod["residual"] < 0.05,
                             "junctions_unbalanced_in_saved_flows": check_flow_balance(path)["unbalanced"],
                             "reliable": bool(mod["residual"] < 0.05 and rel and rel[0] < 0.05)},
            "airways_changed": len(out), "largest_changes": out[:limit]}


@mcp.tool()
def size_regulator(path: str, unique_no: str, target_airflow: float, limit: int = 20) -> dict:
    """EXPERIMENTAL. Resistance to add in one airway (a regulator, door or damper) so that it
    carries target_airflow (m3/s), solved with the what_if network model. Returns the added
    resistance (Ns2/m8), the pressure it drops, an approximate regulator opening area
    (McPherson: A_o = A / (1 + 0.759 A sqrt(R_add)), standard air) and the airflow changes
    elsewhere. A target above the airway's present airflow cannot be reached by a
    regulator; the result then says so."""
    m = _load(path)
    uid = str(unique_no)
    base = solver.solve(m)
    if uid not in base["uid"]:
        raise ValueError(f"no airway with Unique No {uid} in the simulated stage")
    k = base["uid"].index(uid)
    q0 = abs(float(base["Q"][k]))
    target = abs(float(target_airflow))
    R0 = base["branches"][k][2]
    out = {"Unique No": uid, "present_airflow": round(q0, 3), "target_airflow": round(target, 3)}
    if target >= q0:
        out["note"] = "target is not below the present airflow; a regulator can only reduce it"
        return out
    # bisection on log(scale): airflow falls monotonically as resistance rises
    lo, hi, sol = 0.0, 1.0, None
    while True:
        r = solver.solve(m, {uid: 10 ** hi})
        if abs(float(r["Q"][k])) <= target or hi > 9:
            break
        lo, hi = hi, hi + 1.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        sol = solver.solve(m, {uid: 10 ** mid})
        qm = abs(float(sol["Q"][k]))
        if abs(qm - target) <= max(1e-4 * target, 1e-4):
            break
        lo, hi = (mid, hi) if qm > target else (lo, mid)
    scale = 10 ** mid
    r_add = R0 * (scale - 1.0)
    q = abs(float(sol["Q"][k]))
    row = next(r for r in m.rows() if m.value(r, "Unique No") == uid)
    area = m.num(row, "Area")
    out.update({
        "achieved_airflow": round(q, 3),
        "added_resistance_Ns2m8": round(r_add, 5),
        "regulator_pressure_drop_pa": round(r_add * q * q, 1),
        "regulator_open_area_m2": round(area / (1 + 0.759 * area * r_add ** 0.5), 3) if area and r_add > 0 else None,
        "airway_area_m2": area or None,
        "converged": sol["residual"] < 0.05,
    })
    changes = []
    for u, b, q2 in zip(base["uid"], base["Q"], sol["Q"]):
        d = float(q2 - b)
        if abs(d) > 0.01 and u != uid:
            changes.append({"Unique No": u, "delta": round(d, 3)})
    changes.sort(key=lambda x: -abs(x["delta"]))
    out["other_airways_changed"] = len(changes)
    out["largest_other_changes"] = changes[:limit]
    return out


@mcp.tool()
def trace_airflow(path: str, unique_no: str, max_steps: int = 200) -> dict:
    """Follow the main airflow path through one airway: upstream to where the air enters
    the mine and downstream to where it leaves, taking at every junction the airway that
    carries the most air (saved results, simulated stage). Returns the path in flow order
    with length, airflow and the frictional pressure drop (Pa) of each airway and in total."""
    m = _load(path)
    act = [(r, e) for r, e, a in zip(m.rows(), vsm.node_ids(m), vsm.active_mask(m)) if a]
    ways = []
    for r, (a, b) in act:
        q = m.num(r, "Quantity")
        src, dst = (a, b) if q >= 0 else (b, a)
        ways.append({"uid": m.value(r, "Unique No"), "name": m.value(r, "Branch Name"),
                     "from": src, "to": dst, "q": abs(q), "len": m.num(r, "Length"),
                     "dp": abs(m.num(r, "Pressure Branch")), "fan": m.value(r, "Fan Type") not in ("", "0")})
    into: dict[int, list] = defaultdict(list)
    outof: dict[int, list] = defaultdict(list)
    for w in ways:
        if w["q"] > 1e-6:
            into[w["to"]].append(w)
            outof[w["from"]].append(w)
    start = next((w for w in ways if w["uid"] == str(unique_no)), None)
    if start is None:
        raise ValueError(f"no airway with Unique No {unique_no} in the simulated stage")
    seen = {start["uid"]}
    up, node = [], start["from"]
    for _ in range(max_steps):
        cand = [w for w in into.get(node, []) if w["uid"] not in seen]
        if not cand:
            break
        w = max(cand, key=lambda w: w["q"])
        seen.add(w["uid"]); up.append(w); node = w["from"]
    down, node = [], start["to"]
    for _ in range(max_steps):
        cand = [w for w in outof.get(node, []) if w["uid"] not in seen]
        if not cand:
            break
        w = max(cand, key=lambda w: w["q"])
        seen.add(w["uid"]); down.append(w); node = w["to"]
    path_ = list(reversed(up)) + [start] + down
    return {
        "airways": len(path_),
        "total_length_m": round(sum(w["len"] for w in path_), 1),
        "total_friction_pressure_pa": round(sum(w["dp"] for w in path_), 1),
        "fans_on_path": [w["uid"] for w in path_ if w["fan"]],
        "path": [{"Unique No": w["uid"], "Branch Name": w["name"], "airflow": round(w["q"], 3),
                  "length_m": round(w["len"], 1), "pressure_drop_pa": round(w["dp"], 1),
                  "fan": w["fan"]} for w in path_],
    }


@mcp.tool()
def simulate_airflow(path: str, resistance_scale: dict[str, float] | None = None,
                     fans_off: list[str] | None = None, fan_speed: dict[str, float] | None = None,
                     use_saved_heat: bool = False, stage: int | None = None,
                     limit: int = 30, compressible: bool = False) -> dict:
    """EXPERIMENTAL. Solve the airflow from the model inputs alone, without the results
    Ventsim saved: airway resistance, fan curves, fan speed and count, fixed-flow and
    fixed-pressure airways, closed airways, surface connections and dead ends. Works on a
    model that was never simulated. Optional changes as in what_if. Natural ventilation and
    heat are not modelled; use_saved_heat=True takes them from the saved results instead.
    If the file has saved airflow, 'vs_saved' compares the two (error = total absolute
    airflow difference / total airflow). stage: simulate another stage (see list_stages)
    instead of the one whose results are saved. compressible=True: densities from absolute
    pressure (saved 'p air In/out', so the file must have been simulated once), mass
    balance, resistance and fan pressure scaled with density, as Ventsim's 'Compressible
    Airflows' setting; on a Ventsim example it cut the mean airflow difference from 4.2 %
    to 0.5 %."""
    m = _load(path, stage)
    s = solver.simulate(m, resistance_scale={str(k): float(v) for k, v in (resistance_scale or {}).items()},
                        fans_off={str(u) for u in (fans_off or [])},
                        fan_speed={str(k): float(v) for k, v in (fan_speed or {}).items()},
                        nvp_from_file=use_saved_heat, density_from_file=use_saved_heat,
                        compressible=compressible)
    rows = {m.value(r, "Unique No"): r for r in m.rows()}
    items = []
    for u, q in zip(s["uid"], s["Q"]):
        r = rows[u]
        items.append({"Unique No": u, "Branch Name": m.value(r, "Branch Name"),
                      "airflow": round(float(q), 3), "saved_airflow": round(m.num(r, "Quantity"), 3)})
    out = {"airways": len(items), "converged": s["residual"] < 0.05, "residual_m3s": round(s["residual"], 4),
           "open_ends": s["open_ends"], "dead_ends": s["dead_ends"]}
    tot = sum(abs(i["saved_airflow"]) for i in items)
    if tot:
        diff = [abs(abs(i["airflow"]) - abs(i["saved_airflow"])) for i in items]
        out["vs_saved"] = {"error": round(sum(diff) / tot, 4), "max_abs_diff_m3s": round(max(diff), 3)}
        items.sort(key=lambda i: -abs(abs(i["airflow"]) - abs(i["saved_airflow"])))
    else:
        items.sort(key=lambda i: -abs(i["airflow"]))
    out["items"] = items[:limit]
    return out


def _flows(m: vsm.Model, resistance_scale, fans_off, fan_speed, airflow: str):
    """Airflow per Unique No for the heat and gas tools: None (= saved airflow), re-solved
    with the what_if solver when changes are given, or simulated from the inputs."""
    rs = {str(k): float(v) for k, v in (resistance_scale or {}).items()}
    off = {str(u) for u in (fans_off or [])}
    sp = {str(k): float(v) for k, v in (fan_speed or {}).items()}
    if airflow not in ("saved", "simulated"):
        raise ValueError("airflow must be 'saved' or 'simulated'")
    if airflow == "simulated":
        s = solver.simulate(m, resistance_scale=rs, fans_off=off, fan_speed=sp)
    elif rs or off or sp:
        s = solver.solve(m, resistance_scale=rs, fans_off=off, fan_speed=sp)
    else:
        return None
    return {u: float(q) for u, q in zip(s["uid"], s["Q"])}


def _flow_label(flow, airflow: str) -> str:
    return "saved" if flow is None else ("simulated" if airflow == "simulated" else "re-solved")


@mcp.tool()
def simulate_heat(path: str, extra_heat_kw: dict[str, float] | None = None,
                  resistance_scale: dict[str, float] | None = None,
                  fans_off: list[str] | None = None, fan_speed: dict[str, float] | None = None,
                  airflow: str = "saved", surface_temp: float | None = None,
                  extra_latent_kw: dict[str, float] | None = None,
                  rock_temp: float | None = None,
                  limit: int = 30) -> dict:
    """EXPERIMENTAL. Dry- and wet-bulb air temperature and relative humidity through the
    network, mixed at junctions.
    'rock_temp' (deg C) turns on the rock-heat response: when the airflow or air temperature
    changes, the rock-to-air heat changes with it (wall conductance from the airway's
    velocity and the rock's conductivity and age; rock temperature from 'Rock VRT1/2' or this
    value). Off by default; an unchanged model is unaffected.
    Heat per airway is what Ventsim saved (rock, diesel, fans, other sources) plus
    'extra_heat_kw' ({Unique No: kW}: a new diesel fleet, a fire, a cooler as a negative
    value); auto-compression follows the air. With resistance_scale / fans_off / fan_speed
    the airflow is re-solved first (as in what_if); airflow='simulated' takes it from
    simulate_airflow. A stopped fan's power is taken out of its airway's heat, a speed
    change scales it with speed cubed. Moisture: the water Ventsim saved as evaporating in
    each airway plus 'extra_latent_kw' ({Unique No: kW of evaporation}). The change of
    rock heat with air temperature is not modelled. Returns the hottest airways (by wet
    bulb) and the largest changes against the unchanged model (baseline_fit says how well
    the baseline matches Ventsim)."""
    m = _load(path)
    flow = _flows(m, resistance_scale, fans_off, fan_speed, airflow)
    extra = {str(k): float(v) for k, v in (extra_heat_kw or {}).items()}
    rows = {m.value(r, "Unique No"): r for r in m.rows()}
    # a fan's power ends up as heat in its airway: take it out when the fan stops, scale it
    # with speed cubed (affinity laws) when the speed changes
    for u in fans_off or []:
        r = rows.get(str(u))
        if r is not None:
            extra[str(u)] = extra.get(str(u), 0.0) - m.num(r, "Fan Power")
    for u, pct in (fan_speed or {}).items():
        r = rows.get(str(u))
        old = m.num(r, "Fan Speed", 100.0) if r is not None else 0.0
        if r is not None and old > 0 and str(u) not in {str(x) for x in fans_off or []}:
            extra[str(u)] = extra.get(str(u), 0.0) + m.num(r, "Fan Power") * ((float(pct) / old) ** 3 - 1)
    base = thermo.temperatures(m, None, None, surface_temp)
    latent = {str(k): float(v) for k, v in (extra_latent_kw or {}).items()}
    if rock_temp is None:
        t = thermo.temperatures(m, flow, extra, surface_temp, latent)
    else:
        t = thermo.temperatures_with_rock(m, flow, extra, surface_temp, latent, rock_temp)
    items, fit_e, fit_w, fit_wb = [], 0.0, 0.0, 0.0
    for u, d in t.items():
        r, b = rows[u], base[u]
        saved = m.num(r, "db air out")
        if b["massflow"] > 0.5:
            fit_e += abs(b["t_out"] - saved) * b["massflow"]
            fit_wb += abs(b["wb_out"] - m.num(r, "wb air out")) * b["massflow"]
            fit_w += b["massflow"]
        items.append({"Unique No": u, "Branch Name": m.value(r, "Branch Name"),
                      "temp_in_C": round(d["t_in"], 2), "temp_out_C": round(d["t_out"], 2),
                      "wet_bulb_out_C": round(d["wb_out"], 2), "rh_out_pct": round(d["rh_out"], 1),
                      "baseline_temp_out_C": round(b["t_out"], 2),
                      "change_C": round(d["t_out"] - b["t_out"], 2),
                      "wet_bulb_change_C": round(d["wb_out"] - b["wb_out"], 2),
                      "baseline_misfit_C": round(b["t_out"] - saved, 2),
                      "massflow_kgs": round(d["massflow"], 2), "heat_kw": round(d["heat_kw"], 2),
                      "latent_kw": round(d["latent_kw"], 2)})
    moving = [i for i in items if i["massflow_kgs"] > 0.5]
    heat_run = any(m.num(r, "Calc Sensible") for r in rows.values())
    return {"airways": len(items), "airflow": _flow_label(flow, airflow),
            "baseline_fit": {
                "heat_simulation_in_file": heat_run,
                "weighted_mean_abs_error_C": round(fit_e / fit_w, 3) if fit_w and heat_run else None,
                "wet_bulb_weighted_mean_abs_error_C": round(fit_wb / fit_w, 3) if fit_w and heat_run else None,
                "note": "baseline = this model with the saved airflow and no changes, compared "
                        "with the temperatures Ventsim saved; changes are reported against "
                        "the baseline. Airways with a large baseline_misfit_C are unreliable."},
            "max_temp_C": max((i["temp_out_C"] for i in moving), default=None),
            "max_wet_bulb_C": max((i["wet_bulb_out_C"] for i in moving), default=None),
            "hottest": sorted(moving, key=lambda i: -i["wet_bulb_out_C"])[:limit],
            "largest_change": sorted(moving, key=lambda i: -max(abs(i["change_C"]),
                                                                abs(i["wet_bulb_change_C"])))[:limit]}


@mcp.tool()
def heat_stress(path: str, resistance_scale: dict[str, float] | None = None,
                fans_off: list[str] | None = None, fan_speed: dict[str, float] | None = None,
                airflow: str = "saved", extra_heat_kw: dict[str, float] | None = None,
                surface_temp: float | None = None, wbgt_limit: float | None = None,
                limit: int = 30) -> dict:
    """EXPERIMENTAL. Heat stress in every airway carrying air: approximate Thermal Work
    Limit (W/m2) with its zone (unrestricted > 220, acclimatisation 140-220, buffer
    115-140, withdrawal < 115; Brake & Bates) and WBGT (0.7 wet bulb + 0.3 dry bulb), from
    the simulate_heat temperatures and the airway velocity. Same airflow and heat options as
    simulate_heat. TWL is a steady heat balance in the spirit of Brake & Bates, not their
    published iterative model."""
    from . import stress
    m = _load(path)
    flow = _flows(m, resistance_scale, fans_off, fan_speed, airflow)
    extra = {str(k): float(v) for k, v in (extra_heat_kw or {}).items()}
    t = thermo.temperatures(m, flow, extra, surface_temp)
    items = stress.assess(m, t, flow, wbgt_limit)
    zones: dict[str, int] = {}
    for i in items:
        zones[i["twl_zone"]] = zones.get(i["twl_zone"], 0) + 1
    out = {"airways": len(items), "airflow": _flow_label(flow, airflow), "by_zone": zones,
           "lowest_twl": items[:limit],
           "note": "TWL approximate (light clothing, acclimatised, skin 35.5 C); WBGT "
                   "without radiant load"}
    if wbgt_limit is not None:
        out["over_wbgt_limit"] = sum(1 for i in items if i["over_wbgt_limit"])
    return out


@mcp.tool()
def cooling_required(path: str, cooler_unique_no: str, target_unique_nos: list[str],
                     target_wet_bulb: float, resistance_scale: dict[str, float] | None = None,
                     fans_off: list[str] | None = None, fan_speed: dict[str, float] | None = None,
                     airflow: str = "saved", surface_temp: float | None = None,
                     extra_heat_kw: dict[str, float] | None = None) -> dict:
    """EXPERIMENTAL. Cooling (kW and tons of refrigeration) placed in one airway that brings
    the wet bulb leaving the target airways down to target_wet_bulb (deg C), solved on the
    simulate_heat network. Sensible cooling only (no condensation), so the real plant duty
    is higher; rock heat is not re-balanced."""
    from . import stress
    m = _load(path)
    flow = _flows(m, resistance_scale, fans_off, fan_speed, airflow)
    return stress.cooling_required(m, str(cooler_unique_no), [str(u) for u in target_unique_nos],
                                   float(target_wet_bulb), flow, surface_temp,
                                   extra_heat_kw={str(k): float(v) for k, v in
                                                  (extra_heat_kw or {}).items()})


@mcp.tool()
def contaminant_spread(path: str, sources: dict[str, float] | None = None,
                       resistance_scale: dict[str, float] | None = None,
                       fans_off: list[str] | None = None, fan_speed: dict[str, float] | None = None,
                       airflow: str = "saved", include_file_sources: bool = False,
                       threshold_ppm: float = 1.0, limit: int = 50) -> dict:
    """EXPERIMENTAL. Steady-state spread of a gas or smoke released in airways:
    'sources' = {Unique No: release rate in m3/s of pure gas} (methane make, CO from a fire,
    averaged blasting fumes...). Fully mixed at junctions, recirculation included.
    include_file_sources=True also reads the model's own 'Base Injection' (m3/s) x 'Base
    Concentration' (ppm) inputs (this reading of Ventsim's fields is not verified). Airflow
    changes as in simulate_heat. Returns the airways above threshold_ppm with their
    concentration (ppm and %), most contaminated first."""
    m = _load(path)
    flow = _flows(m, resistance_scale, fans_off, fan_speed, airflow)
    c = thermo.concentrations(m, {str(k): float(v) for k, v in (sources or {}).items()}, flow,
                              include_file_sources)
    rows = {m.value(r, "Unique No"): r for r in m.rows()}
    items = []
    for u, d in c.items():
        ppm = d["c_out"] * 1e6
        if ppm >= threshold_ppm and d["airflow"] > 1e-6:
            r = rows[u]
            items.append({"Unique No": u, "Branch Name": m.value(r, "Branch Name"),
                          "ppm": round(ppm, 1), "percent": round(ppm / 1e4, 4),
                          "airflow_m3s": round(d["airflow"], 3)})
    items.sort(key=lambda i: -i["ppm"])
    return {"airways_above_threshold": len(items), "threshold_ppm": threshold_ppm,
            "airflow": _flow_label(flow, airflow), "items": items[:limit]}


@mcp.tool()
def render_network(path: str, out_path: str, view: str = "plan", color_by: str = "Velocity m/s",
                   highlight: list[str] | None = None, width_px: int = 1600) -> str:
    """Draw the airways of the simulated stage to an SVG file (opens in any browser).
    view: 'plan' (X-Y), 'section_x' (X-Z) or 'section_y' (Y-Z). color_by: any numeric
    airway field, e.g. 'Velocity m/s', 'Quantity', 'Pressure Branch'. Line width follows
    airflow, fans are circles, airways in 'highlight' (Unique No, e.g. from trace_airflow)
    are drawn on top in magenta. Hover an airway for its values. Never overwrites a file."""
    src, dst = _resolve_write_path(path, out_path, (".svg",))
    text, n = render.svg(_load(src), view, color_by, {str(u) for u in (highlight or [])}, width_px)
    _write_new_text(dst, text, encoding="utf-8")
    return f"{n} airways drawn to {dst}"


@mcp.tool()
def export_csv(path: str, out_path: str, columns: list[str] | None = None) -> str:
    """Write airways to a new CSV file (never overwrites an existing file). 'columns' may
    name any column of the .vsm table; by default the common fields are exported."""
    src, dst = _resolve_write_path(path, out_path, (".csv",))
    m = _load(src)
    cols = columns or list(vsm.BASIC_FIELDS)
    for c in cols:
        m.col(c)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([_csv_safe_cell(c) for c in cols])
    for r in m.rows():
        w.writerow([_csv_safe_cell(m.value(r, c)) for c in cols])
    _write_new_text(dst, buf.getvalue(), encoding="utf-8-sig", newline="")
    return f"{len(m.row_indexes)} airways written to {dst}"


@mcp.tool()
def edit_airways(path: str, out_path: str, edits: list[dict]) -> str:
    """EXPERIMENTAL. Copy the model to 'out_path' (never overwrites the source) after
    changing fields. Each edit: {"unique_no": "12", "field": "Notes", "value": "..."}.
    Allowed fields: Notes, Group, Branch Name (text), Fan Speed (% of curve speed, 1-200,
    fan airways only), Fan Off (true/false, fan airways only) and the geometry fields Width,
    Height, Length (m) and kFactor (kg/m3): area, perimeter and resistance are rescaled with
    them (Atkinson, R ~ k*P*L/A^3). "Closed": true closes an airway (no air, as a sealed
    stopping; cannot be undone here). "Pathways": number of identical airways in parallel
    that this airway stands for (Ventsim's Parallel Airways; resistance is rescaled by
    (old/new)^2) - use it for twin drives instead of drawing a second airway on top of the
    first, which Ventsim rejects as a duplicate. Saved results are not recomputed: run
    simulate_airflow on the copy for the new airflow, then confirm in Ventsim. Problems the
    edits create that Ventsim would flag (e.g. a closed airway that blocks a running fan)
    are listed after the result."""
    allowed = {"Notes", "Group", "Branch Name", "Fan Speed", "Fan Off", "Closed", "Pathways",
               "Fixed Flow", *edit.GEOMETRY_FIELDS}
    src, dst = _out_path(path, out_path)
    m = vsm.parse(src)  # fresh copy, not the cached one
    index = {m.value(m.row(n), "Unique No"): n for n in range(len(m.row_indexes))}
    for e in edits:
        if e["field"] not in allowed:
            raise ValueError(f"field not editable: {e['field']} (allowed: {sorted(allowed)})")
        value = str(e["value"])
        if "\t" in value or "\r" in value or "\n" in value:
            raise ValueError("value must not contain tabs or line breaks")
        n = index.get(str(e["unique_no"]))
        if n is None:
            raise ValueError(f"no airway with Unique No {e['unique_no']}")
        cells = m.row(n)
        if e["field"] == "Closed":
            if value.lower() != "true":
                raise ValueError("Closed only accepts true (reopening needs the original resistance)")
            # Ventsim stores a closed airway as type 1 with a resistance of 1000 Ns2/m8
            for col, val in (("Resistance Type", "1"), ("Resistance", "1000"), ("Resistance Total", "1000")):
                if col in m._col:
                    cells[m.col(col)] = val
            m.lines[m.row_indexes[n]] = "	".join(cells)
            continue
        if e["field"] == "Pathways":
            try:
                v = int(value)
            except ValueError:
                raise ValueError("Pathways must be a whole number") from None
            if not 1 <= v <= 100:
                raise ValueError("Pathways must be between 1 and 100")
            old = max(int(m.num(cells, "Pathways", 1)), 1)
            for col in ("Resistance", "Resistance Total"):
                if col in m._col and m.num(cells, col) > 0:
                    cells[m.col(col)] = f"{m.num(cells, col) * (old / v) ** 2:.9g}"
            cells[m.col("Pathways")] = str(v)
            m.lines[m.row_indexes[n]] = "	".join(cells)
            continue
        if e["field"] == "Fixed Flow":
            # airflow held at this value (m3/s) whatever the fans and resistances do; 'off'
            # releases it. The Branch Flags bit (16) is the one the solver reads as "QuantityFix on".
            if "Branch Flags" not in m._col or "QuantityFix" not in m._col:
                raise ValueError("this file has no Branch Flags / QuantityFix columns")
            flags = int(float(m.value(cells, "Branch Flags") or 0))
            if value.strip().lower() in ("", "off", "false", "none"):
                flags &= ~solver.QFIX_MASK
                cells[m.col("QuantityFix")] = "0"
            else:
                try:
                    q = float(value)
                except ValueError:
                    raise ValueError("Fixed Flow must be a number (m3/s) or 'off'") from None
                flags |= 16
                cells[m.col("QuantityFix")] = edit._fmt(q)
            cells[m.col("Branch Flags")] = str(flags)
            m.lines[m.row_indexes[n]] = "	".join(cells)
            continue
        if e["field"] in edit.GEOMETRY_FIELDS:
            try:
                v = float(value)
            except ValueError:
                raise ValueError(f"{e['field']} must be a number") from None
            edit.set_geometry(m, cells, **{e["field"]: v})
            m.lines[m.row_indexes[n]] = "\t".join(cells)
            continue
        if e["field"] in ("Fan Speed", "Fan Off"):
            if m.value(cells, "Fan Type") in ("", "0"):
                raise ValueError(f"airway {e['unique_no']} has no fan")
            if e["field"] == "Fan Speed":
                try:
                    v = float(value)
                except ValueError:
                    raise ValueError("Fan Speed must be a number (percent)") from None
                if not 1 <= v <= 200:
                    raise ValueError("Fan Speed must be between 1 and 200 %")
                value = f"{v:g}"
            elif value.lower() in ("true", "false"):
                value = "True" if value.lower() == "true" else "False"
            else:
                raise ValueError("Fan Off must be true or false")
        cells[m.col(e["field"])] = value
        m.lines[m.row_indexes[n]] = "\t".join(cells)
    before = checks.check(vsm.parse(src), limit=10 ** 6)
    vsm.dump(m, dst, exclusive=True)
    after = checks.check(vsm.parse(dst), limit=10 ** 6)
    new = _new_issues(before, after)
    msg = f"{len(edits)} edit(s) written to {dst}"
    if new:
        msg += ("\nVentsim would now report (run model_check / fix_model on the copy): "
                + "; ".join(f"{k}: {v}" for k, v in new.items()))
    return msg


def _new_issues(before: dict, after: dict) -> dict:
    """Issues present in 'after' but not in 'before', by kind, as airway numbers."""
    def ids(rep, k):
        out = set()
        for it in rep.get(k, []) if isinstance(rep.get(k), list) else []:
            u = it["Unique No"]
            out.add(tuple(u) if isinstance(u, list) else u)
        return out
    kinds = set(after.get("errors", {})) | set(after.get("warnings", {}))
    res = {}
    for k in sorted(kinds):
        d = ids(after, k) - ids(before, k)
        if d:
            res[k] = sorted(d, key=str)
    return res


@mcp.tool()
def optimize_fans_tool(path: str, fans: list[str] | None = None, min_speed: float = 50.0,
                       max_speed: float = 100.0, step: float = 5.0, limits: dict | None = None,
                       strict: bool = False, min_flow: dict[str, float] | None = None,
                       compressible: bool = False) -> dict:
    """EXPERIMENTAL. Search fan speeds (% of saved speed) for the lowest estimated fan power
    at which the named airways keep their required airflow (min_flow, m3/s; required, or
    strict=True) and no airway goes outside the velocity limits (min/max m/s, shaft limit).
    Airways already outside the limits at the saved speeds do not block a speed set unless
    strict=True.
    Airflow uses the what_if solver (compressible=True: densities follow absolute
    pressure, as Ventsim's Compressible Airflows); power comes from the fan curve at the
    new speed (affinity laws) and the saved efficiency. No copy is written: use write_results with the returned speeds,
    then check the copy in Ventsim."""
    m = _load(path)
    return optimize.optimize_fans(m, fans, limits, min_speed, max_speed, step, strict=strict,
                                  min_flow=min_flow, compressible=compressible)


@mcp.tool()
def model_check(path: str, limit: int = 50) -> dict:
    """The Ventsim warnings and errors that can be found from the file (Ventsim manual,
    Appendix E), before opening it in Ventsim: loose ends without surface or closed-end
    setting (no entry / no exit), duplicate airways (two airways between the same
    junctions), zero-length airways, running fans or fixed flows whose air has no path
    (operating fan blocked / fix stopped), fans in series, stoppings in series and
    conflicting fixed flows on one path. Each item says how to fix it; fix_model applies
    the automatic fixes to a copy. Not covered (need a simulation): stalled or reversed
    fans (fan_duty_check), recirculation (recirculation_check), heat and density warnings."""
    m = _load(path)
    return checks.check(m, limit)


@mcp.tool()
def fix_model(path: str, out_path: str, fixes: list[str] | None = None) -> dict:
    """Copy the model to 'out_path' with the automatic fixes for what model_check finds:
    "duplicates" (airways between the same two junctions become one airway with
    Pathways = their number and the equivalent parallel resistance; not done when one has
    a fan, fixed flow or stopping), "loose_ends" (ends without air, surface or closed-end
    setting are marked Closed End, as Ventsim's edit box does), "blocked_fans" (running
    fans whose air has no path are turned off). Default: all three. Returns what was
    changed and the model_check counts before and after."""
    kinds = set(fixes or ["duplicates", "loose_ends", "blocked_fans"])
    bad = kinds - {"duplicates", "loose_ends", "blocked_fans"}
    if bad:
        raise ValueError(f"unknown fix {sorted(bad)}; known: duplicates, loose_ends, blocked_fans")
    src, dst = _out_path(path, out_path)
    m = vsm.parse(src)
    before = checks.check(m)
    done = checks.fix(m, kinds)
    vsm.dump(m, dst, exclusive=True)
    after = checks.check(vsm.parse(dst))
    return {"written": dst, "changed": done,
            "before": {**before["errors"], **before["warnings"]},
            "after": {**after["errors"], **after["warnings"]}}


def _out_path(path: str, out_path: str) -> tuple[str, str]:
    src, dst = _resolve_write_path(path, out_path, (".vsm",))
    assert src is not None
    return src, dst


@mcp.tool()
def add_airways(path: str, out_path: str, airways: list[dict]) -> dict:
    """EXPERIMENTAL. Copy the model to 'out_path' with new airways added. Each airway:
    {"like": "12", "start": [x, y, z], "end": [x, y, z], "name": "new drive",
    "width": 5.0, "height": 5.0, "open_ends": ["end"]} (name, width, height, open_ends
    optional). It copies size, shape, friction factor and stage from airway 'like' (not its
    fan, fixed flow or pressure, heat or gas sources); resistance follows the new length and
    size. An end within 5 cm of an existing airway end joins the network there (not at a
    surface connection); an end that joins nothing is a dead end unless listed in
    'open_ends' ("start" / "end"), then it is open to the surface. Saved results are not
    recomputed: run simulate_airflow on the copy, then check the copy in Ventsim."""
    src, dst = _out_path(path, out_path)
    m = vsm.parse(src)
    new = [edit.add_airway(m, str(a["like"]), a["start"], a["end"], str(a.get("name", "")),
                           a.get("width"), a.get("height"), tuple(a.get("open_ends") or ()))
           for a in airways]
    ends = dict(zip((m.value(r, "Unique No") for r in m.rows()), vsm.node_ids(m)))
    deg: dict[int, int] = defaultdict(int)
    for a_, b_ in ends.values():
        deg[a_] += 1
        deg[b_] += 1
    dups = checks.check(m, limit=10 ** 6).get("duplicate", [])
    dup_new = [d["Unique No"] for d in dups if set(d["Unique No"]) & set(new)]
    if dup_new:
        raise ValueError(
            f"airway(s) {dup_new} would join the same two junctions as an existing airway; "
            "Ventsim rejects that as a duplicate. For a twin drive set 'Pathways' on the "
            "existing airway with edit_airways, or give the new airway its own route.")
    vsm.dump(m, dst, exclusive=True)
    return {"written": dst, "new_unique_no": new,
            "ends_joined": {u: [deg[k] > 1 for k in ends[u]] for u in new}}


@mcp.tool()
def list_stages(path: str) -> dict:
    """Stages (mine plan periods) in the model, their airway counts, and the stage whose
    results are saved (used by default). Another stage can be solved from its inputs with
    simulate_airflow(stage=...) and its escape routes checked with escape_routes(stage=...);
    the other tools use the saved results, which belong to the saved stage."""
    m = _load(path)
    bits = vsm._stage_bits(m)
    present = sorted({k for b in bits for k in range(31) if b >> k & 1})
    k = vsm.active_stage(m)
    return {"saved_results_stage": k, "saved_results_stage_name": vsm.stage_name(m, k),
            "stages": [{"stage": s, "name": vsm.stage_name(m, s),
                        "airways": sum(1 for b in bits if b >> s & 1)} for s in present]}


@mcp.tool()
def escape_routes(path: str, unique_no: str | None = None, blocked: list[str] | None = None,
                  stage: int | None = None, limit: int = 30) -> dict:
    """Walking distance from each airway to the surface and to the nearest refuge (or the
    surface, if nearer), as Ventsim computes it: shortest path along airways from the
    middle of the airway; stoppings and other impassable resistances cannot be walked.
    'blocked': extra airways to treat as impassable (a fire, a fall). With unique_no, the
    distances for that airway; otherwise the farthest airways first."""
    m = _load(path, stage)
    d = escape.distances(m, {str(u) for u in (blocked or [])})
    rows = {m.value(r, "Unique No"): r for r in m.rows()}

    def item(u):
        x = d[u]
        return {"Unique No": u, "Branch Name": m.value(rows[u], "Branch Name"),
                "to_surface_m": None if x["to_surface"] is None else round(x["to_surface"], 1),
                "to_refuge_or_surface_m": None if x["to_refuge"] is None else round(x["to_refuge"], 1),
                "is_refuge": x["refuge"], "impassable": x["impassable"]}

    if unique_no is not None:
        if str(unique_no) not in d:
            raise ValueError(f"airway {unique_no} not in the simulated stage")
        return item(str(unique_no))
    walk = [u for u in d if not d[u]["impassable"]]
    cut = [u for u in walk if d[u]["to_surface"] is None]
    far = sorted((u for u in walk if d[u]["to_refuge"] is not None),
                 key=lambda u: -d[u]["to_refuge"])
    return {"airways": len(d), "refuges": sum(1 for x in d.values() if x["refuge"]),
            "cut_off_from_surface": len(cut), "cut_off_examples": [item(u) for u in cut[:limit]],
            "farthest": [item(u) for u in far[:limit]]}


@mcp.tool()
def recirculation_check(path: str, resistance_scale: dict[str, float] | None = None,
                        fans_off: list[str] | None = None, fan_speed: dict[str, float] | None = None,
                        airflow: str = "saved", min_flow: float = 0.1) -> dict:
    """Closed loops in the airflow: air that comes back to a point it already passed (fan
    recirculation and other circulating loops). Each group lists its airways, the fans in
    it and the smallest airflow around the loop. Changes and airflow as in simulate_heat."""
    m = _load(path)
    flow = _flows(m, resistance_scale, fans_off, fan_speed, airflow)
    g = escape.recirculation(m, flow, min_flow)
    return {"loops": len(g), "loops_with_fans": sum(1 for x in g if x["fans"]),
            "airflow": _flow_label(flow, airflow), "groups": g}


@mcp.tool()
def contaminant_arrival(path: str, sources: list[str], resistance_scale: dict[str, float] | None = None,
                        fans_off: list[str] | None = None, fan_speed: dict[str, float] | None = None,
                        airflow: str = "saved", limit: int = 50) -> dict:
    """Time for smoke or gas released at the start of the 'sources' airways (Unique Nos) to
    reach each airway, carried at the mean air velocity (Ventsim's 'Spread Time' rule; no
    dispersion). Release at t = 1 s as in Ventsim. Returns the reached airways, earliest
    first, and the number never reached."""
    m = _load(path)
    flow = _flows(m, resistance_scale, fans_off, fan_speed, airflow)
    t = thermo.arrival_times(m, [str(s) for s in sources], flow)
    rows = {m.value(r, "Unique No"): r for r in m.rows()}
    items = sorted(({"Unique No": u, "Branch Name": m.value(rows[u], "Branch Name"),
                     "arrives_s": round(d["arrive_s"], 1), "leaves_s": round(d["leave_s"], 1)}
                    for u, d in t.items()), key=lambda i: i["arrives_s"])
    return {"reached": len(items), "not_reached": len(rows) - len(items),
            "last_arrival_s": items[-1]["leaves_s"] if items else None,
            "airflow": _flow_label(flow, airflow), "items": items[:limit]}


@mcp.tool()
def contaminant_transient(path: str, releases: list[dict] | None = None,
                          initial_ppm: dict[str, float] | None = None,
                          duration_s: float = 3600.0, dt_s: float | None = None,
                          monitor: list[str] | None = None, threshold_ppm: float = 0.0,
                          dispersion: float = 0.0,
                          resistance_scale: dict[str, float] | None = None,
                          fans_off: list[str] | None = None,
                          fan_speed: dict[str, float] | None = None,
                          airflow: str = "saved") -> dict:
    """EXPERIMENTAL. Time-dependent gas, smoke or DPM transport on the (steady) airflow.
    releases = [{"airway": Unique No, "rate_m3s": pure gas m3/s, "start_s": 0, "end_s": t}];
    initial_ppm = {Unique No: ppm at t = 0} (a fume cloud). dispersion 0 = plug flow, up to
    1 = each airway a stirred tank. Returns peak ppm and its time, first arrival and the last
    time above threshold_ppm for the monitored airways (default: the 20 worst), with their
    outlet concentration history. Airflow changes as in simulate_heat."""
    from . import transient
    m = _load(path)
    flow = _flows(m, resistance_scale, fans_off, fan_speed, airflow)
    return transient.simulate(m, flow, releases, {str(k): float(v) for k, v in
                                                   (initial_ppm or {}).items()},
                              duration_s, dt_s, monitor, threshold_ppm, dispersion)


@mcp.tool()
def blast_clearance(path: str, face_unique_nos: list[str], fume_m3: float,
                    threshold_ppm: float = 25.0, max_s: float = 14400.0,
                    dispersion: float = 0.3, resistance_scale: dict[str, float] | None = None,
                    fans_off: list[str] | None = None, fan_speed: dict[str, float] | None = None,
                    airflow: str = "saved") -> dict:
    """EXPERIMENTAL. Re-entry time after blasting: fume_m3 of gas (e.g. CO: explosive kg x
    fume factor m3/kg) fills the face airways at t = 0 and is carried away by the airflow;
    returns the time until every airway is below threshold_ppm (default 25 ppm CO) and the
    worst airways on the way out."""
    from . import transient
    m = _load(path)
    flow = _flows(m, resistance_scale, fans_off, fan_speed, airflow)
    return transient.blast_clearance(m, [str(u) for u in face_unique_nos], float(fume_m3),
                                     float(threshold_ppm), flow, max_s, dispersion)


@mcp.tool()
def heat_airflow_coupled(path: str, extra_heat_kw: dict[str, float] | None = None,
                         resistance_scale: dict[str, float] | None = None,
                         fans_off: list[str] | None = None,
                         fan_speed: dict[str, float] | None = None,
                         surface_temp: float | None = None, limit: int = 30) -> dict:
    """EXPERIMENTAL. Airflow and heat solved together: a heat change (extra_heat_kw, a fire,
    cooling as negative kW, or an airflow change) changes the air density and with it the
    natural ventilation pressure in every inclined airway (g * dz * delta rho); the airflow
    is re-solved until it settles. Returns the airways whose flow changed most against the
    frozen-NVP what_if answer, reversed airways and any airways that keep swinging."""
    from . import natural
    m = _load(path)
    r = natural.heat_coupled(m, {str(k): float(v) for k, v in (extra_heat_kw or {}).items()},
                             {str(k): float(v) for k, v in (resistance_scale or {}).items()},
                             {str(u) for u in (fans_off or [])},
                             {str(k): float(v) for k, v in (fan_speed or {}).items()},
                             surface_temp)
    return natural.summarise(m, r, limit)


@mcp.tool()
def fire_scenario(path: str, fire_unique_no: str, heat_kw: float, co_m3s: float = 0.0,
                  smoke_m3s: float = 0.0, duration_s: float = 1800.0,
                  threshold_ppm: float = 25.0, limit: int = 20) -> dict:
    """EXPERIMENTAL, simplified fire (not VentFIRE). A steady fire of heat_kw in one airway:
    the airflow is re-solved with the buoyancy it creates (heat_airflow_coupled), airways
    that reverse are listed, and CO (co_m3s of pure gas, e.g. heat_kw x yield) and/or smoke
    is carried in time over the new airflow (contaminant_transient) from t = 0. Returns the
    airflow change, reversals, the hottest airways and when CO reaches threshold_ppm where.
    No fire growth, oxygen limit, throttling of hot air or smoke layering."""
    from . import natural, transient
    m = _load(path)
    uid = str(fire_unique_no)
    res = natural.heat_coupled(m, {uid: float(heat_kw)})
    air = natural.summarise(m, res, limit)
    rows = {m.value(r, "Unique No"): r for r in m.rows()}
    hot = sorted(res["temperatures"].items(), key=lambda kv: -kv[1]["t_out"])[:limit]
    out = {"fire": uid, "heat_kw": heat_kw, "airflow": air,
           "hottest": [{"Unique No": u, "Branch Name": m.value(rows[u], "Branch Name"),
                        "temp_out_C": round(d["t_out"], 1)} for u, d in hot]}
    gas = float(co_m3s) + float(smoke_m3s)
    if gas > 0:
        sm = transient.simulate(m, res["flow"], [{"airway": uid, "rate_m3s": gas}],
                                duration_s=duration_s, threshold_ppm=threshold_ppm,
                                dispersion=0.3)
        sm.pop("history_ppm", None)
        sm.pop("history_time_s", None)
        out["smoke"] = sm
    return out


@mcp.tool()
def diesel_exhaust(path: str, emission_g_per_kwh: float, load_factor: float = 1.0,
                   air_per_kw_m3s: float = 0.06, limit: int = 30) -> dict:
    """EXPERIMENTAL, not compared with Ventsim. Diesel particulate (DPM) concentration from
    the diesel engines in the model ('dieselkw' x load_factor x emission_g_per_kwh, the
    engine's DPM emission factor in g/kWh, e.g. from its certificate), mixed along the
    saved airflow; and the airflow against air_per_kw_m3s for each engine."""
    m = _load(path)
    rows = {m.value(r, "Unique No"): r for r in m.rows()}
    src, engines = {}, []
    for u, r in rows.items():
        kw = m.num(r, "dieselkw")
        if kw <= 0:
            continue
        ef = float(emission_g_per_kwh)
        src[u] = kw * load_factor * ef / 3600.0  # g/s
        q = abs(m.num(r, "Quantity"))
        engines.append({"Unique No": u, "Branch Name": m.value(r, "Branch Name"), "diesel_kW": kw,
                        "emission_g_per_kwh": ef, "airflow_m3s": round(q, 2),
                        "required_m3s": round(kw * air_per_kw_m3s, 2), "enough_air": q >= kw * air_per_kw_m3s})
    c = thermo.concentrations(m, src, None, False)
    items = sorted(({"Unique No": u, "Branch Name": m.value(rows[u], "Branch Name"),
                     "dpm_mg_m3": round(d["c_out"] * 1000, 4)} for u, d in c.items()
                    if d["c_out"] > 0 and d["airflow"] > 1e-6), key=lambda i: -i["dpm_mg_m3"])
    return {"engines": engines, "airways_with_dpm": len(items), "items": items[:limit]}


@mcp.tool()
def compliance_check(path: str, limits: dict | None = None, check_wet_bulb: bool = True,
                     limit: int = 30) -> dict:
    """Airways outside ventilation limits: low and high air velocity (shafts have their own
    maximum), airflow per kW of diesel, wet-bulb temperature (from simulate_heat's model,
    as Ventsim saved it, when the file has a heat simulation) and walking distance to a
    refuge or the surface.
    The defaults are common practice values, not a particular regulation; pass your own in
    'limits': min_velocity_ms, max_velocity_ms, max_velocity_shaft_ms,
    air_per_diesel_kw_m3s, max_wet_bulb_C, max_escape_distance_m (null switches a check
    off). Closed and impassable airways are skipped."""
    m = _load(path)
    wb = None
    if check_wet_bulb and any(m.num(r, "Calc Sensible") for r in m.rows()):
        wb = {m.value(r, "Unique No"): m.num(r, "wb air out") for r in m.rows()}
    return design.compliance(m, limits, wb, limit)


@mcp.tool()
def fan_select(path: str, airflow: float, pressure: float, fans_in_parallel: int = 1,
               density: float = 1.2, max_speed_pct: float = 100.0, pressure_type: str = "static",
               limit: int = 10) -> dict:
    """Pick fans from the fan library stored in the model for a duty: total 'airflow' (m3/s)
    at 'pressure' (Pa, static or total) with 'fans_in_parallel' units. For each fan: the
    speed at which it meets the duty (affinity laws), efficiency, power per fan and margin
    to the stall peak; suitable fans (speed <= max_speed_pct, right of the stall peak)
    ranked by power."""
    if pressure_type not in ("static", "total"):
        raise ValueError("pressure_type must be 'static' or 'total'")
    return design.fan_select(_load(path), airflow, pressure, fans_in_parallel, density,
                             max_speed_pct, pressure_type, limit)


@mcp.tool()
def energy_report(path: str, price_per_kwh: float, hours_per_year: float = 8760.0,
                  limit: int = 20) -> dict:
    """Fan power (as saved), yearly energy and cost at 'price_per_kwh', and where the air
    power goes: the airways with the largest frictional pressure drop x airflow, and the
    part lost in doors, regulators and stoppings."""
    return design.energy(_load(path), price_per_kwh, hours_per_year, limit)


@mcp.tool()
def calibrate_airflow(path: str, measured: dict[str, float], adjustable: list[str] | None = None,
                      max_factor: float = 20.0, from_inputs: bool = False) -> dict:
    """EXPERIMENTAL. Fit airway resistances to survey measurements: 'measured' = {Unique
    No: airflow m3/s}; 'adjustable' = airways whose resistance may change (default: the
    measured ones). Returns the resistance factors, the airflow before and after at the
    measured airways, and the remaining misfit. Feed the factors to what_if /
    simulate_airflow as resistance_scale, or write them with edit_airways (kFactor).
    Measurements that cannot tell airways apart (airways in series) get the smallest
    change; check 'at_limit'."""
    r = calib.calibrate(_load(path), {str(k): float(v) for k, v in measured.items()},
                        [str(u) for u in adjustable] if adjustable else None, max_factor,
                        from_inputs)
    r.pop("flows")
    r["factors"] = {u: round(v, 4) for u, v in r["factors"].items()}
    for k in ("before", "after"):
        r[k] = {u: round(v, 3) for u, v in r[k].items()}
    r["rms_rel_error_before"] = round(r["rms_rel_error_before"], 5)
    r["rms_rel_error_after"] = round(r["rms_rel_error_after"], 5)
    return r


@mcp.tool()
def write_results(path: str, out_path: str, resistance_scale: dict[str, float] | None = None,
                  fans_off: list[str] | None = None, fan_speed: dict[str, float] | None = None,
                  airflow: str = "saved", with_heat: bool = True) -> dict:
    """EXPERIMENTAL. Copy the model to 'out_path' with this server's results written into
    it, so Ventsim and the other tools see them: airflow ('Quantity', 'Dry Massflow'),
    pressures at both ends, the airway pressure drop and the fan pressure, from the what_if
    solver (airflow='saved', default: the saved state plus the changes given) or from
    simulate_airflow (airflow='simulated', inputs only, less accurate); with_heat also the
    dry- and wet-bulb temperatures from simulate_heat. Ventsim stores airflow positive
    along each airway; an airway whose air now runs backwards is written negative and
    counted in 'reversed'. Other saved results (heat terms, gases) stay as they were;
    re-simulate in Ventsim before relying on the copy. The changes themselves are written
    into the inputs (resistance, Fan Off, Fan Speed). Never overwrites a file."""
    src, dst = _out_path(path, out_path)
    m = vsm.parse(src)
    rs = {str(k): float(v) for k, v in (resistance_scale or {}).items()}
    off = {str(u) for u in (fans_off or [])}
    sp = {str(k): float(v) for k, v in (fan_speed or {}).items()}
    if airflow == "simulated":
        sol = solver.simulate(m, resistance_scale=rs, fans_off=off, fan_speed=sp)
    elif airflow == "saved":
        sol = solver.solve(m, resistance_scale=rs, fans_off=off, fan_speed=sp)
    else:
        raise ValueError("airflow must be 'saved' or 'simulated'")
    P = sol["P"]
    flow = {u: float(q) for u, q in zip(sol["uid"], sol["Q"])}
    # the changes go into the inputs too, so a re-simulation in Ventsim keeps them
    index0 = {m.value(m.row(n), "Unique No"): n for n in range(len(m.row_indexes))}
    for u in set(rs) | off | set(sp):
        if u not in index0:
            raise ValueError(f"no airway with Unique No {u}")
        n = index0[u]
        cells = m.row(n)
        if u in rs and m.num(cells, "Resistance Total") > 0:
            # as a custom resistance: Ventsim recomputes AUTO resistances from geometry
            edit.set_custom_resistance(m, cells, m.num(cells, "Resistance Total") * rs[u])
        if u in off and "Fan Off" in m._col:
            cells[m.col("Fan Off")] = "True"
        if u in sp and "Fan Speed" in m._col:
            cells[m.col("Fan Speed")] = f"{sp[u]:g}"
        m.lines[m.row_indexes[n]] = "	".join(cells)
    heat_run = any(m.num(r, "Calc Sensible") for r in m.rows())
    temps = thermo.temperatures(m, flow) if with_heat and heat_run else {}
    index = {m.value(m.row(n), "Unique No"): n for n in range(len(m.row_indexes))}
    reversed_ = 0
    for b_, q in zip(sol["branches"], sol["Q"]):
        i, j, R, curve, uid, nv = b_[0], b_[1], b_[2], b_[3], b_[5], b_[10]
        q = float(q)
        n = index[uid]
        cells = m.row(n)
        rho = thermo._density(m, cells)
        drop = R * q * abs(q)
        vals = [("Quantity", q), ("Dry Massflow", rho * q), ("Pressure From", P[i]),
                ("Pressure To", P[j]), ("Pressure Branch", -drop)]
        if curve is not None:
            vals.append(("Pressure Fan", drop - (P[i] - P[j] + nv)))
        reversed_ += q < 0 < m.num(cells, "Quantity")
        for col, val in vals:
            if col in m._col:
                cells[m.col(col)] = f"{float(val):.9g}"
        if uid in temps:
            t = temps[uid]
            for col, key in (("db air In", "t_in"), ("db air out", "t_out"), ("wb air In", "wb_in"),
                             ("wb air out", "wb_out")):
                if col in m._col:
                    cells[m.col(col)] = f"{t[key]:.7g}"
        m.lines[m.row_indexes[n]] = "	".join(cells)
    vsm.dump(m, dst, exclusive=True)
    return {"written": dst, "airways": len(flow), "reversed": int(reversed_),
            "airflow": "simulated" if airflow == "simulated" else "what_if solver",
            "temperatures": bool(temps), "converged": sol["residual"] < 0.05}


@mcp.tool()
def hvac_layout(path: str) -> dict:
    """Read-only. Rooms and doors of a building HVAC model (ROOMS and DOORS sections): each
    room's plan polygon and the loose duct ends inside it, and each door's size and the two
    rooms it joins (-1 = outside). HVAC airflow through rooms is not solved (see ROADMAP
    #32); the field readings are inferred from Ventsim's examples, not documented."""
    from . import hvac
    m = _load(path)
    lay = hvac.layout(m)
    by_room: dict[int, list[int]] = defaultdict(list)
    for end, room in lay["end_room"].items():
        by_room[room].append(end)
    rooms_out = [{"index": r["index"], "origin": [round(v, 3) for v in r["origin"]],
                  "height_m": r["height"], "corners": len(r["polygon"]),
                  "duct_ends": len(by_room.get(r["index"], []))} for r in lay["rooms"]]
    doors_out = []
    for d in lay["doors"]:
        try:
            a, b = hvac.door_rooms(d)
        except ValueError:
            a = b = None
        doors_out.append({"rooms": [a, b], "height_m": d["height"], "width_m": d["width"],
                          "at": [round(v, 3) for v in d["point"]]})
    return {"rooms": len(rooms_out), "doors": len(doors_out),
            "loose_duct_ends": lay["loose_duct_ends"],
            "duct_ends_in_rooms": len(lay["end_room"]),
            "corner_offset_reading": lay["offset_reading"],
            "room_list": rooms_out, "door_list": doors_out,
            "note": "inferred file layout; airflow through rooms is not simulated"}


@mcp.tool()
def shortest_path(path: str, from_unique_no: str, to_unique_no: str, weight: str = "distance",
                  mode: str = "any", max_angle_deg: float = 30.0,
                  min_area_m2: float = 0.0) -> dict:
    """EXPERIMENTAL. Shortest route between two airways over the network (Ventsim's Shortest
    Path). weight: 'distance' (Length), 'resistance' (Resistance Total) or 'hops'. mode:
    'any', 'horizontal' (airways inclined less than max_angle_deg) or 'follow_airflow'
    (along the airflow only). min_area_m2 leaves out small airways such as vent ducts.
    Returns the airway Unique Nos in order with total length and resistance."""
    from . import analysis
    return analysis.shortest_path(_load(path), str(from_unique_no), str(to_unique_no), weight,
                                  mode, max_angle_deg, min_area_m2)


@mcp.tool()
def sensitivity(path: str, targets: list[str] | None = None, runs: int = 100,
                spread_pct: float = 10.0) -> dict:
    """EXPERIMENTAL. Monte Carlo sensitivity of airflow to airway resistances (Ventsim's
    Sensitivity, resistance mode): each resistance varied by up to +/- spread_pct, the
    network re-solved 'runs' times. Gives mean, standard deviation, deviation % and the share
    of runs within 5 % of the mean, for each target airway (default: all)."""
    from . import analysis
    return analysis.sensitivity(_load(path), targets, runs, spread_pct)


@mcp.tool()
def heat_sensitivity(path: str, targets: list[str] | None = None, runs: int = 50,
                     spread_pct: float = 20.0) -> dict:
    """EXPERIMENTAL. Monte Carlo sensitivity of temperatures to heat inputs (Ventsim's
    Sensitivity, heat mode): every airway's heat varied by up to +/- spread_pct, the heat
    network re-mixed 'runs' times with the airflow held. Mean, deviation and range of the
    leaving wet and dry bulb for each target airway (default: the 20 hottest)."""
    from . import analysis
    return analysis.heat_sensitivity(_load(path),
                                     [str(t) for t in targets] if targets else None,
                                     runs, spread_pct)


@mcp.tool()
def goal_seek(path: str, fan_unique_no: str, target_unique_no: str, target_m3s: float,
              speed_min: float = 20.0, speed_max: float = 200.0) -> dict:
    """EXPERIMENTAL. Fan speed (% of curve speed) that gives target_m3s in one airway
    (Ventsim's Goal Seek, fan speed mode), by bisection. The model is not changed: apply the
    result with edit_airways (Fan Speed) and confirm in Ventsim."""
    from . import analysis
    return analysis.goal_seek(_load(path), fan_unique_no, target_unique_no, target_m3s,
                              speed_min, speed_max)


@mcp.tool()
def radon_steady(path: str, surface_bq_s_m2: dict[str, float] | None = None,
                 point_bq_s: dict[str, float] | None = None, hours_per_year: float = 2000.0,
                 msv_per_mj_h_m3: float = 3.0) -> dict:
    """EXPERIMENTAL. Steady-state radon (Bq/m3 and pCi/l) in every airway from surface
    exhalation (Bq/s/m2 per airway, over its wall area) and point sources (Bq/s per airway),
    carried by the airflow. Progeny: air age since intake, equilibrium factor (Bateman
    ingrowth, no plate-out: an upper estimate), EEC, working level (WL), WLM/year and
    effective dose in mSv/year over hours_per_year occupancy with the ICRP 137 coefficient
    (msv_per_mj_h_m3, default 3)."""
    from . import analysis
    return analysis.radon_steady(_load(path), surface_bq_s_m2, point_bq_s, hours_per_year,
                                 msv_per_mj_h_m3)


@mcp.tool()
def fan_upgrade_npv(power_now_kw: float, power_new_kw: float, hours_per_year: float,
                    price_per_kwh: float, capex: float, life_years: int,
                    discount_rate: float = 0.1) -> dict:
    """Experimental. Net present value and simple payback of changing a fan from
    power_now_kw to power_new_kw (energy saving at price_per_kwh over life_years, discounted,
    minus capex). A generic calculator, not Ventsim's costing model."""
    from . import finance
    return finance.fan_upgrade_npv(power_now_kw, power_new_kw, hours_per_year, price_per_kwh,
                                   capex, life_years, discount_rate)


@mcp.tool()
def goal_seek_regulator(path: str, regulator_unique_no: str, target_unique_no: str,
                        target_m3s: float | None = None, target_velocity: float | None = None,
                        target_pressure_pa: float | None = None,
                        factor_min: float = 0.01, factor_max: float = 10000.0) -> dict:
    """EXPERIMENTAL. Resistance factor on one airway (regulator, door, damper) that gives
    target_m3s, target_velocity (m/s) or target_pressure_pa (pressure drop across the
    target airway, which may be the regulator itself) (Ventsim's Goal Seek, resistance
    mode), by bisection with the what_if solver. The model is not changed."""
    from . import analysis
    return analysis.goal_seek_regulator(_load(path), str(regulator_unique_no),
                                        str(target_unique_no), target_m3s, target_velocity,
                                        target_pressure_pa, factor_min, factor_max)


@mcp.tool()
def compare_survey(path: str, measured: dict[str, float] | None = None,
                   csv_path: str | None = None, tolerance_pct: float = 10.0,
                   min_airflow: float = 0.5) -> dict:
    """EXPERIMENTAL. Compare survey readings with the airflow saved in the model.
    'measured' = {Unique No: airflow m3/s}, or {"v:<Unique No>": velocity m/s}; or a CSV
    (VentLOG export, spreadsheet) with an airway column (Unique No / uid / airway) and an
    airflow (Quantity / airflow / q) or velocity (velocity / v) column. Flags readings off by
    more than tolerance_pct (or min_airflow m3/s) and reversed directions; feed the same
    readings to calibrate_airflow to fit resistances."""
    from . import survey
    if (measured is None) == (csv_path is None):
        raise ValueError("give exactly one of measured and csv_path")
    data = survey.read_csv(_resolve_read_path(csv_path)) if csv_path else {str(k): float(v) for k, v in measured.items()}
    return survey.compare(_load(path), data, tolerance_pct, min_airflow)


@mcp.tool()
def airway_size_economics(airflow_m3s: float, length_m: float, widths_m: list[float],
                          height_ratio: float = 1.0, k_factor: float = 0.012,
                          excavation_cost_per_m3: float = 100.0, price_per_kwh: float = 0.1,
                          hours_per_year: float = 8760.0, fan_efficiency_pct: float = 70.0,
                          life_years: int = 10, discount_rate: float = 0.1) -> dict:
    """Experimental. Economic airway size: excavation cost against discounted fan energy
    cost for each width given (rectangular, height = width * height_ratio, Atkinson
    friction). Returns the table and the cheapest size. Not Ventsim's costing model."""
    from . import finance
    return finance.airway_size_economics(airflow_m3s, length_m, widths_m, height_ratio,
                                         k_factor, excavation_cost_per_m3, price_per_kwh,
                                         hours_per_year, fan_efficiency_pct, life_years,
                                         discount_rate)


@mcp.tool()
def duct_leakage(length_m: float, diameter_m: float, leakage_m3s_per_100m_at_1kpa: float,
                 face_airflow_m3s: float | None = None, fan_airflow_m3s: float | None = None,
                 k_factor: float = 0.0037, fan_efficiency_pct: float = 65.0) -> dict:
    """Experimental. Auxiliary (forcing or exhausting) duct with leakage along its length:
    give the airflow needed at the face to get the fan airflow, pressure and power, or the
    fan airflow to get what reaches the face. Leakage is the airflow lost through 100 m of
    duct at 1 kPa; friction by Atkinson with k_factor. Returns a profile along the duct."""
    from . import duct
    return duct.duct_leakage(length_m, diameter_m, leakage_m3s_per_100m_at_1kpa,
                             face_airflow_m3s, fan_airflow_m3s, k_factor,
                             fan_efficiency_pct=fan_efficiency_pct)


@mcp.tool()
def import_dxf(path: str, out_path: str, dxf_path: str, like_unique_no: str,
               layers: list[str] | None = None, width: float | None = None,
               height: float | None = None, name: str = "dxf") -> dict:
    """EXPERIMENTAL. Add airways to a copy of the model from a DXF drawing: every LINE and
    every LWPOLYLINE/POLYLINE segment (optionally only on 'layers') becomes an airway with
    the size, shape and friction of airway 'like_unique_no' (or width/height). Ends within
    5 cm join existing airway ends, as in add_airways. Coordinates are taken as metres in
    the model's own system. Needs the optional ezdxf package."""
    from . import dxf
    _require_write()
    safe_dxf = _resolve_read_path(dxf_path)
    segs = dxf.read_dxf_segments(safe_dxf, layers)
    if not segs:
        raise ValueError("no LINE or polyline segments found (check the layer names)")
    items = [{"like": str(like_unique_no), "start": list(a), "end": list(b),
              "name": f"{name} {i + 1}", "width": width, "height": height}
             for i, (a, b) in enumerate(segs)]
    r = add_airways(path, out_path, items)
    r["segments_read"] = len(segs)
    return r


@mcp.tool()
def export_dxf(path: str, out_path: str) -> str:
    """Experimental. Write the airways of the simulated stage to a DXF file (one LINE per
    airway, end 1 to end 2, in metres) for AutoCAD or other CAD. Needs the optional ezdxf
    package. Never overwrites the source model."""
    from . import dxf
    src, dst = _resolve_write_path(path, out_path, (".dxf",))
    assert src is not None
    n = dxf.export_airways_dxf(vsm.parse(src), dst, exclusive=True)
    return f"{n} airways written to {dst}"


_sync_mcp_tools()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ventsim-mcp",
        description="MCP server for reading and inspecting Ventsim .vsm models (read-only by default).",
    )
    parser.add_argument(
        "--allow-write",
        action="store_true",
        default=_parse_bool_env("VENTSIM_ALLOW_WRITE"),
        help="Enable disk-writing tools (export_csv, render_network, edit/fix/add/write/dxf).",
    )
    parser.add_argument(
        "--root",
        action="append",
        dest="roots",
        default=None,
        help="Allow file access only inside this directory (repeatable; overrides VENTSIM_ALLOWED_ROOTS).",
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="Print active MCP tool names as JSON and exit.",
    )
    args = parser.parse_args(argv)
    configure(
        allow_write=args.allow_write,
        allowed_roots=args.roots if args.roots is not None else [str(r) for r in _parse_roots_env()],
    )
    if args.list_tools:
        import asyncio
        tools = asyncio.run(mcp.list_tools())
        print(json.dumps(sorted(t.name for t in tools)))
        return
    mcp.run()


if __name__ == "__main__":
    main()
