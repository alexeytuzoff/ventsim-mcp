"""Export airways as DXF lines (experimental). Needs the optional 'ezdxf' package."""
from __future__ import annotations

from . import vsm


def export_airways_dxf(model: vsm.Model, out_path: str, layer: str = "VENTSIM_AIRWAYS",
                       *, exclusive: bool = False) -> int:
    """Write every airway of the simulated stage as a LINE from its end 1 to end 2
    (X1,Y1,Z1 -> X2,Y2,Z2, metres). Returns the number of lines written."""
    import os
    try:
        import ezdxf
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("DXF export needs the optional package ezdxf (pip install ezdxf)") from e
    doc = ezdxf.new("R2010")
    doc.layers.add(layer)
    msp = doc.modelspace()
    n = 0
    mask = vsm.active_mask(model)
    for r, k in zip(model.rows(), mask):
        if not k:
            continue
        p1 = (model.num(r, "X1"), model.num(r, "Y1"), model.num(r, "Z1"))
        p2 = (model.num(r, "X2"), model.num(r, "Y2"), model.num(r, "Z2"))
        msp.add_line(p1, p2, dxfattribs={"layer": layer})
        n += 1
    if exclusive:
        flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL
                 | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
        fd = os.open(out_path, flags, 0o666)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            doc.write(stream)
    else:
        doc.saveas(out_path)
    return n


def read_dxf_segments(dxf_path: str, layers: list[str] | None = None,
                      min_length: float = 0.1) -> list[tuple[tuple, tuple]]:
    """Straight segments from LINE, LWPOLYLINE and POLYLINE entities (each polyline vertex
    pair is one airway), optionally only from the given layers. LWPOLYLINE takes its
    elevation as Z. Segments shorter than min_length (m) are skipped."""
    try:
        import ezdxf
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("DXF import needs the optional package ezdxf "
                           "(pip install ezdxf)") from e
    doc = ezdxf.readfile(dxf_path)
    want = {x.lower() for x in layers} if layers else None
    segs = []
    for e in doc.modelspace():
        if want is not None and e.dxf.layer.lower() not in want:
            continue
        t = e.dxftype()
        if t == "LINE":
            pairs = [(tuple(e.dxf.start), tuple(e.dxf.end))]
        elif t == "LWPOLYLINE":
            z = e.dxf.elevation if e.dxf.hasattr("elevation") else 0.0
            pts = [(x, y, z) for x, y in e.get_points("xy")]
            if e.closed and pts:
                pts.append(pts[0])
            pairs = list(zip(pts, pts[1:]))
        elif t == "POLYLINE":
            pts = [tuple(v.dxf.location) for v in e.vertices]
            if e.is_closed and pts:
                pts.append(pts[0])
            pairs = list(zip(pts, pts[1:]))
        else:
            continue
        for a, b in pairs:
            a = tuple(float(c) for c in (*a, 0.0)[:3])
            b = tuple(float(c) for c in (*b, 0.0)[:3])
            if sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5 >= min_length:
                segs.append((a, b))
    return segs
