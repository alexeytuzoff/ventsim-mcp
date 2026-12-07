"""Security and hardening tests for ventsim-mcp (synthetic models only)."""
import asyncio
import gzip
import json
import os
import subprocess
import sys

import pytest

from ventsim_mcp import analysis, optimize, server, solver, transient, vsm


def test_default_read_only_hides_and_blocks_write_tools(model_path, tmp_path):
    server.configure(allow_write=False, allowed_roots=())
    tools = asyncio.run(server.mcp.list_tools())
    names = {t.name for t in tools}
    assert len(names) == 43
    assert names.isdisjoint(server.WRITE_TOOLS)
    for t in tools:
        assert t.annotations is not None
        assert t.annotations.readOnlyHint is True

    # Read tools still work in read-only mode
    summary = server.model_summary(model_path)
    assert summary["airways"] == 3

    # All 8 write tools are blocked in read-only mode
    with pytest.raises(PermissionError, match="read-only"):
        server.export_csv(model_path, str(tmp_path / "out.csv"))
    with pytest.raises(PermissionError, match="read-only"):
        server.render_network(model_path, str(tmp_path / "out.svg"))
    with pytest.raises(PermissionError, match="read-only"):
        server.edit_airways(model_path, str(tmp_path / "out.vsm"), [])
    with pytest.raises(PermissionError, match="read-only"):
        server.fix_model(model_path, str(tmp_path / "out.vsm"))
    with pytest.raises(PermissionError, match="read-only"):
        server.add_airways(model_path, str(tmp_path / "out.vsm"), [])
    with pytest.raises(PermissionError, match="read-only"):
        server.write_results(model_path, str(tmp_path / "out.vsm"))
    with pytest.raises(PermissionError, match="read-only"):
        server.import_dxf(model_path, str(tmp_path / "out.vsm"), str(tmp_path / "in.dxf"), "2")
    with pytest.raises(PermissionError, match="read-only"):
        server.export_dxf(model_path, str(tmp_path / "out.dxf"))


def test_cli_module_registers_all_tools_in_read_only_and_write_modes():
    env = {k: v for k, v in os.environ.items() if k not in ("VENTSIM_ALLOW_WRITE", "VENTSIM_ALLOWED_ROOTS")}
    ro = subprocess.run(
        [sys.executable, "-m", "ventsim_mcp.server", "--list-tools"],
        capture_output=True, text=True, check=True, env=env,
    )
    ro_tools = set(json.loads(ro.stdout))
    assert len(ro_tools) == 43
    # Verify tools defined at end of server.py are registered when launched via python -m
    assert {"hvac_layout", "shortest_path", "compare_survey", "duct_leakage"} <= ro_tools
    assert ro_tools.isdisjoint(server.WRITE_TOOLS)

    rw = subprocess.run(
        [sys.executable, "-m", "ventsim_mcp.server", "--allow-write", "--list-tools"],
        capture_output=True, text=True, check=True, env=env,
    )
    rw_tools = set(json.loads(rw.stdout))
    assert len(rw_tools) == 51
    assert server.WRITE_TOOLS <= rw_tools


def test_allowed_roots_blocks_traversal_and_symlink_escape(model_path, tmp_path):
    allowed = tmp_path / "sandbox"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    inside_model = allowed / "m.vsm"
    inside_model.write_bytes(open(model_path, "rb").read())
    outside_model = outside / "secret.vsm"
    outside_model.write_bytes(open(model_path, "rb").read())
    link = allowed / "escape.vsm"
    link.symlink_to(outside_model)

    server.configure(allow_write=True, allowed_roots=[str(allowed)])
    assert server.model_summary(str(inside_model))["airways"] == 3
    with pytest.raises(PermissionError, match="outside allowed root"):
        server.model_summary(str(outside_model))
    with pytest.raises(PermissionError, match="outside allowed root"):
        server.model_summary(str(allowed / ".." / "outside" / "secret.vsm"))
    with pytest.raises(PermissionError, match="outside allowed root"):
        server.model_summary(str(link))
    with pytest.raises(PermissionError, match="outside allowed root"):
        server.export_csv(str(inside_model), str(outside / "out.csv"))

    # compare_survey CSV outside root is also blocked
    outside_csv = outside / "survey.csv"
    outside_csv.write_text("Unique No,Quantity\n1,10\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="outside allowed root"):
        server.compare_survey(str(inside_model), csv_path=str(outside_csv))


def test_export_csv_no_overwrite_extension_and_formula_neutralization(model_path, tmp_path):
    server.configure(allow_write=True, allowed_roots=[str(tmp_path)])
    # Create a model with spreadsheet-formula cells and a plain negative number in Notes
    poisoned = tmp_path / "poisoned.vsm"
    server.edit_airways(model_path, str(poisoned), [
        {"unique_no": "2", "field": "Branch Name", "value": "=CMD|' /C calc'!A0"},
        {"unique_no": "1", "field": "Notes", "value": "-CMD|evil"},
        {"unique_no": "3", "field": "Notes", "value": "-12.5"},
    ])
    cols = ["Unique No", "Branch Name", "Notes", "Quantity"]
    # Refuses non-.csv extension and overwriting existing files
    with pytest.raises(ValueError, match=r"\.csv"):
        server.export_csv(str(poisoned), str(tmp_path / "evil.txt"), columns=cols)
    out = tmp_path / "export.csv"
    server.export_csv(str(poisoned), str(out), columns=cols)
    with pytest.raises(ValueError, match="already exists"):
        server.export_csv(str(poisoned), str(out), columns=cols)

    text = out.read_text(encoding="utf-8-sig")
    assert "'=CMD|' /C calc'!A0" in text
    assert "'-CMD|evil" in text
    # Plain negative numeric values are NOT corrupted with a leading quote
    assert ",-12.5," in text
    assert "'-12.5" not in text


def test_add_airways_rejects_line_injection_and_leaves_no_file_on_duplicate(model_path, tmp_path):
    server.configure(allow_write=True, allowed_roots=[str(tmp_path)])
    with pytest.raises(ValueError, match="tabs or line breaks"):
        server.add_airways(model_path, str(tmp_path / "inj.vsm"), [
            {"like": "2", "start": [100, 0, 0], "end": [100, 100, 0], "name": "bad\r\n99\tfake"}
        ])
    assert not (tmp_path / "inj.vsm").exists()

    dup_out = tmp_path / "dup.vsm"
    with pytest.raises(ValueError, match="duplicate"):
        server.add_airways(model_path, str(dup_out), [
            {"like": "2", "start": [100, 0, 0], "end": [100, 100, 0], "name": "dup-a"},
            {"like": "2", "start": [100, 0, 0], "end": [100, 100, 0], "name": "dup-b"},
        ])
    assert not dup_out.exists()


def test_vsm_gzip_bomb_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(vsm, "MAX_DECOMPRESSED_BYTES", 1024)
    bomb = tmp_path / "bomb.vsm"
    bomb.write_bytes(gzip.compress(b"A" * 4096))
    with pytest.raises(ValueError, match="decompressed Ventsim file exceeds"):
        vsm.read_lines(str(bomb))


def test_solver_and_numeric_input_validation(model_path):
    m = vsm.parse(model_path)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive finite"):
            solver.solve(m, resistance_scale={"2": bad})
        with pytest.raises(ValueError, match="positive finite"):
            solver.simulate(m, resistance_scale={"2": bad})
    with pytest.raises(ValueError, match="spread_pct"):
        analysis.sensitivity(m, runs=5, spread_pct=100.0)
    with pytest.raises(ValueError, match="dt_s"):
        transient.simulate(m, releases=[{"airway": "1", "rate_m3s": 1.0}], duration_s=10.0, dt_s=0.0)
    with pytest.raises(ValueError, match="step"):
        optimize.optimize_fans(m, min_flow={"2": 5.0}, step=0.0)
