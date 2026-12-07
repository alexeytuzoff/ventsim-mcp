"""Shared fixtures: the synthetic model lives in test_vsm.py."""
import pytest
from ventsim_mcp import server

from test_vsm import model_path  # noqa: F401
from test_natural import shaft_path  # noqa: F401


@pytest.fixture(autouse=True)
def _enable_writes_for_functional_tests(request):
    """Existing functional tests exercise write tools directly; security tests test default read-only mode."""
    prev_write = server._ALLOW_WRITE
    prev_roots = server._ALLOWED_ROOTS
    if request.module.__name__ != "test_security":
        server.configure(allow_write=True, allowed_roots=())
    try:
        yield
    finally:
        server.configure(allow_write=prev_write, allowed_roots=[str(r) for r in prev_roots])
