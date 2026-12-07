"""API auth guard for explicitly secured deployments."""
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from deployment.api.security import SecurityMiddleware


async def sample(request):
    return JSONResponse({"ok": True})


def make_client():
    app = Starlette(routes=[Route("/livez", sample), Route("/api/v1/sample", sample)])
    app.add_middleware(SecurityMiddleware)
    return TestClient(app)


def test_required_key_missing_stops_startup(monkeypatch):
    monkeypatch.setenv("SA_ZD_NIDS_REQUIRE_API_KEY", "1")
    monkeypatch.delenv("SA_ZD_NIDS_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="SA_ZD_NIDS_API_KEY"):
        with make_client():
            pytest.fail("startup must fail before requests are accepted")


def test_key_check_keeps_probe_access_and_rejects_invalid_header(monkeypatch):
    monkeypatch.setenv("SA_ZD_NIDS_REQUIRE_API_KEY", "1")
    monkeypatch.setenv("SA_ZD_NIDS_API_KEY", "synthetic-test-only")
    monkeypatch.setenv("SA_ZD_NIDS_RATE_LIMIT_PER_MINUTE", "0")
    with make_client() as client:
        assert client.get("/livez").status_code == 200
        assert client.get("/api/v1/sample").status_code == 401
        assert client.get("/api/v1/sample", headers=[(b"X-API-Key", b"\xe9")]).status_code == 401
        assert client.get("/api/v1/sample", headers={"X-API-Key": "synthetic-test-only"}).status_code == 200
