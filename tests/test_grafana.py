import json
from pathlib import Path
from typing import Any, cast
from urllib import request

from rate_limiter import get_packaged_dashboard_json
from rate_limiter.grafana import import_grafana_dashboard, prepare_grafana_dashboard, write_grafana_dashboard


def test_packaged_dashboard_is_available() -> None:
    dashboard = get_packaged_dashboard_json()
    assert isinstance(dashboard, dict)
    assert dashboard["title"]


def test_prepare_grafana_dashboard_replaces_datasource_uids() -> None:
    dashboard = prepare_grafana_dashboard(
        prometheus_uid="prom-main",
        loki_uid="loki-main",
        tempo_uid="tempo-main",
        title="Imported Rate Limiter",
    )
    payload = json.dumps(dashboard)
    assert "$ds_prometheus" not in payload
    assert "$ds_loki" not in payload
    assert "$ds_tempo" not in payload
    assert dashboard["title"] == "Imported Rate Limiter"


def test_write_grafana_dashboard_exports_json(tmp_path: Path) -> None:
    destination = tmp_path / "dashboard.json"
    written = write_grafana_dashboard(destination)
    assert written == destination
    assert destination.exists()
    assert json.loads(destination.read_text(encoding="utf-8"))["title"]


def test_import_grafana_dashboard_posts_expected_payload(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

        def read(self) -> bytes:
            return b'{"status":"success"}'

    def fake_urlopen(req: request.Request, timeout: float):
        body = req.data
        assert isinstance(body, bytes)
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        captured["body"] = json.loads(body.decode("utf-8"))
        captured["auth"] = req.get_header("Authorization")
        return FakeResponse()

    monkeypatch.setattr(request, "urlopen", fake_urlopen)

    response = import_grafana_dashboard(
        grafana_url="https://grafana.example.com",
        api_token="token-123",
        prometheus_uid="prom-main",
        loki_uid="loki-main",
        tempo_uid="tempo-main",
    )

    assert response["status"] == "success"
    assert captured["url"] == "https://grafana.example.com/api/dashboards/db"
    assert captured["auth"] == "Bearer token-123"
    payload = cast(dict[str, Any], captured["body"])
    assert payload["dashboard"]["id"] is None
