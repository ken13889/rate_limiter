"""Helpers for shipping, exporting, and importing the bundled Grafana dashboard."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, cast
from urllib import error, request

from .rate_limiter import get_packaged_dashboard_json, get_packaged_dashboard_text

DASHBOARD_FILENAME = "rate-limiter-observability-dashboard.json"
DEFAULT_GRAFANA_TIMEOUT_SECONDS = 30.0
_PLACEHOLDER_TO_ARG = {
    "$ds_prometheus": "prometheus_uid",
    "$ds_loki": "loki_uid",
    "$ds_tempo": "tempo_uid",
}


def load_grafana_dashboard() -> dict[str, Any]:
    """Load the bundled dashboard definition."""

    return get_packaged_dashboard_json(DASHBOARD_FILENAME)


def write_grafana_dashboard(destination: str | Path) -> Path:
    """Write the bundled dashboard JSON to a file path."""

    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(get_packaged_dashboard_text(DASHBOARD_FILENAME), encoding="utf-8")
    return target


def prepare_grafana_dashboard(
    *,
    prometheus_uid: str,
    loki_uid: str | None = None,
    tempo_uid: str | None = None,
    dashboard_uid: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    """Return a dashboard payload with datasource placeholders resolved."""

    if not prometheus_uid.strip():
        raise ValueError("prometheus_uid must be a non-empty string")

    replacements = {
        "$ds_prometheus": prometheus_uid,
        "$ds_loki": loki_uid,
        "$ds_tempo": tempo_uid,
    }
    dashboard = cast(dict[str, Any], json.loads(json.dumps(load_grafana_dashboard())))
    dashboard["id"] = None
    if dashboard_uid is not None:
        dashboard["uid"] = dashboard_uid
    if title is not None:
        dashboard["title"] = title

    _replace_datasource_placeholders(dashboard, replacements)
    if isinstance(dashboard.get("panels"), list):
        dashboard["panels"] = _prune_unresolved_panels(
            cast(list[dict[str, Any]], dashboard["panels"]),
            replacements,
        )
    dashboard["__requires"] = _prune_missing_requirements(
        cast(list[dict[str, Any]], dashboard.get("__requires", [])),
        replacements,
    )
    return dashboard


def import_grafana_dashboard(
    *,
    grafana_url: str,
    api_token: str,
    prometheus_uid: str,
    loki_uid: str | None = None,
    tempo_uid: str | None = None,
    folder_uid: str | None = None,
    dashboard_uid: str | None = None,
    title: str | None = None,
    overwrite: bool = True,
    timeout_seconds: float = DEFAULT_GRAFANA_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Import the bundled dashboard into Grafana using the HTTP API."""

    if not grafana_url.strip():
        raise ValueError("grafana_url must be a non-empty string")
    if not api_token.strip():
        raise ValueError("api_token must be a non-empty string")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be > 0")

    dashboard = prepare_grafana_dashboard(
        prometheus_uid=prometheus_uid,
        loki_uid=loki_uid,
        tempo_uid=tempo_uid,
        dashboard_uid=dashboard_uid,
        title=title,
    )
    payload: dict[str, Any] = {
        "dashboard": dashboard,
        "overwrite": overwrite,
    }
    if folder_uid is not None:
        payload["folderUid"] = folder_uid

    body = json.dumps(payload).encode("utf-8")
    endpoint = f"{grafana_url.rstrip('/')}/api/dashboards/db"
    req = request.Request(
        endpoint,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with request.urlopen(req, timeout=timeout_seconds) as response:
            response_text = response.read().decode("utf-8")
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Grafana dashboard import failed with HTTP {exc.code}: {detail}"
        ) from exc
    except error.URLError as exc:
        raise RuntimeError(f"Grafana dashboard import failed: {exc.reason}") from exc

    if not response_text.strip():
        return {}
    return cast(dict[str, Any], json.loads(response_text))


def main(argv: list[str] | None = None) -> int:
    """Entry point for the bundled Grafana dashboard CLI."""

    parser = argparse.ArgumentParser(prog="rate-limiter-grafana")
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser("export", help="Write the bundled dashboard to disk.")
    export_parser.add_argument("--output", required=True, help="Destination JSON file path.")

    import_parser = subparsers.add_parser("import", help="Import the bundled dashboard into Grafana.")
    import_parser.add_argument("--grafana-url", help="Grafana base URL. Defaults to GRAFANA_URL.")
    import_parser.add_argument("--api-token", help="Grafana API token. Defaults to GRAFANA_API_TOKEN.")
    import_parser.add_argument("--prometheus-uid", required=True, help="Grafana Prometheus datasource UID.")
    import_parser.add_argument("--loki-uid", help="Grafana Loki datasource UID.")
    import_parser.add_argument("--tempo-uid", help="Grafana Tempo datasource UID.")
    import_parser.add_argument("--folder-uid", help="Target Grafana folder UID.")
    import_parser.add_argument("--dashboard-uid", help="Override dashboard UID before import.")
    import_parser.add_argument("--title", help="Override dashboard title before import.")
    import_parser.add_argument("--no-overwrite", action="store_true", help="Do not overwrite an existing dashboard.")
    import_parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_GRAFANA_TIMEOUT_SECONDS,
        help="Grafana HTTP timeout in seconds.",
    )

    args = parser.parse_args(argv)
    if args.command == "export":
        path = write_grafana_dashboard(args.output)
        print(path)
        return 0

    grafana_url = args.grafana_url or os.getenv("GRAFANA_URL", "")
    api_token = args.api_token or os.getenv("GRAFANA_API_TOKEN", "")
    result = import_grafana_dashboard(
        grafana_url=grafana_url,
        api_token=api_token,
        prometheus_uid=args.prometheus_uid,
        loki_uid=args.loki_uid,
        tempo_uid=args.tempo_uid,
        folder_uid=args.folder_uid,
        dashboard_uid=args.dashboard_uid,
        title=args.title,
        overwrite=not args.no_overwrite,
        timeout_seconds=args.timeout_seconds,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _prune_unresolved_panels(
    panels: list[dict[str, Any]],
    replacements: dict[str, str | None],
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    for panel in panels:
        clone = cast(dict[str, Any], json.loads(json.dumps(panel)))
        child_panels = clone.get("panels")
        if isinstance(child_panels, list):
            clone["panels"] = _prune_unresolved_panels(
                cast(list[dict[str, Any]], child_panels),
                replacements,
            )
        if _contains_unresolved_placeholder(clone, replacements):
            continue
        kept.append(clone)
    return kept


def _prune_missing_requirements(
    requirements: list[dict[str, Any]],
    replacements: dict[str, str | None],
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for requirement in requirements:
        requirement_id = str(requirement.get("id", "")).strip().lower()
        if requirement.get("type") != "datasource":
            filtered.append(requirement)
            continue
        if requirement_id == "prometheus":
            filtered.append(requirement)
            continue
        placeholder = f"$ds_{requirement_id}"
        if replacements.get(placeholder):
            filtered.append(requirement)
    return filtered


def _replace_datasource_placeholders(
    node: Any,
    replacements: dict[str, str | None],
) -> None:
    if isinstance(node, dict):
        uid = node.get("uid")
        if isinstance(uid, str) and uid in replacements and replacements[uid] is not None:
            node["uid"] = replacements[uid]
        for value in node.values():
            _replace_datasource_placeholders(value, replacements)
        return
    if isinstance(node, list):
        for item in node:
            _replace_datasource_placeholders(item, replacements)


def _contains_unresolved_placeholder(
    node: Any,
    replacements: dict[str, str | None],
) -> bool:
    if isinstance(node, dict):
        uid = node.get("uid")
        if isinstance(uid, str) and uid in replacements and replacements[uid] is None:
            return True
        return any(_contains_unresolved_placeholder(value, replacements) for value in node.values())
    if isinstance(node, list):
        return any(_contains_unresolved_placeholder(item, replacements) for item in node)
    if isinstance(node, str) and node in replacements and replacements[node] is None:
        return True
    return False
