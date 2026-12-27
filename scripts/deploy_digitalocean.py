"""Create or update the API-only DigitalOcean App Platform deployment."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.digitalocean.com/v2"


def api_request(path: str, token: str, *, method: str = "GET", payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        API + path,
        data=body,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise RuntimeError(f"DigitalOcean API {error.code}: {detail}") from error


def main() -> None:
    token = os.environ.get("DIGITALOCEAN_API_KEY")
    if not token:
        raise RuntimeError("DIGITALOCEAN_API_KEY is required")
    spec = json.loads((ROOT / ".do" / "app.json").read_text())
    for service in spec.get("services", []):
        for variable in service.get("envs", []):
            if variable["key"] in {"DO_TURCO_ACCESS", "DO_TURCO_SECRET"}:
                value = os.environ.get(variable["key"])
                if not value:
                    raise RuntimeError(f"{variable['key']} is required")
                variable["value"] = value

    apps = api_request("/apps?per_page=200", token).get("apps", [])
    existing = next(
        (app for app in apps if app.get("spec", {}).get("name") == spec["name"]),
        None,
    )
    if existing:
        result = api_request(
            f"/apps/{existing['id']}", token, method="PUT", payload={"spec": spec}
        )
    else:
        result = api_request("/apps", token, method="POST", payload={"spec": spec})
    app = result["app"]
    if existing:
        # Spec updates can reuse the revision cached at app creation. Explicitly
        # create a forced deployment so every update pulls the current main branch.
        deployment = api_request(
            f"/apps/{app['id']}/deployments",
            token,
            method="POST",
            payload={"force_build": True},
        )["deployment"]
    else:
        deployment = (
            app.get("active_deployment") or app.get("in_progress_deployment") or {}
        )
    print(
        json.dumps(
            {
                "id": app["id"],
                "name": app["spec"]["name"],
                "url": app.get("default_ingress"),
                "deployment_id": deployment.get("id"),
                "deployment_phase": deployment.get("phase"),
                "services": [service["name"] for service in app["spec"]["services"]],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
