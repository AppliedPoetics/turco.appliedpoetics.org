"""Create or update the API-only DigitalOcean App Platform deployment."""

from __future__ import annotations

import argparse
import json
import os
import time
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


def resolve_secret_values(spec: dict, existing: dict | None = None) -> None:
    """Inject plaintext overrides or reuse encrypted values from the current app."""
    existing_services = {
        service.get("name"): service
        for service in (existing or {}).get("spec", {}).get("services", [])
    }
    for service in spec.get("services", []):
        existing_envs = {
            variable.get("key"): variable
            for variable in existing_services.get(service.get("name"), {}).get(
                "envs", []
            )
        }
        for variable in service.get("envs", []):
            if variable["key"] not in {"DO_TURCO_ACCESS", "DO_TURCO_SECRET"}:
                continue
            value = os.environ.get(variable["key"])
            if not value:
                value = existing_envs.get(variable["key"], {}).get("value")
            if not value:
                raise RuntimeError(
                    f"{variable['key']} is required when no existing encrypted value is available"
                )
            variable["value"] = value


def find_existing_app(token: str, spec: dict) -> dict | None:
    """Find the app and retrieve its complete spec, including encrypted values."""
    app_id = os.environ.get("DIGITALOCEAN_APP_ID")
    if app_id:
        return api_request(f"/apps/{app_id}", token)["app"]
    apps = api_request("/apps?per_page=200", token).get("apps", [])
    summary = next(
        (app for app in apps if app.get("spec", {}).get("name") == spec["name"]),
        None,
    )
    if summary is None:
        return None
    return api_request(f"/apps/{summary['id']}", token)["app"]


def wait_for_deployment(
    token: str, app_id: str, deployment_id: str, timeout_seconds: int
) -> dict:
    """Wait for an App Platform deployment to become active or fail."""
    deadline = time.monotonic() + timeout_seconds
    previous_phase = None
    while time.monotonic() < deadline:
        deployment = api_request(
            f"/apps/{app_id}/deployments/{deployment_id}", token
        )["deployment"]
        phase = deployment.get("phase", "UNKNOWN")
        if phase != previous_phase:
            print(f"Deployment {deployment_id} phase: {phase}", flush=True)
            previous_phase = phase
        if phase == "ACTIVE":
            return deployment
        if phase == "ERROR" or phase in {"CANCELED", "CANCELLED"}:
            raise RuntimeError(f"DigitalOcean deployment failed with phase {phase}")
        time.sleep(15)
    raise TimeoutError(
        f"DigitalOcean deployment {deployment_id} did not finish within "
        f"{timeout_seconds} seconds"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wait", action="store_true", help="Wait for deployment completion"
    )
    parser.add_argument(
        "--timeout", type=int, default=1800, help="Wait timeout in seconds"
    )
    args = parser.parse_args()
    token = os.environ.get("DIGITALOCEAN_API_KEY")
    if not token:
        raise RuntimeError("DIGITALOCEAN_API_KEY is required")
    spec = json.loads((ROOT / ".do" / "app.json").read_text())
    existing = find_existing_app(token, spec)
    resolve_secret_values(spec, existing)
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
        ),
        flush=True,
    )
    if args.wait:
        if not deployment.get("id"):
            raise RuntimeError("DigitalOcean did not return a deployment ID")
        wait_for_deployment(token, app["id"], deployment["id"], args.timeout)


if __name__ == "__main__":
    main()
