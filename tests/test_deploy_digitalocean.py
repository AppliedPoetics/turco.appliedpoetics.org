import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "deploy_digitalocean", Path("scripts/deploy_digitalocean.py")
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def app_spec():
    return {
        "services": [
            {
                "name": "api",
                "envs": [
                    {"key": "DO_TURCO_ACCESS", "value": ""},
                    {"key": "DO_TURCO_SECRET", "value": ""},
                ],
            }
        ]
    }


def existing_app():
    return {
        "id": "app",
        "spec": {
            "name": "app",
            "services": [
                {
                    "name": "api",
                    "envs": [
                        {"key": "DO_TURCO_ACCESS", "value": "EV1:encrypted-access"},
                        {"key": "DO_TURCO_SECRET", "value": "EV1:encrypted-secret"},
                    ],
                }
            ]
        }
    }


def test_existing_encrypted_space_credentials_are_reused(monkeypatch):
    monkeypatch.delenv("DO_TURCO_ACCESS", raising=False)
    monkeypatch.delenv("DO_TURCO_SECRET", raising=False)
    spec = app_spec()

    module.resolve_secret_values(spec, existing_app())

    assert [item["value"] for item in spec["services"][0]["envs"]] == [
        "EV1:encrypted-access",
        "EV1:encrypted-secret",
    ]


def test_existing_app_lookup_prefers_configured_app_id(monkeypatch):
    complete = existing_app()
    calls = []
    monkeypatch.setenv("DIGITALOCEAN_APP_ID", "app")

    def fake_api_request(path, token, **kwargs):
        calls.append(path)
        assert path == "/apps/app"
        return {"app": complete}

    monkeypatch.setattr(module, "api_request", fake_api_request)

    result = module.find_existing_app("token", {"name": "different-name"})

    assert result is complete
    assert calls == ["/apps/app"]


def test_existing_app_lookup_fetches_complete_record(monkeypatch):
    complete = existing_app()
    calls = []
    monkeypatch.delenv("DIGITALOCEAN_APP_ID", raising=False)

    def fake_api_request(path, token, **kwargs):
        calls.append(path)
        if path == "/apps?per_page=200":
            return {"apps": [{"id": "app", "spec": {"name": "app"}}]}
        assert path == "/apps/app"
        return {"app": complete}

    monkeypatch.setattr(module, "api_request", fake_api_request)

    result = module.find_existing_app("token", {"name": "app"})

    assert result is complete
    assert calls == ["/apps?per_page=200", "/apps/app"]


def test_plaintext_space_credentials_override_existing_values(monkeypatch):
    monkeypatch.setenv("DO_TURCO_ACCESS", "new-access")
    monkeypatch.setenv("DO_TURCO_SECRET", "new-secret")
    spec = app_spec()

    module.resolve_secret_values(spec, existing_app())

    assert [item["value"] for item in spec["services"][0]["envs"]] == [
        "new-access",
        "new-secret",
    ]


def test_missing_credentials_are_rejected_for_a_new_app(monkeypatch):
    monkeypatch.delenv("DO_TURCO_ACCESS", raising=False)
    monkeypatch.delenv("DO_TURCO_SECRET", raising=False)

    with pytest.raises(RuntimeError, match="DO_TURCO_ACCESS is required"):
        module.resolve_secret_values(app_spec())


def test_wait_for_deployment_returns_active_deployment(monkeypatch):
    monkeypatch.setattr(
        module,
        "api_request",
        lambda *args, **kwargs: {"deployment": {"id": "deployment", "phase": "ACTIVE"}},
    )

    result = module.wait_for_deployment("token", "app", "deployment", 30)

    assert result["phase"] == "ACTIVE"


def test_wait_for_deployment_rejects_failed_deployment(monkeypatch):
    monkeypatch.setattr(
        module,
        "api_request",
        lambda *args, **kwargs: {"deployment": {"id": "deployment", "phase": "ERROR"}},
    )

    with pytest.raises(RuntimeError, match="phase ERROR"):
        module.wait_for_deployment("token", "app", "deployment", 30)
