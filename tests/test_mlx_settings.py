"""The optional MLX path is a per-install setting read at worker startup."""

import importlib.metadata
import json
import sys

import pytest
from fastapi.testclient import TestClient

from app.core import mac_hardware, settings
from app.pipeline import separate


@pytest.fixture
def client(monkeypatch):
    from app.main import app

    monkeypatch.delenv("STEMDECK_MLX_ROFORMER", raising=False)
    monkeypatch.setattr(mac_hardware, "mlx_roformer_available", lambda devices: True)
    with TestClient(app) as client:
        yield client


def test_optional_packages_and_mps_are_required(monkeypatch):
    monkeypatch.setattr(mac_hardware, "supports_mlx", lambda: True)
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: object())
    assert not mac_hardware.mlx_roformer_available(["cpu"])
    assert mac_hardware.mlx_roformer_available(["mps", "cpu"])

    def incomplete(name):
        if name == "mlx-metal":
            raise importlib.metadata.PackageNotFoundError(name)
        return object()

    monkeypatch.setattr(importlib.metadata, "distribution", incomplete)
    assert not mac_hardware.mlx_roformer_available(["mps", "cpu"])


def test_unavailable_overrides_saved_opt_in_and_blocks_enable(client, monkeypatch):
    settings.set_mlx_roformer(True)
    monkeypatch.setattr(mac_hardware, "mlx_roformer_available", lambda devices: False)
    payload = client.get("/api/settings").json()
    assert payload["mlx_roformer_available"] is False
    assert payload["mlx_roformer"] is False
    assert client.post("/api/settings", json={"mlx_roformer": True}).status_code == 422
    assert client.post("/api/settings", json={"mlx_roformer": False}).status_code == 200
    assert not settings.get_mlx_roformer()


@pytest.mark.parametrize("invalid", [1, 0, "true", None, []])
def test_validate_before_applying_other_settings(client, invalid):
    before = settings.get_separation_quality()
    other = "best" if before == "standard" else "standard"
    result = client.post(
        "/api/settings", json={"mlx_roformer": invalid, "separation_quality": other}
    )
    assert result.status_code == 422
    assert settings.get_separation_quality() == before
    assert not settings.get_mlx_roformer()


def test_failed_save_keeps_the_running_setting(client, monkeypatch):
    monkeypatch.setattr(settings, "_save", lambda: False)
    assert client.post("/api/settings", json={"mlx_roformer": True}).status_code == 500
    assert not settings.get_mlx_roformer()


@pytest.fixture
def run_job(monkeypatch, tmp_path):
    # A real child reports its startup setting and waits for the parent to stop it.
    code = (
        "import os, sys; print(os.environ['STEMDECK_MLX_ROFORMER'], file=sys.stderr, flush=True); "
        "sys.stdin.read()"
    )
    monkeypatch.setattr(separate, "_spawn_worker_cmd", lambda d: [sys.executable, "-c", code])
    monkeypatch.setattr(separate, "_worker", {})

    def run(during=None):
        def job(*args, **kwargs):
            proc = separate._get_worker("mps")
            if during is not None:
                during(proc)
            return proc

        monkeypatch.setattr(separate, "_separate", job)
        return separate.separate(object(), tmp_path / "in.wav", tmp_path)

    try:
        yield run
    finally:
        separate.shutdown_worker()


def test_toggle_restarts_idle_worker_and_waits_for_active_job(client, run_job, monkeypatch):
    payload = client.get("/api/settings").json()
    assert payload["mlx_roformer_available"] is True
    assert payload["mlx_roformer"] is False
    initial = run_job()
    assert initial.stderr.readline().strip() == "0"
    saved = client.post("/api/settings", json={"mlx_roformer": True})
    assert saved.json()["mlx_roformer"] is True
    assert json.loads(settings._SETTINGS_PATH.read_text(encoding="utf-8"))["mlx_roformer"]
    assert initial.poll() is not None

    def turn_off(active):
        assert active.stderr.readline().strip() == "1"
        assert client.post("/api/settings", json={"mlx_roformer": False}).status_code == 200
        assert separate._get_worker("mps") is active
        assert active.poll() is None

    assert run_job(turn_off).poll() is not None
    # Saved off must also override a flag inherited from a source checkout.
    monkeypatch.setenv("STEMDECK_MLX_ROFORMER", "1")
    replacement = run_job()
    assert replacement.stderr.readline().strip() == "0"
    assert client.post("/api/settings", json={"mlx_roformer": False}).status_code == 200
    assert run_job() is replacement


def test_job_starting_between_save_and_idle_unload_uses_new_setting(client, run_job):
    before = run_job()
    # Model a job winning the race against the API's asynchronous idle unload.
    settings.set_mlx_roformer(True)
    after = run_job()
    assert before.poll() is not None
    assert after.stderr.readline().strip() == "1"
    separate.unload_if_mlx_changed()
    assert run_job() is after


def test_new_process_for_same_job_keeps_original_setting(client, run_job):
    def retry(active):
        assert active.stderr.readline().strip() == "0"
        assert client.post("/api/settings", json={"mlx_roformer": True}).status_code == 200
        separate._kill_worker()
        retried = separate._get_worker("mps")
        assert retried.stderr.readline().strip() == "0"

    run_job(retry)
    assert not separate._worker_alive()
    assert run_job().stderr.readline().strip() == "1"
