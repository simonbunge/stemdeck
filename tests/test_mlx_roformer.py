"""Backend selection and chunk contract for optional MLX RoFormer execution."""

import pytest
import torch

from app.core import mac_hardware
from app.pipeline import demucs_worker, mel_roformer, mlx_roformer


@pytest.mark.parametrize(
    ("system", "machine", "device", "setting", "expected"),
    [
        ("darwin", "arm64", "mps", "1", True),
        ("darwin", "arm64", "cpu", "1", False),
        ("darwin", "x86_64", "mps", "1", False),
        ("linux", "arm64", "mps", "1", False),
        ("darwin", "arm64", "mps", "0", False),
        ("darwin", "arm64", "mps", "", False),
    ],
)
def test_mlx_is_explicit_and_only_on_native_apple_gpu(
    monkeypatch, system, machine, device, setting, expected
):
    monkeypatch.setattr(mac_hardware.sys, "platform", system)
    monkeypatch.setattr(mac_hardware.platform, "machine", lambda: machine)
    monkeypatch.setattr(mac_hardware.platform, "mac_ver", lambda: ("14.0", (), "arm64"))
    monkeypatch.setenv("STEMDECK_MLX_ROFORMER", setting)
    assert mlx_roformer.enabled(device) is expected


@pytest.mark.parametrize("version", ["13.7.6", "", "unknown"])
def test_worker_and_settings_reject_unsupported_macos(monkeypatch, version):
    monkeypatch.setattr(mac_hardware.sys, "platform", "darwin")
    monkeypatch.setattr(mac_hardware.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(mac_hardware.platform, "mac_ver", lambda: (version, (), "arm64"))
    monkeypatch.setenv("STEMDECK_MLX_ROFORMER", "1")
    assert not mac_hardware.mlx_roformer_available(["mps", "cpu"])
    assert not mlx_roformer.enabled("mps")


def test_mlx_dispatch_preserves_request(monkeypatch):
    model, wav, spec = object(), object(), object()
    result = {"vocals": torch.tensor([1.0])}
    forward = lambda batch: batch  # noqa: E731
    monkeypatch.setattr(mlx_roformer, "enabled", lambda device: True)
    monkeypatch.setattr(mlx_roformer, "prepare", lambda m, s: forward)
    calls = []

    def run(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    monkeypatch.setattr(mel_roformer, "separate", run)
    assert demucs_worker._try_mlx(model, wav, "mps", spec, ("vocals",)) is result
    args, kwargs = calls[0]
    assert args[:4] == (model, wav, "mps", spec)
    assert args[5] == ("vocals",)
    assert kwargs["forward"] is forward


@pytest.mark.parametrize("failure", ["prepare", "forward", "nonfinite"])
def test_mlx_failure_requests_existing_backend(monkeypatch, failure):
    monkeypatch.setattr(mlx_roformer, "enabled", lambda device: True)

    def prepare(model, spec):
        if failure == "prepare":
            raise RuntimeError("conversion failed")
        return lambda batch: batch

    def separate(*args, **kwargs):
        if failure == "forward":
            raise RuntimeError("inference failed")
        return {"vocals": torch.tensor([float("nan")])}

    monkeypatch.setattr(mlx_roformer, "prepare", prepare)
    monkeypatch.setattr(mel_roformer, "separate", separate)
    assert demucs_worker._try_mlx(object(), object(), "mps", object(), ("vocals",)) is None


def test_disabled_does_not_load_mlx_model(monkeypatch):
    monkeypatch.setattr(mlx_roformer, "enabled", lambda device: False)

    def unexpected(*args):
        raise AssertionError("disabled backend was loaded")

    monkeypatch.setattr(mlx_roformer, "prepare", unexpected)
    assert demucs_worker._try_mlx(object(), object(), "mps", object(), ("vocals",)) is None


@pytest.mark.parametrize("length", [1, 127, 128, 129, 481])
def test_forward_backend_retains_overlap_stem_mapping_and_progress(length):
    spec = mel_roformer.RoformerSpec(
        arch="bs_roformer",
        kwargs={},
        chunk=128,
        overlap=2,
        batch=2,
        outputs={"vocals": 0, "bass": 1},
        num_stems=2,
    )
    mix = torch.randn(2, length, generator=torch.Generator().manual_seed(12))

    def model(batch):
        return torch.stack((batch * 0.25, batch * 0.5), dim=1)

    regular_progress, backend_progress, batches = [], [], []
    regular = mel_roformer.separate(model, mix, "cpu", spec, regular_progress.append)

    def forward(batch):
        batches.append(batch.shape)
        return model(batch)

    actual = mel_roformer.separate(
        model, mix, "cpu", spec, backend_progress.append, forward=forward
    )
    assert batches and all(shape[1:] == (2, 128) for shape in batches)
    assert regular_progress == backend_progress
    assert set(actual) == set(regular)
    for name in regular:
        torch.testing.assert_close(actual[name], regular[name], rtol=0, atol=0)


@pytest.mark.parametrize("arch", ["bs_roformer", "mel_band_roformer"])
def test_metal_pass_matches_torch_on_overlapping_chunks(monkeypatch, arch):
    """Exercise actual Metal, including conversion. Never accept a fallback here."""
    monkeypatch.setenv("STEMDECK_MLX_ROFORMER", "1")
    if not mlx_roformer.enabled("mps") or not torch.backends.mps.is_available():
        pytest.skip("requires native Apple Silicon with MPS")
    pytest.importorskip("mlx_audio_separator")
    from dataclasses import replace

    from scripts.bench_roformer_mlx import synthetic_spec

    spec = synthetic_spec()
    if arch == "mel_band_roformer":
        config = dict(mel_roformer.MODEL_KWARGS, dim=32, depth=1, heads=2, dim_head=16)
        spec = replace(mel_roformer.KIM_SPEC, kwargs=config, chunk=441 * 32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = mel_roformer.build_user_model(spec).eval()
        mix = torch.randn(2, spec.chunk + 1) * 0.1
        result = demucs_worker._try_mlx(model, mix, "mps", spec, tuple(spec.outputs))
        assert result is not None
        reference = mel_roformer.separate(model.to("mps"), mix, "mps", spec)
        assert result.keys() == reference.keys()
        for name in result:
            torch.testing.assert_close(result[name], reference[name], atol=2e-6, rtol=1e-4)


def test_user_pass_restarts_with_same_model_on_mps(monkeypatch):
    calls = []

    class Model:
        def to(self, device):
            calls.append(device)

        def cpu(self):
            calls.append("cpu")

    model = Model()
    models = demucs_worker.Models("base", object())
    monkeypatch.setattr(models, "get_user", lambda *args: model)
    monkeypatch.setattr(mlx_roformer, "enabled", lambda device: True)
    monkeypatch.setattr(mlx_roformer, "prepare", lambda *args: object())

    def cleanup():
        raise RuntimeError("driver cleanup failed")

    monkeypatch.setattr(mlx_roformer, "release_cache", cleanup)
    mix = torch.ones(2, 50)

    def run(loaded, wav, device, spec, progress, stems, *, forward=None):
        assert loaded is model and wav is mix and stems == ("bass",)
        if forward is not None:
            calls.append("mlx")
            raise RuntimeError("failed mid-pass")
        calls.append("torch")
        return {"bass": mix}

    monkeypatch.setattr(mel_roformer, "separate", run)
    user = {"id": (object(), object())}
    result = demucs_worker._user_pass(models, "id", user, mix, "mps", 44100, ("bass",))
    assert result["bass"] is mix
    assert calls == ["mlx", "mps", "torch", "cpu"]
