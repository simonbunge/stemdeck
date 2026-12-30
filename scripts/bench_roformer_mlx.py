#!/usr/bin/env python3
"""Compare identical RoFormer forward passes on MPS and MLX.

Run from the repository root with the development environment active. The
default uses seeded synthetic weights and audio. Pass --model-id to use an
already imported StemDeck model, with its existing validation and weights.
This benchmark does not download a model or compare full application jobs.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

from app.core.mac_hardware import mlx_roformer_available
from app.pipeline import mel_roformer, mlx_roformer


def synthetic_spec(*, sw_size: bool = False) -> mel_roformer.RoformerSpec:
    """A seeded six-output model with SW's bands and spectral parameters."""
    return mel_roformer.RoformerSpec(
        arch="bs_roformer",
        kwargs={
            "dim": 256 if sw_size else 32,
            "depth": 12 if sw_size else 1,
            "stereo": True,
            "num_stems": 6,
            "time_transformer_depth": 1,
            "freq_transformer_depth": 1,
            "linear_transformer_depth": 0,
            "freqs_per_bands": [2] * 24 + [4] * 12 + [12] * 8 + [24] * 8 + [48] * 8 + [128, 129],
            "dim_head": 64 if sw_size else 16,
            "heads": 8 if sw_size else 2,
            "stft_n_fft": 2048,
            "stft_hop_length": 512,
            "stft_win_length": 2048,
            "mask_estimator_depth": 2,
        },
        chunk=588800 if sw_size else 16384,
        overlap=2,
        batch=1,
        outputs=dict(
            zip(("bass", "drums", "other", "vocals", "guitar", "piano"), range(6), strict=True)
        ),
        num_stems=6,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument("--model-id", help="ID of an existing imported StemDeck model")
    model_group.add_argument(
        "--sw-size", action="store_true", help="Use the full SW architecture with random weights"
    )
    model_group.add_argument(
        "--kim-size", action="store_true", help="Use the Kim architecture with random weights"
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 1 or args.warmups < 1:
        parser.error("runs and warmups must be positive")
    if not torch.backends.mps.is_available():
        parser.error("PyTorch MPS is unavailable")
    if not mlx_roformer_available(["mps"]):
        parser.error("MLX requires native Apple Silicon, macOS 14+ and the optional MLX packages")

    torch.manual_seed(173)
    if args.model_id:
        from app.core import user_models

        spec, file, _ = mel_roformer.user_spec(
            args.model_id, user_models.worker_spec(args.model_id)
        )
        model = mel_roformer.load_user(spec, file)
        model_label = args.model_id
    elif args.kim_size:
        spec = mel_roformer.KIM_SPEC
        model = mel_roformer.build_model().eval()
        model_label = "seeded Kim architecture"
    else:
        spec = synthetic_spec(sw_size=args.sw_size)
        model = mel_roformer.build_user_model(spec).eval()
        model_label = "seeded SW architecture" if args.sw_size else "seeded synthetic BS-RoFormer"

    x = torch.randn(spec.batch, 2, spec.chunk, dtype=torch.float32) * 0.1
    mlx_forward = mlx_roformer.prepare(model, spec)
    model.to("mps")

    def mps_forward(batch: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return model(batch.to("mps")).float().cpu()

    def measure(fn):
        for _ in range(args.warmups):
            fn(x)
        samples = []
        for _ in range(args.runs):
            start = time.perf_counter()
            result = fn(x)
            samples.append(time.perf_counter() - start)
        return result, samples

    mps_result, mps_times = measure(mps_forward)
    mlx_result, mlx_times = measure(mlx_forward)
    error = (mps_result - mlx_result).double()
    ratio = error.norm() / mps_result.double().norm().clamp_min(1e-30)
    print(
        json.dumps(
            {
                "model": model_label,
                "chunk_samples": spec.chunk,
                "batch": spec.batch,
                "mps_seconds": mps_times,
                "mlx_seconds": mlx_times,
                "median_speedup": statistics.median(mps_times) / statistics.median(mlx_times),
                "max_abs_error": float(error.abs().max()),
                "relative_l2_error": float(ratio),
                "torch_version": torch.__version__,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
