"""Optional Apple GPU execution for already validated, CPU-resident RoFormers.

Only the network sees MLX. StemDeck owns the weights, chunk boundaries,
crossfades, output selection and gain. No MLX imports during worker startup.
"""

from __future__ import annotations

import os
import platform
import sys
from collections.abc import Callable
from typing import Any

from app.pipeline.mel_roformer import RoformerSpec


def enabled(device: str) -> bool:
    return (
        device == "mps"
        and sys.platform == "darwin"
        and platform.machine() == "arm64"
        and os.environ.get("STEMDECK_MLX_ROFORMER") == "1"
    )


def release_cache() -> None:
    """Release idle Metal buffers before the worker runs a different model."""
    import gc

    mx = sys.modules.get("mlx.core")
    if mx is not None:
        # Compiled bound methods can keep the network alive in a cycle.
        gc.collect()
        mx.clear_cache()


def prepare(model: Any, spec: RoformerSpec) -> Callable[[Any], Any]:
    """Convert the exact state checked by StemDeck once per separation pass."""
    from app.core.user_model_format import DEFAULTS

    config = {**DEFAULTS[spec.arch], **spec.kwargs}
    hop = config["stft_hop_length"]
    if (
        config.get("skip_connection")
        or config.get("stft_normalized")
        or config["stft_win_length"] != config["stft_n_fft"]
        or spec.chunk % hop
    ):
        raise ValueError("unsupported MLX RoFormer configuration")

    import mlx.core as mx
    import numpy as np
    import torch
    from mlx_audio_separator.separator.models.roformer.loader import (
        convert_torch_to_mlx_weights,
        create_bs_roformer_mlx,
        create_mel_band_roformer_mlx,
    )

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("MLX GPU unavailable")
    factory = {
        "bs_roformer": create_bs_roformer_mlx,
        "mel_band_roformer": create_mel_band_roformer_mlx,
    }
    if spec.arch == "mel_band_roformer":
        # Torch Mel counts hidden layers, MLX counts all linear layers.
        config["mask_estimator_depth"] += 1
    state = model.state_dict()
    # MLX computes RoPE analytically. Never silently drop custom frequencies.
    dim = config["dim_head"]
    standard = 1 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
    for name, tensor in state.items():
        if name.endswith("rotary_embed.freqs") and not torch.equal(tensor, standard):
            raise ValueError("nonstandard rotary frequencies")
    network = factory[spec.arch](config)
    # Keep the reference analysis window at padded song boundaries. Tiny FFT
    # differences there can be amplified by band normalization near silence.
    synthesis = network._stft_transform
    window = torch.hann_window(config["stft_win_length"])

    class Transform:
        istft = synthesis.istft

        def stft(self, audio, *, output_layout):
            if output_layout != "bfn":
                raise ValueError("unexpected STFT layout")
            spectrum = torch.stft(
                torch.from_numpy(np.array(audio)),
                config["stft_n_fft"],
                hop_length=hop,
                window=window,
                return_complex=True,
            )
            return mx.array(spectrum.contiguous().numpy())

    network._stft_transform = Transform()
    weights = convert_torch_to_mlx_weights(state)
    if spec.arch == "mel_band_roformer":
        import mlx.nn as nn

        # The Torch Mel network feeds its last transformer directly to the masks.
        network.final_norm = nn.Identity()
        # Torch registers these derived indices as non-persistent buffers.
        for key in ("freq_indices", "num_freqs_per_band", "num_bands_per_freq"):
            value = getattr(network, key)
            if not np.array_equal(np.asarray(value), getattr(model, key).numpy()):
                raise ValueError("MLX mel band layout differs from PyTorch")
            weights[key] = value
    network.load_weights(list(weights.items()), strict=True)
    network.eval()
    mx.eval(network.parameters())

    def forward(batch: Any) -> Any:
        result = network(mx.array(batch.numpy()))
        expected = (
            (batch.shape[0],) + ((spec.num_stems,) if spec.num_stems > 1 else ()) + batch.shape[1:]
        )
        if result.shape != tuple(expected):
            raise ValueError(f"Unexpected MLX output shape {result.shape}")
        return torch.from_numpy(np.array(result, dtype=np.float32, copy=True))

    return forward
