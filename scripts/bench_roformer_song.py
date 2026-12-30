"""Time complete worker jobs using StemDeck's speed-test signal at full length."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from app.core import mac_hardware, speed_test, stem_models, user_model_format
from app.core.config import (
    DEMUCS_MODEL,
    MAX_USER_MODEL_CONFIG_BYTES,
    MAX_USER_MODEL_PARAMS,
    STEM_NAMES,
    available_torch_devices,
)
from app.pipeline import demucs_worker, speed_test_worker


def request(folder: Path) -> dict:
    weights = folder / "bs_roformer_sw.safetensors"
    config = folder / "bs_roformer_sw_config.json"
    if config.stat().st_size > MAX_USER_MODEL_CONFIG_BYTES:
        raise ValueError("oversized configuration")
    stems = list(stem_models.SELECTABLE_STEMS)
    spec = user_model_format.clean_config(
        user_model_format.read_config(config.read_bytes(), "json"), stems
    )
    if spec.params > MAX_USER_MODEL_PARAMS or spec.arch != "bs_roformer":
        raise ValueError("expected a supported BS-RoFormer configuration")
    with weights.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    model_id = "user_" + digest[:12]
    entry = dict(
        arch=spec.arch,
        kwargs=spec.kwargs,
        audio=spec.audio,
        outputs=spec.outputs,
        stems=stems,
        path=str(weights),
        sha256=digest,
        size=weights.stat().st_size,
        format="safetensors",
    )
    return dict(user_models={model_id: entry}, plan=dict.fromkeys(stems, model_id))


def measure(folder: Path, work: Path, backend: str) -> None:
    os.environ["STEMDECK_MLX_ROFORMER"] = "1" if backend == "mlx" else "0"
    req = request(folder)
    # The entire plan is one RoFormer pass. Only the base model's audio
    # format is needed. Do not fetch an unrelated Demucs checkpoint.
    models = demucs_worker.Models(DEMUCS_MODEL, SimpleNamespace(audio_channels=2, samplerate=44100))
    for run in ("cold", "warm"):
        dest = work / backend / run
        dest.mkdir(parents=True)
        start = time.perf_counter()
        demucs_worker._run_one_job(
            models, "mps", dict(req, source=str(work / "mix.wav"), job_dir=str(dest))
        )
        print(
            json.dumps(dict(backend=backend, run=run, seconds=time.perf_counter() - start)),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Directory containing LumaBeat SW safetensors and JSON"
    )
    parser.add_argument("--worker", choices=["mps", "mlx"], help=argparse.SUPPRESS)
    parser.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not mac_hardware.mlx_roformer_available(available_torch_devices()):
        parser.error("Use native Apple Silicon on macOS 14+ with MPS and the MLX packages")
    if args.worker:
        measure(args.folder, args.work, args.worker)
        return
    req = request(args.folder)
    print("SW SHA256", next(iter(req["user_models"].values()))["sha256"], flush=True)
    with TemporaryDirectory() as path:
        work = Path(path)
        clip = speed_test_worker.synthetic_clip(seconds=speed_test.SONG_SECONDS)
        sf.write(work / "mix.wav", clip.T, speed_test.CLIP_RATE, subtype="PCM_16")
        for backend in ("mps", "mlx"):
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.bench_roformer_song",
                    str(args.folder),
                    "--worker",
                    backend,
                    "--work",
                    path,
                ],
                stderr=subprocess.PIPE,
                text=True,
            )
            print(proc.stderr, file=sys.stderr)
            proc.check_returncode()
            if backend == "mlx" and proc.stderr.count("@@MLX@@completed on MLX GPU") != 2:
                raise RuntimeError("MLX did not complete both jobs")
        for run in ("cold", "warm"):
            for stem in STEM_NAMES:
                arrays = []
                for backend in ("mps", "mlx"):
                    wav = work / backend / run / DEMUCS_MODEL / "mix" / (stem + ".wav")
                    info = sf.info(wav)
                    if (info.frames, info.channels, info.samplerate, info.subtype) != (
                        clip.shape[1],
                        2,
                        speed_test.CLIP_RATE,
                        "PCM_16",
                    ):
                        raise ValueError(f"Invalid {wav}")
                    arrays.append(sf.read(wav, dtype="float32")[0])
                error = arrays[0] - arrays[1]
                # Nearly silent stems make relative error large even when
                # the two outputs differ only by PCM rounding.
                peak = float(np.abs(error).max())
                print(
                    run,
                    stem,
                    "max_abs",
                    peak,
                    "relative_l2",
                    float(np.linalg.norm(error) / max(np.linalg.norm(arrays[0]), 1e-12)),
                )
                if peak > 2 / 32768:
                    raise ValueError(f"{run} {stem} differs by more than two PCM16 steps")


if __name__ == "__main__":
    main()
