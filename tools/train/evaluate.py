#!/usr/bin/env python3
"""Score the trained models on the held-out LJSpeech clips.

For each run under data/train-runs/runs it takes the latest checkpoint (or
the one at --step, or the one named for that run with --pick), exports it
for the Rust decoder, checks that the Rust decoder reproduces PyTorch on it,
and measures PESQ (wide-band) and the log-mel distance of the decoded audio
against the recordings.

    .venv/bin/python tools/train/evaluate.py [--step 300000] [--pick xs=130000] [--clips 50] [--skip 0] > results/trained.json
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf
import torch
from pesq import pesq

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from train.export_ckpt import export  # noqa: E402
from train.train import HOP, N_FFT, N_MELS, SAMPLE_RATE  # noqa: E402
from vocos.feature_extractors import MelSpectrogramFeatures  # noqa: E402

RUNS = ROOT / "data/train-runs/runs"
VAL = ROOT / "data/train-runs/val16k"
OUT = ROOT / "data/trained"
BIN = ROOT / "target/release/vocos"
MEL = MelSpectrogramFeatures(sample_rate=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, padding="center")


def score(args) -> tuple:
    wav, decoded = args
    reference, _ = sf.read(wav, dtype="float32")
    audio = np.fromfile(decoded, dtype="<f4")
    n = min(len(reference), len(audio))
    reference, audio = reference[:n], audio[:n]
    with torch.inference_mode():
        distance = (MEL(torch.from_numpy(reference)[None]) - MEL(torch.from_numpy(audio)[None])).abs().mean().item()
    return pesq(SAMPLE_RATE, reference, audio, "wb"), distance


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, help="checkpoint to score; the latest if absent")
    ap.add_argument("--pick", action="append", default=[], metavar="RUN=STEP", help="checkpoint for one run")
    ap.add_argument("--clips", type=int, default=50)
    ap.add_argument("--skip", type=int, default=0, help="leave out this many clips at the start of the split")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    picked = {run: int(step) for run, step in (p.split("=") for p in args.pick)}
    torch.set_num_threads(1)

    rows = []
    for run in sorted(RUNS.iterdir(), key=lambda p: ["xs", "s", "l", "full"].index(p.name) if p.name in ("xs", "s", "l", "full") else 9):
        checkpoints = sorted(run.glob("gen_*.pt"))
        step = picked.get(run.name, args.step)
        if step:
            checkpoints = [c for c in checkpoints if int(re.search(r"(\d+)", c.stem).group(1)) == step]
        if not checkpoints:
            continue
        info = export(checkpoints[-1], VAL, OUT, run.name, args.clips, args.skip)
        ref = OUT / f"{run.name}-ref"
        check = subprocess.run([BIN, "verify", OUT / f"{run.name}.nvw", ref, "--chunk", "8"], check=True, text=True, capture_output=True).stdout
        snr = float(re.search(r"worst SNR against PyTorch ([\d.]+) dB", check).group(1))
        clips = sorted(ref.glob("*.wav"))
        with ProcessPoolExecutor(args.jobs) as pool:
            scores = list(pool.map(score, [(c, c.with_suffix("").with_suffix(".pcm.f32")) for c in clips]))
        row = dict(
            name=run.name,
            params=info["params"],
            dim=info["dim"],
            inter=info["inter"],
            layers=info["layers"],
            weight_bytes=info["bytes"],
            step=info["step"],
            clips=len(clips),
            pesq_wb=round(float(np.mean([s[0] for s in scores])), 3),
            mel_l1=round(float(np.mean([s[1] for s in scores])), 4),
            rust_vs_pytorch_snr_db=snr,
        )
        rows.append(row)
        print(f"{row['name']:5} {row['params']:9d} params  step {row['step']:6d}  PESQ {row['pesq_wb']:.3f}  log-mel L1 {row['mel_l1']:.4f}  Rust vs PyTorch {snr:.1f} dB", file=sys.stderr, flush=True)
    json.dump(rows, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
