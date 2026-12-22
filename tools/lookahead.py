#!/usr/bin/env python3
"""What does it cost to shorten Vocos' lookahead without retraining?

The exact stream waits three frames per convolution stage, 27 in all, plus
two for the ISTFT. `Stream::with_lookahead` lets every stage look ahead
fewer frames by dropping the kernel taps that reach further. This script
measures what that does to the audio of the pretrained model:

  1. sensitivity: shorten one stage at a time
  2. greedy path: starting from exact, repeatedly take one frame from the
     stage where it hurts least (judged on a development subset)
  3. evaluation of that path and of two naive allocations on all utterances

Distances are the mean absolute difference of log-mel spectrograms, the
quantity Vocos' reconstruction loss is built on, against the exact stream
and against the recording. PESQ (wide-band, 16 kHz) is against the recording.

    .venv/bin/python tools/lookahead.py [--jobs 12] > results/lookahead.json
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import soundfile as sf
import torch
import torchaudio
from pesq import pesq
from vocos.feature_extractors import MelSpectrogramFeatures

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN = ROOT / "target/release/vocos"
WEIGHTS = ROOT / "data/vocos-mel-24khz.nvw"
REF = ROOT / "data/ref"
SPEECH = ROOT / "data/speech"
STAGES = 9
SR = 24000
MEL = MelSpectrogramFeatures(sample_rate=SR, n_fft=1024, hop_length=256, n_mels=100, padding="center")
torch.set_num_threads(1)


def decode(uid: str, look: tuple) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".f32") as tmp:
        subprocess.run(
            [BIN, "decode", WEIGHTS, REF / f"{uid}.mel.f32", tmp.name, "--chunk", "16", "--lookahead", "".join(map(str, look))],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        return np.fromfile(tmp.name, dtype="<f4")


def log_mel(x: np.ndarray) -> torch.Tensor:
    with torch.inference_mode():
        return MEL(torch.from_numpy(x)[None])[0]


def mel_l1(a: np.ndarray, b: np.ndarray) -> float:
    return (log_mel(a) - log_mel(b)).abs().mean().item()


def recording(uid: str, n: int) -> np.ndarray:
    audio, sr = sf.read(SPEECH / f"{uid}.wav", dtype="float32", always_2d=True)
    assert sr == SR
    return audio[:n, 0]


def pesq_wb(args) -> float:
    ref, deg = args
    to16 = lambda x: torchaudio.functional.resample(torch.from_numpy(x), SR, 16000).numpy()
    return float(pesq(16000, to16(ref), to16(deg), "wb"))


class Bench:
    def __init__(self, ids, jobs):
        self.ids = ids
        self.pool = ThreadPoolExecutor(jobs)
        self.exact = dict(zip(ids, self.pool.map(lambda u: decode(u, (3,) * STAGES), ids)))
        self.cache = {}

    def to_exact(self, look: tuple, ids=None) -> float:
        """Mean log-mel distance to the exact stream."""
        ids = ids or self.ids
        key = (look, tuple(ids))
        if key not in self.cache:
            outs = self.pool.map(lambda u: decode(u, look), ids)
            self.cache[key] = float(np.mean([mel_l1(o, self.exact[u]) for o, u in zip(outs, ids)]))
        return self.cache[key]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count() // 2)
    ap.add_argument("--dev", type=int, default=8, help="utterances used to choose the greedy path")
    args = ap.parse_args()

    ids = sorted(p.name.removesuffix(".mel.f32") for p in REF.glob("*.mel.f32"))
    dev = ids[:: max(1, len(ids) // args.dev)][: args.dev]
    bench = Bench(ids, args.jobs)
    exact = (3,) * STAGES
    log = lambda *a: print(*a, file=sys.stderr, flush=True)

    # 1. One stage at a time.
    sensitivity = []
    for stage in range(STAGES):
        row = []
        for r in (2, 1, 0):
            look = tuple(r if s == stage else 3 for s in range(STAGES))
            row.append(bench.to_exact(look))
        sensitivity.append(row)
        log(f"stage {stage}: lookahead 2/1/0 -> log-mel distance to exact {row[0]:.4f} {row[1]:.4f} {row[2]:.4f}")

    # 2. Greedy path on the development subset.
    path = [exact]
    look = exact
    while sum(look) > 0:
        options = [tuple(v - (s == i) for i, v in enumerate(look)) for s in range(STAGES) if look[s] > 0]
        look = min(options, key=lambda o: bench.to_exact(o, dev))
        path.append(look)
        log(f"greedy {sum(look):2d} frames: {''.join(map(str, look))}  dev distance {bench.to_exact(look, dev):.4f}")

    # 3. Evaluate on everything.
    def front(total):  # lookahead in the first stages
        return tuple(min(3, max(0, total - 3 * s)) for s in range(STAGES))

    def back(total):  # lookahead in the last stages
        return front(total)[::-1]

    configs = {"greedy": path, "front": [front(t) for t in range(27, -1, -3)], "back": [back(t) for t in range(27, -1, -3)]}
    recs = {u: recording(u, len(bench.exact[u])) for u in ids}
    results = {}
    with ProcessPoolExecutor(args.jobs) as procs:
        for name, looks in configs.items():
            rows = []
            for look in looks:
                outs = list(bench.pool.map(lambda u: decode(u, look), ids))
                rows.append(
                    dict(
                        lookahead="".join(map(str, look)),
                        conv_frames=sum(look),
                        delay_frames=sum(look) + 2,
                        delay_ms=round((sum(look) + 2) * 256 / SR * 1e3, 1),
                        mel_l1_to_exact=round(float(np.mean([mel_l1(o, bench.exact[u]) for o, u in zip(outs, ids)])), 4),
                        mel_l1_to_recording=round(float(np.mean([mel_l1(o, recs[u]) for o, u in zip(outs, ids)])), 4),
                        pesq_wb=round(float(np.mean(list(procs.map(pesq_wb, [(recs[u], o) for o, u in zip(outs, ids)])))), 3),
                    )
                )
                log(name, rows[-1])
            results[name] = rows

    json.dump(dict(utterances=len(ids), dev=dev, sensitivity=sensitivity, **results), sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
