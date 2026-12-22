#!/usr/bin/env python3
"""Baseline: upstream Vocos in PyTorch on the same mel input.

Decodes the whole utterance in one call, which is the only mode upstream has,
and prints one JSON line per thread count.

    .venv/bin/python tools/bench_torch.py data/ref/<id>.mel.f32 [--threads 1 4] [--runs 5]
"""
import argparse
import json
import resource
import time

import numpy as np
import torch
from vocos import Vocos

ap = argparse.ArgumentParser()
ap.add_argument("mel")
ap.add_argument("--threads", type=int, nargs="+", default=[1])
ap.add_argument("--runs", type=int, default=5)
args = ap.parse_args()

t0 = time.perf_counter()
model = Vocos.from_pretrained("charactr/vocos-mel-24khz")
load_ms = (time.perf_counter() - t0) * 1e3
n_mels = model.backbone.embed.in_channels
hop = model.head.istft.hop_length
sr = model.feature_extractor.mel_spec.sample_rate
mel = torch.from_numpy(np.fromfile(args.mel, dtype="<f4").reshape(-1, n_mels).T.copy())[None]
audio_s = (mel.shape[2] - 1) * hop / sr

for threads in args.threads:
    torch.set_num_threads(threads)
    times = []
    with torch.inference_mode():
        model.decode(mel)  # warm-up
        for _ in range(args.runs):
            t = time.perf_counter()
            model.decode(mel)
            times.append(time.perf_counter() - t)
    best = min(times)
    print(
        json.dumps(
            dict(
                engine=f"torch {torch.__version__}",
                threads=threads,
                frames=mel.shape[2],
                audio_s=round(audio_s, 4),
                total_ms=round(best * 1e3, 3),
                rtf=round(best / audio_s, 5),
                rtf_median=round(sorted(times)[len(times) // 2] / audio_s, 5),
                load_ms=round(load_ms, 1),
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        )
    )
