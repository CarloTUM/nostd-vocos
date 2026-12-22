#!/usr/bin/env python3
"""Baseline for streaming: what upstream Vocos in PyTorch costs when it has
to deliver audio chunk by chunk with the exact output.

Upstream decodes whole utterances. To stream with it, each new chunk of
frames is decoded together with the context that reaches it, 29 frames on
either side (27 for the nine convolutions, 2 for the ISTFT overlap), and the
middle is kept. The result is checked against the offline decode. One JSON
line per chunk size.

    .venv/bin/python tools/bench_torch_stream.py data/ref/<id>.mel.f32 [--chunks 1 8 32] [--runs 2]
"""
import argparse
import json
import time

import numpy as np
import torch
from vocos import Vocos

CONTEXT = 29

ap = argparse.ArgumentParser()
ap.add_argument("mel")
ap.add_argument("--chunks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
ap.add_argument("--runs", type=int, default=2)
args = ap.parse_args()

torch.set_num_threads(1)
model = Vocos.from_pretrained("charactr/vocos-mel-24khz")
n_mels = model.backbone.embed.in_channels
hop = model.head.istft.hop_length
sr = model.feature_extractor.mel_spec.sample_rate
mel = torch.from_numpy(np.fromfile(args.mel, dtype="<f4").reshape(-1, n_mels).T.copy())[None]
frames = mel.shape[2]
audio_s = (frames - 1) * hop / sr

with torch.inference_mode():
    offline = model.decode(mel)[0]
    for chunk in args.chunks:
        times = []
        for _ in range(args.runs):
            parts = []
            t = time.perf_counter()
            for start in range(0, frames, chunk):
                end = min(start + chunk, frames)
                a, b = max(0, start - CONTEXT), min(frames, end + CONTEXT)
                window = model.decode(mel[:, :, a:b])[0]
                parts.append(window[(start - a) * hop : (end - a) * hop])
            times.append(time.perf_counter() - t)
        stream = torch.cat(parts)
        assert stream.shape == offline.shape, (stream.shape, offline.shape)
        err = (stream - offline).abs().max().item()
        best = min(times)
        print(
            json.dumps(
                dict(
                    engine=f"torch {torch.__version__}, sliding window",
                    chunk=chunk,
                    frames=frames,
                    us_per_frame=round(best / frames * 1e6, 1),
                    rtf=round(best / audio_s, 4),
                    max_abs_diff_to_offline=err,
                )
            ),
            flush=True,
        )
