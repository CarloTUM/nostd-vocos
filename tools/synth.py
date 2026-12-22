#!/usr/bin/env python3
"""Write a Vocos weight file of any size with random weights, and a random
mel input to go with it.

For measuring speed and memory on hardware the pretrained model does not fit
on: time per frame does not depend on the weight values. The weights are
drawn the way upstream initialises them (truncated normal, std 0.02; layer
norms at 1 and 0; layer scale 1 / layers), so that activations stay in a
normal range. The audio is noise.

    python3 -I tools/synth.py out.nvw out.mel.f32 --n-mels 40 --dim 32 \
        --inter 96 --layers 2 --n-fft 256 --hop 128 --sample-rate 16000

Needs numpy only.
"""
import argparse
import struct

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("weights")
ap.add_argument("mel")
ap.add_argument("--n-mels", type=int, required=True)
ap.add_argument("--dim", type=int, required=True)
ap.add_argument("--inter", type=int, required=True)
ap.add_argument("--layers", type=int, required=True)
ap.add_argument("--n-fft", type=int, required=True)
ap.add_argument("--hop", type=int, required=True)
ap.add_argument("--sample-rate", type=int, required=True)
ap.add_argument("--frames", type=int, default=96)
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

rng = np.random.default_rng(a.seed)


def weight(*shape):
    return np.clip(rng.normal(0.0, 0.02, shape), -0.04, 0.04).astype("<f4")


ones = lambda n: np.ones(n, "<f4")
zeros = lambda n: np.zeros(n, "<f4")

parts = [weight(a.dim, 7, a.n_mels), weight(a.dim), ones(a.dim), zeros(a.dim)]
for _ in range(a.layers):
    gamma = 1.0 / a.layers
    parts += [weight(7, a.dim), weight(a.dim), ones(a.dim), zeros(a.dim)]
    parts += [weight(a.inter, a.dim), weight(a.inter), weight(a.dim, a.inter) * gamma, weight(a.dim) * gamma]
parts += [ones(a.dim), zeros(a.dim), weight(a.n_fft + 2, a.dim), weight(a.n_fft + 2)]

header = struct.pack("<16I", 0x434F564E, 1, a.n_mels, a.dim, a.inter, a.layers, a.n_fft, a.hop, a.sample_rate, *([0] * 7))
body = b"".join(p.astype("<f4").tobytes() for p in parts)
open(a.weights, "wb").write(header + body)

# Log-mel values of speech sit roughly between -11.5 (the floor) and 2.
mel = np.clip(rng.normal(-3.0, 2.0, (a.frames, a.n_mels)), -11.5, 2.0).astype("<f4")
mel.tofile(a.mel)

macs = a.dim * 7 * a.n_mels + a.layers * (7 * a.dim + 2 * a.inter * a.dim) + (a.n_fft + 2) * a.dim
print(f"{a.weights}: {len(body) // 4} parameters, {len(header + body) / 1024:.0f} KiB, {macs} multiply-adds per frame, {a.sample_rate / a.hop:.1f} frames/s")
