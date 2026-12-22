#!/usr/bin/env python3
"""Turn the serial log of esp32-bench into a table and check the samples it
printed against the same decode on the host (esp32-bench/models/*.ref.f32).

    .venv/bin/python -I tools/esp32_report.py serial.log [--json out.json]
"""
import argparse
import json
import pathlib
import struct
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROBES = [0, 100, 1000, 2000, 3000, 4000, 5000, 6000]


def header(model):
    w = struct.unpack("<16I", (ROOT / f"esp32-bench/models/{model}.nvw").read_bytes()[:64])
    n_mels, dim, inter, layers, n_fft, hop, sr = w[2:9]
    macs = dim * 7 * n_mels + layers * (7 * dim + 2 * inter * dim) + (n_fft + 2) * dim
    return dict(macs_per_frame=macs, fps=sr / hop, dims=f"{dim}/{inter} x{layers}, {n_mels} mel, fft {n_fft}/{hop}, {sr} Hz")


ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("--json")
args = ap.parse_args()

rows, profiles = [], []
for line in open(args.log, errors="replace"):
    kind, _, rest = line.strip().partition(" ")
    if kind not in ("RESULT", "PROFILE"):
        continue
    kv = dict(f.split("=", 1) for f in rest.split())
    if kind == "PROFILE":
        profiles.append(kv)
        continue
    h = header(kv["model"])
    chunk = int(kv["chunk"])
    us = int(kv["call_us_med"]) / chunk
    dev = np.array([struct.unpack("<f", struct.pack("<I", int(x, 16)))[0] for x in kv["probes"].split(",")])
    ref = np.fromfile(ROOT / f"esp32-bench/models/{kv['model']}.ref.f32", dtype="<f4")
    rows.append(
        dict(
            model=kv["model"],
            dims=h["dims"],
            params=int(kv["params"]),
            place=kv["place"],
            chunk=chunk,
            us_per_frame=round(us, 1),
            rtf=round(us * h["fps"] / 1e6, 3),
            mmac_per_s=round(h["macs_per_frame"] / us, 2),
            jitter_us=int(kv["call_us_max"]) - int(kv["call_us_min"]),
            state_bytes=int(kv["state_bytes"]),
            max_abs_diff_to_host=float(np.abs(dev - ref[PROBES]).max()),
            host_peak=float(np.abs(ref).max()),
        )
    )

print(f"{'model':6} {'weights':6} {'chunk':>5} {'us/frame':>9} {'RTF':>6} {'M MAC/s':>8} {'jitter us':>9} {'state KiB':>9} {'|esp32-host|':>13}")
for r in rows:
    print(
        f"{r['model']:6} {r['place']:6} {r['chunk']:5d} {r['us_per_frame']:9.0f} {r['rtf']:6.2f} {r['mmac_per_s']:8.2f} "
        f"{r['jitter_us']:9d} {r['state_bytes'] / 1024:9.1f} {r['max_abs_diff_to_host']:13.1e}"
    )
for p in profiles:
    total = sum(int(v) for k, v in p.items() if k.startswith("us_"))
    parts = ", ".join(f"{k[3:]} {int(v) / total * 100:.0f}%" for k, v in p.items() if k.startswith("us_") and int(v) / total >= 0.005)
    print(f"profile {p['model']} {p['place']} chunk {p['chunk']}: {parts}")
if args.json:
    pathlib.Path(args.json).write_text(json.dumps(dict(runs=rows, profiles=profiles), indent=1) + "\n")
worst = max(r["max_abs_diff_to_host"] / r["host_peak"] for r in rows)
print(f"largest difference to the host decode, relative to the signal peak: {worst:.1e}")
sys.exit(0 if worst < 1e-3 else 1)
