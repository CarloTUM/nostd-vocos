#!/usr/bin/env python3
"""Turn the serial log of the `speak` firmware into a WAV file and compare it
with the same decode on the host.

    .venv/bin/python -I tools/esp32_speak.py serial.log host.f32 out.wav [--json out.json]
"""
import argparse
import json
import sys
import wave

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("log")
ap.add_argument("host", help="the host's decode of the same input, raw float32")
ap.add_argument("wav")
ap.add_argument("--json")
args = ap.parse_args()

info, end, parts = {}, {}, {}
for line in open(args.log, errors="replace"):
    kind, _, rest = line.strip().partition(" ")
    if kind == "INFO":
        info = {k: int(v) for k, v in (f.split("=", 1) for f in rest.split())}
    elif kind == "END":
        end = {k: int(v) for k, v in (f.split("=", 1) for f in rest.split())}
    elif kind == "PCM":
        first, _, data = rest.partition(" ")
        parts[int(first)] = np.frombuffer(bytes.fromhex(data), dtype=">i2")
    elif kind == "ERROR":
        sys.exit(f"the chip reported: {line.strip()}")
if not info or not end:
    sys.exit("incomplete log")

pcm = np.zeros(end["samples"], dtype=np.int16)
received = 0
for first, data in parts.items():
    pcm[first : first + len(data)] = data
    received += len(data)
if received != end["samples"]:
    sys.exit(f"{received} of {end['samples']} samples arrived")

with wave.open(args.wav, "wb") as f:
    f.setnchannels(1)
    f.setsampwidth(2)
    f.setframerate(info["sample_rate"])
    f.writeframes(pcm.astype("<i2").tobytes())

host = np.fromfile(args.host, dtype="<f4")
if len(host) != len(pcm):
    sys.exit(f"the host decoded {len(host)} samples, the chip {len(pcm)}")
# The chip sends 16 bits, cut off towards zero.
diff = float(np.abs(pcm / 32767.0 - np.clip(host, -1.0, 1.0)).max())
audio_s = len(pcm) / info["sample_rate"]
report = dict(
    params=info["params"],
    frames=info["frames"],
    chunk=info["chunk"],
    audio_s=round(audio_s, 3),
    compute_s=round(end["compute_us"] / 1e6, 3),
    rtf=round(end["compute_us"] / 1e6 / audio_s, 3),
    worst_call_ms=round(end["worst_call_us"] / 1e3, 2),
    call_budget_ms=round(info["chunk"] * info["hop"] / info["sample_rate"] * 1e3, 2),
    state_kib=round(info["state_bytes"] / 1024, 1),
    max_abs_diff_to_host=diff,
    one_16_bit_step=1 / 32767,
)
print(json.dumps(report))
if args.json:
    open(args.json, "w").write(json.dumps(report, indent=1) + "\n")
sys.exit(0 if diff < 2.5 / 32767 else 1)
