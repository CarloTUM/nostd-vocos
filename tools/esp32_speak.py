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
# Both sides round to 16 bits the same way, halves away from zero.
scaled = np.clip(host, -1.0, 1.0).astype(np.float32) * np.float32(32767.0)
want = (np.sign(scaled) * np.floor(np.abs(scaled) + np.float32(0.5))).astype(np.int32)
steps = np.abs(pcm.astype(np.int32) - want)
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
    samples=len(pcm),
    samples_differing_from_host=int((steps > 0).sum()),
    largest_difference_in_16_bit_steps=int(steps.max()),
)
print(json.dumps(report))
if args.json:
    open(args.json, "w").write(json.dumps(report, indent=1) + "\n")
sys.exit(0 if steps.max() <= 1 else 1)
