#!/usr/bin/env python3
"""Run the benchmark sweep here or on another machine over ssh.

Builds the CLI (plain and with the profiler), copies it with the weights and
one mel input to the target if that is remote, runs `vocos bench` for each
chunk size on one pinned core and writes everything, with a description of
the machine, to results/<name>.json. The core is the last of those with the
highest clock, which matters on CPUs that mix fast and slow cores. A local
run also times upstream PyTorch on the same core if .venv has it.

    python3 -I tools/bench.py --name laptop-x86_64
    python3 -I tools/bench.py --name pi5 --ssh sbc --target aarch64-unknown-linux-musl

Only the standard library is used.
"""
import argparse
import datetime
import json
import pathlib
import shlex
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "data/vocos-mel-24khz.nvw"
CHUNKS = [1, 2, 4, 8, 16, 32]
REMOTE_DIR = "nostd-vocos-bench"

SYSTEM = r"""
export LC_ALL=C
echo "kernel=$(uname -srm)"
echo "model=$(tr -d '\0' < /proc/device-tree/model 2>/dev/null)"
echo "cpu=$(lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -1)"
echo "cores=$(nproc)"
echo "max_mhz=$(lscpu 2>/dev/null | sed -n 's/^CPU max MHz: *//p' | head -1)"
echo "caches=$(lscpu 2>/dev/null | sed -n 's/^\(L1d\|L2\|L3\)[^:]*: *//p' | tr -s ' ' | paste -sd'|')"
echo "mem_kib=$(sed -n 's/^MemTotal: *\([0-9]*\).*/\1/p' /proc/meminfo)"
echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
echo "fast_core=$(lscpu -e=CPU,MAXMHZ 2>/dev/null | awk 'NR > 1 && $2 + 0 >= max { max = $2 + 0; core = $1 } END { print core }')"
echo "temp=$(vcgencmd measure_temp 2>/dev/null)"
echo "throttled=$(vcgencmd get_throttled 2>/dev/null)"
"""


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw).stdout


class Target:
    def __init__(self, ssh):
        self.ssh = ssh

    def run(self, command: str) -> str:
        if self.ssh:
            return sh(["ssh", "-o", "BatchMode=yes", self.ssh, command])
        return sh(["sh", "-c", command], cwd=ROOT)

    def system(self) -> dict:
        info = dict(line.split("=", 1) for line in self.run(SYSTEM).splitlines() if "=" in line)
        return {k: v for k, v in info.items() if v}


def build(target, profile: bool) -> pathlib.Path:
    cmd = ["cargo", "build", "--release", "-p", "vocos-cli"]
    out = ROOT / "target"
    if profile:
        cmd += ["--features", "profile", "--target-dir", "target/profile"]
        out = out / "profile"
    if target:
        cmd += ["--target", target]
        out = out / target
    subprocess.run(cmd, check=True, cwd=ROOT)
    return out / "release/vocos"


def parse_profile(text: str) -> dict:
    rows = {}
    for line in text.splitlines()[1:]:
        name, _, rest = line.partition("  ")
        fields = rest.split()
        if fields and name.strip() != "sum":
            rows[name.strip()] = float(fields[0])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="results/<name>.json")
    ap.add_argument("--ssh", help="ssh host to run on; local if absent")
    ap.add_argument("--target", help="Rust target triple to build for")
    ap.add_argument("--mel", default="data/ref/7729_102255_000024_000005.mel.f32")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--core", type=int, help="core to pin to (default: the last of the fastest ones)")
    args = ap.parse_args()

    plain = build(args.target, profile=False)
    profiled = build(args.target, profile=True)
    mel = ROOT / args.mel
    target = Target(args.ssh)

    if args.ssh:
        target.run(f"mkdir -p {REMOTE_DIR}")
        for src, dst in [(plain, "vocos"), (profiled, "vocos-profile"), (WEIGHTS, "weights.nvw"), (mel, "in.mel.f32")]:
            subprocess.run(["scp", "-q", "-o", "BatchMode=yes", str(src), f"{args.ssh}:{REMOTE_DIR}/{dst}"], check=True)
        bins = (f"{REMOTE_DIR}/vocos", f"{REMOTE_DIR}/vocos-profile")
        files = f"{REMOTE_DIR}/weights.nvw {REMOTE_DIR}/in.mel.f32"
    else:
        bins = (str(plain), str(profiled))
        files = f"{shlex.quote(str(WEIGHTS))} {shlex.quote(str(mel))}"

    system = target.system()
    core = args.core if args.core is not None else int(system.get("fast_core") or int(system.get("cores", "1")) - 1)
    pin = f"taskset -c {core} " if target.run("command -v taskset || true").strip() else ""

    result = dict(
        name=args.name,
        date=datetime.date.today().isoformat(),
        rustc=sh(["rustc", "--version"]).strip(),
        target=args.target or "host",
        pinned_core=core if pin else None,
        input=mel.name,
        system=system,
        runs=[],
        profile={},
    )
    for chunk in CHUNKS:
        line = target.run(f"{pin}{bins[0]} bench {files} --chunk {chunk} --runs {args.runs} --json")
        row = json.loads(line)
        result["runs"].append(row)
        print(f"chunk {chunk:2d}  RTF {row['rtf']:.4f}  {row['ms_per_frame'] * 1e3:8.1f} us/frame  call p99 {row['call_p99_ms']:.2f} ms", flush=True)
    for chunk in (1, 8, 32):
        result["profile"][str(chunk)] = parse_profile(target.run(f"{pin}{bins[1]} bench {files} --chunk {chunk} --runs 3 --profile"))
    python = ROOT / ".venv/bin/python"
    if not args.ssh and python.exists():
        cmd = pin.split() + [str(python), str(ROOT / "tools/bench_torch.py"), str(mel), "--threads", "1", "--runs", str(args.runs)]
        row = json.loads(sh(cmd, cwd=ROOT).splitlines()[-1])
        result["torch"] = row
        print(f"{row['engine']}, whole utterance in one call, 1 thread: RTF {row['rtf']:.4f}", flush=True)
    result["system_after"] = {k: v for k, v in target.system().items() if k in ("temp", "throttled")}

    out = ROOT / "results" / f"{args.name}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
