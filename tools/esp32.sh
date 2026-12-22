#!/bin/sh
# Build esp32-bench, flash it, read one pass of results from the serial port
# and print the report. Needs the esp Rust toolchain (espup) and espflash.
#
#   tools/esp32.sh [/dev/ttyUSB0] [name]     writes results/<name>.{log,json}
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
port=${1:-/dev/ttyUSB0}
name=${2:-esp32}
. "$HOME/export-esp.sh"
cd "$root/esp32-bench"
cargo build --release
elf=target/xtensa-esp32-none-elf/release/esp32-bench
espflash flash --chip esp32 --port "$port" --baud 921600 --non-interactive \
    --partition-table partitions.csv "$elf" >/dev/null
mkdir -p "$root/results"
timeout 300 espflash monitor --chip esp32 --port "$port" --non-interactive 2>&1 \
    | tr -d '\r' | grep --line-buffered -E '^(BEGIN|RESULT|PROFILE|SKIP|ERROR|DONE)|panic|Exception' \
    | sed '/DONE/q' > "$root/results/$name.log" || true
cd "$root"
.venv/bin/python -I tools/esp32_report.py "results/$name.log" --json "results/$name.json"
