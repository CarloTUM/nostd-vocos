#!/bin/sh
# Build esp32-bench, flash it, read one pass of results from the serial port
# and print the report. Needs the esp Rust toolchain (espup) and espflash.
#
#   tools/esp32.sh [/dev/ttyUSB0] [name]     writes results/<name>.{log,json}
#
# FLASH_MODE (dio, qio, ...) and FLASH_FREQ (40mhz, 80mhz) set how the chip
# talks to its flash. Weights are read in place from there, so it shows.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
port=${1:-/dev/ttyUSB0}
name=${2:-esp32}

# Two models of the Vocos architecture in sizes the chip can hold, and what
# the host decodes from them, to compare the chip's samples against.
models="$root/esp32-bench/models"
mkdir -p "$models"
synth() {
    name=$1
    shift
    [ -f "$models/$name.nvw" ] || "$root/.venv/bin/python" -I "$root/tools/synth.py" \
        "$models/$name.nvw" "$models/$name.mel.f32" "$@" >/dev/null
}
synth tiny --n-mels 40 --dim 32 --inter 96 --layers 2 --n-fft 256 --hop 128 --sample-rate 16000
synth small --n-mels 80 --dim 64 --inter 192 --layers 4 --n-fft 512 --hop 256 --sample-rate 16000
(cd "$root" && cargo build --release -p vocos-cli)
for name in tiny small; do
    "$root/target/release/vocos" decode "$models/$name.nvw" "$models/$name.mel.f32" \
        "$models/$name.ref.f32" --chunk 1 >/dev/null
done

. "$HOME/export-esp.sh"
cd "$root/esp32-bench"
cargo build --release --bin esp32-bench
elf=target/xtensa-esp32-none-elf/release/esp32-bench
espflash flash --chip esp32 --port "$port" --baud 921600 --non-interactive \
    --flash-mode "${FLASH_MODE:-dio}" --flash-freq "${FLASH_FREQ:-40mhz}" \
    --partition-table partitions.csv "$elf" >/dev/null
mkdir -p "$root/results"
timeout 300 espflash monitor --chip esp32 --port "$port" --non-interactive 2>&1 \
    | tr -d '\r' | grep --line-buffered -E '^(BEGIN|RESULT|PROFILE|SKIP|ERROR|DONE)|panic|Exception' \
    | sed '/DONE/q' > "$root/results/$name.log" || true
cd "$root"
.venv/bin/python -I tools/esp32_report.py "results/$name.log" --json "results/$name.json"
