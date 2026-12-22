#!/bin/sh
# Let the ESP32 decode an utterance with a trained model and save what it
# sends back. The flash runs in quad mode at 80 MHz (see tools/esp32.sh).
#
#   tools/esp32_speak.sh <weights.nvw> <mel.f32> <name> [/dev/ttyUSB0]
#
# writes results/<name>.json and samples/<name>.wav; the serial log goes
# to data/esp32/<name>.log
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
weights=$1
mel=$2
name=$3
port=${4:-/dev/ttyUSB0}

models="$root/esp32-bench/models"
mkdir -p "$models" "$root/results" "$root/samples" "$root/data/esp32"
cp "$weights" "$models/speech.nvw"
cp "$mel" "$models/speech.mel.f32"
(cd "$root" && cargo build --release -p vocos-cli)
"$root/target/release/vocos" decode "$weights" "$mel" "$models/speech.ref.f32" --chunk 8 >/dev/null

. "$HOME/export-esp.sh"
cd "$root/esp32-bench"
cargo build --release --bin speak
espflash flash --chip esp32 --port "$port" --baud 921600 --non-interactive \
    --flash-mode "${FLASH_MODE:-qio}" --flash-freq "${FLASH_FREQ:-80mhz}" \
    --partition-table partitions.csv target/xtensa-esp32-none-elf/release/speak >/dev/null
timeout 600 espflash monitor --chip esp32 --port "$port" --non-interactive 2>&1 \
    | tr -d '\r' | grep --line-buffered -E '^(BEGIN|INFO|PCM|END|ERROR|DONE)|panic|Exception' \
    | sed '/DONE/q' > "$root/data/esp32/$name.log" || true
cd "$root"
.venv/bin/python -I tools/esp32_speak.py "data/esp32/$name.log" "$models/speech.ref.f32" "samples/$name.wav" --json "results/$name.json"
