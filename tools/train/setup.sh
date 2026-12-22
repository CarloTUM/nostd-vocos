#!/bin/sh
# Prepare a rented GPU machine for train.py: packages, LJSpeech, 16 kHz arrays.
# Expects an image with PyTorch and torchaudio for its GPUs already installed.
#
#   sh setup.sh        (in the directory that holds prepare.py and train.py)
set -eu
pip freeze | grep -E '^(torch|torchaudio|torchvision)==' > constraints.txt
pip install -q --root-user-action=ignore -c constraints.txt vocos soundfile scipy
python -c "import torch, torchaudio, vocos; print('torch', torch.__version__, 'torchaudio', torchaudio.__version__, 'gpus', torch.cuda.device_count())"
if [ ! -d data16k ]; then
    (apt-get update -qq && apt-get install -y -qq lbzip2) >/dev/null 2>&1 || true
    mkdir -p dl
    curl -fsSL --retry 3 -o dl/LJSpeech-1.1.tar.bz2 https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
    if command -v lbzip2 >/dev/null; then tar -I lbzip2 -xf dl/LJSpeech-1.1.tar.bz2 -C dl; else tar -xjf dl/LJSpeech-1.1.tar.bz2 -C dl; fi
    python prepare.py dl/LJSpeech-1.1 data16k.tmp --jobs "$(nproc | awk '{ print ($1 > 64) ? 64 : $1 }')"
    mv data16k.tmp data16k
    rm -rf dl
fi
ls -la data16k
