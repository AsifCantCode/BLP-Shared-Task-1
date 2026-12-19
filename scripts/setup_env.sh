#!/usr/bin/env bash
# Linux / WSL / server version of setup_env.bat. Run from the repo root:  bash scripts/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
eval "$(conda shell.bash hook)"
conda env list | grep -q '^banglaknight ' || conda create -n banglaknight python=3.11 -y
conda activate banglaknight
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m ipykernel install --user --name banglaknight --display-name "Python (banglaknight)"
python -c "import torch; print('torch', torch.__version__, '| cuda available', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
