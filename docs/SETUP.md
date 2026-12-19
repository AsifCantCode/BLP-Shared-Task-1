# BanglaKnight (BLP-2027 Shared Task 1) — environment setup

Tested on Windows with an **RTX 3060 (12 GB)**, driver 621.47. Any NVIDIA GPU with 8 GB or more works for `base` models; `large` models need about 12 GB (use `GRAD_CKPT=True` on smaller cards).

**Fastest route:** double-click `setup_env.bat` in the repo root (Windows), or run `bash scripts/setup_env.sh` (Linux). The steps below are what those scripts do, for when you want to do it by hand or something fails.

## 0. Before you start

- **NVIDIA driver:** run `nvidia-smi` in a terminal. The header should show a driver version and a CUDA version of 12.4 or higher (newer drivers label it `CUDA UMD Version`). If the command isn't found, or shows a lower CUDA version, install the latest Game Ready / Studio driver from nvidia.com and reboot.
- **You do not need the CUDA Toolkit.** The PyTorch wheels ship their own CUDA 12.4 runtime; only the driver matters.
- **Conda:** Miniconda or Anaconda. Run every command below in **Anaconda Prompt**.

> **About cu124:** PyTorch stopped publishing CUDA 12.4 wheels after **2.6.0**, so this setup pins `torch==2.6.0`. That version is fine for fine-tuning BanglaBERT, XLM-R, MuRIL and mDeBERTa. If you later need a newer PyTorch, see the cu126 note at the bottom.

## 1. Create the environment

```bat
conda create -n banglaknight python=3.11 -y
conda activate banglaknight
```

## 2. Install PyTorch (CUDA 12.4 build)

```bat
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

## 3. Install the rest

```bat
pip install -r requirements.txt
python -m ipykernel install --user --name banglaknight --display-name "Python (banglaknight)"
```

- `requirements.txt` holds `transformers` below v5 so it stays compatible with torch 2.6.
- `sentencepiece` and `protobuf` are needed for the XLM-R, MuRIL and mDeBERTa tokenizers (EXP-003 to EXP-005).
- The `ipykernel` line registers the environment as a Jupyter kernel. In a notebook, pick **Python (banglaknight)**.

## 4. Verify the GPU

```bat
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected output: `2.6.0+cu124 12.4 True NVIDIA GeForce RTX 3060`

If it prints `False` or a version ending in `+cpu`:
1. `pip uninstall -y torch`, then rerun step 2 exactly as written (with `--index-url`).
2. Update the NVIDIA driver (step 0) and reboot.

Check bf16 support too (the starter notebook uses it automatically on Ampere cards):

```bat
python -c "import torch; print('bf16:', torch.cuda.is_bf16_supported())"
```

## 5. Data

Download `train.csv`, `dev.csv` and `devtest.csv` from <https://banglaknight.github.io/data/> and put them **in the repo root**, next to `bk_v1.ipynb`. From Jan 8, add `test.csv` there too. Git ignores them.

Start Jupyter from the repo root (or double-click `start_jupyter.bat`):

```bat
cd /d <path to the repo>
conda activate banglaknight
jupyter notebook
```

## 6. Day-to-day tips

- Watch VRAM with `nvidia-smi -l 2` in a second terminal while training.
- On *CUDA out of memory*: halve `BATCH`, double `GRAD_ACC`; for large models add `GRAD_CKPT=True`.
- Hugging Face models download to `%USERPROFILE%\.cache\huggingface`. Set `HF_HOME` (for example `set HF_HOME=E:\hf_cache`) if C: is short on space; xlm-roberta-large alone is about 2 GB.
- Never commit the CSVs or anything in `runs\`. The `.gitignore` already excludes them, so check `git status` before every push.
- If `pandas` 3 breaks something, `pip install "pandas<3"` is a safe fallback.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `torch.cuda.is_available()` is `False`, or the version ends in `+cpu` | `pip uninstall -y torch`, rerun step 2 with `--index-url`, update the NVIDIA driver |
| `CUDA out of memory` | Halve `BATCH`, double `GRAD_ACC`; for large models `GRAD_CKPT = True`; close games, browsers and other GPU apps |
| `setup_env.bat` says conda not found | Install Anaconda/Miniconda in the default location, or run the steps above in Anaconda Prompt |
| Tokenizer error for mDeBERTa | `pip install sentencepiece protobuf` |
| `... already has a finished run` | Use a new `RUN_ID`, or set `OVERWRITE = True` |
| Slow model downloads | `pip install hf_xet` (optional) |

## Note: if you ever need a newer PyTorch

Use the CUDA 12.6 build, which still supports the 3060 (Ampere, sm_86):

```bat
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -U transformers
```
