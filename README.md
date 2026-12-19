# cross-lingual-probing

# LING 486 Final Project

This project trains and evaluates an XLM-RoBERTa dependency parser on the
English and Russian Universal Dependencies treebanks. It also compares
attention-head changes, trains per-head linear probes, and saves plots.

## Files

- `main.py` — Runs the full workflow: parser training/evaluation, head-delta
  analysis, linear probes, and plot generation.
- `config.py` — Shared model, data paths, training settings, and random seeding.
- `download_ud.py` — Downloads the English EWT and Russian GSD UD data splits.
- `data_ud.py` — Parses CoNLL-U data and prepares tokenized batches.
- `parser_model.py` — Defines the XLM-R biaffine dependency parser and evaluation
  metrics.
- `train_runs.py` — Trains the baseline and language-adapted models, evaluates
  them, and saves model checkpoints.
- `head_deltas.py` — Measures per-attention-head parameter changes and selects
  candidate heads.
- `linear_probes.py` — Extracts attention-head representations and evaluates
  role/case probes.
- `plot_results.py` — Creates metric charts, head-delta heatmaps, and probe
  heatmaps.

## Install packages

Run this in PowerShell if the required packages are not already installed.
PyTorch may be installed separately from the official PyTorch instructions if
you need a specific CUDA/GPU build.

```powershell
& "C:\Users\shubi\OneDrive\Documents\anaconda\python.exe" -m pip install numpy torch transformers matplotlib
```

The first run also needs internet access to download the XLM-RoBERTa model from
Hugging Face.

## Data

`config.py` expects the English and Russian `.conllu` train, dev, and test files
under `C:\Users\shubi\OneDrive\Documents\LING 486\final\data`. To download these
splits to that location, run:

```powershell
& "C:\Users\shubi\OneDrive\Documents\anaconda\python.exe" "C:\Users\shubi\OneDrive\Documents\LING 486\final\code\download_ud.py"
```

If your data is stored elsewhere, update the six data paths in `config.py`.

## Run

Run the complete experiment from PowerShell:

```powershell
& "C:\Users\shubi\OneDrive\Documents\anaconda\python.exe" "c:\Users\shubi\OneDrive\Documents\LING 486\final\code\main.py"
```

Training checkpoints are written to `checkpoints_xlmr_ud` and generated plots
to its `plots` subdirectory by default. Runtime depends on the available
hardware; a GPU is recommended.
