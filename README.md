# Cross-Lingual Probing

Fall 2026

## LING 486 Final Project

This project studies how XLM-RoBERTa reconfigures attention heads when adapting
from English dependency parsing to Russian. It trains and evaluates an
XLM-RoBERTa biaffine dependency parser, compares English and Russian
head-weight changes, trains per-head linear probes, and optionally replaces
attention-head activations to test whether selected heads transfer useful
Russian-specific information.

## Experiment design

The main workflow creates these checkpoints:

| Checkpoint | Training |
|---|---|
| `w0.pt` | Seeded, untrained XLM-RoBERTa parser |
| `w_en.pt` | Trained from `W0` on English EWT |
| `w_en_to_ru.pt` | Adapted from `W_EN` on Russian GSD |
| `w_ru.pt` | Trained from `W0` on Russian GSD for the matched Russian step budget |

The parser is evaluated with UAS, LAS, and nsubj/obj F1. The head analysis
compares parameter deltas between `W_EN -> W_EN_TO_RU` and `W0 -> W_RU`,
selecting candidate heads with a relative z-score threshold.

Linear probes test:

- English nsubj vs. obj role representations
- Russian nominative vs. accusative case representations
- Russian nsubj vs. obj role representations

## Requirements

- Python 3.9 or newer
- PyTorch
- NumPy
- Hugging Face Transformers
- Matplotlib

Install the Python dependencies in a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch numpy transformers matplotlib
```

For a CUDA build of PyTorch, install the build matching your NVIDIA driver
before running the experiment. Internet access is required on the first run to
download `FacebookAI/xlm-roberta-base`.

## Data

By default, `config.py` looks for the UD data in the following locations
relative to this repository:

```text
../data/UD_English-EWT/
../data/UD_Russian-GSD/
```

Download the English EWT and Russian GSD train/dev/test splits with:

```powershell
python download_ud.py
```

The script writes the data to `../data`. To use another location, update the
six `*_train_path`, `*_dev_path`, and `*_test_path` fields in
`ExperimentConfig`.

## Run the main experiment

From the repository root:

```powershell
python main.py
```

`main.py` runs all stages:

1. Parser training and test evaluation
2. Per-head cosine-delta and candidate-head analysis
3. English and Russian per-head linear probes
4. Summary and heatmap plot generation

Default runtime settings are seed `42`, batch size `16`, sequence length `128`,
and up to `3000` English steps plus `1500` Russian adaptation steps. The device
is selected automatically as CUDA when available and CPU otherwise. GPU memory
and runtime may require changing `batch_size`, model limits, or step budgets in
`config.py`.

## Run activation patching

After `main.py` has created the checkpoints, run:

```powershell
python patching.py
```

Patching loads `w_en.pt`, `w_en_to_ru.pt`, and `w_ru.pt`, then evaluates:

- Clean `W_EN -> RU` against English checkpoints patched with Russian head
  activations
- Clean `W0 -> RU` against English checkpoints patched with Russian head
  activations

The patch-head coordinates currently use the hard-coded list in
`run_saved_checkpoints_patching`.

## Outputs

The default output directory is `checkpoints_xlmr_ud/`.

Checkpoints:

- `w0.pt`
- `w_en.pt`
- `w_en_to_ru.pt`
- `w_ru.pt`

Plots under `checkpoints_xlmr_ud/plots/`:

- `parser_accuracy.png`
- `head_deltas_heatmaps.png`
- `delta_scatter.png`
- `probe_heatmaps_en_role.png`
- `probe_heatmaps_ru_case.png`
- `probe_heatmaps_ru_role.png`

The patching workflow additionally writes:

- `checkpoints_xlmr_ud/patching_paired_comparison.png`

The repository's `results/` and `graphs/` directories contain previously
generated example outputs and are not required for rerunning the experiment.

## Project files

- `config.py` - Model, data, training, probe, and seeding configuration
- `download_ud.py` - Downloads UD English EWT and Russian GSD splits
- `data_ud.py` - Parses CoNLL-U sentences and creates subword-to-word batches
- `parser_model.py` - XLM-R biaffine parser and UAS/LAS/F1 evaluation
- `train_runs.py` - Matched-budget checkpoint training and parser evaluation
- `head_deltas.py` - Per-head parameter cosine deltas and candidate selection
- `linear_probes.py` - Per-head English/Russian representation probes
- `plot_results.py` - Parser, delta, and probe visualizations
- `patching.py` - Head-activation patching experiments
- `main.py` - End-to-end main experiment entry point
- `run_exp.sh` - Example SLURM/GPU-cluster launcher for `main.py`
- `run_patching.sh` - Example SLURM/GPU-cluster launcher for `patching.py`
