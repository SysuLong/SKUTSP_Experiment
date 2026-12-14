# SKUTSP

SKUTSP forecasts monthly retail sales from product attributes, sales histories, and numerical covariates. It combines **SKUPool**, which organizes windows across products for shared training, with **Multiscale Interaction Forecasting (MIF)**, which integrates multivariate decomposition and attention-based forecasting.

```mermaid
flowchart LR
    A[Product embeddings and sales windows] --> B[SKUPool]
    B --> C[MIF preprocessing: GRA and MEMD]
    C --> D[MIF forecasting: TSA and HED]
    D --> E[Three-month sales forecasts]
```

## Installation

The verified environment is Python 3.8.20 with PyTorch 2.3.1.

```bash
git clone https://github.com/SysuLong/SKUTSP_Experiment.git
cd SKUTSP_Experiment
python -m pip install -r requirements.txt
```

Install the appropriate CPU or CUDA build of PyTorch for your system.

## Included data

Datasets A and B are included under `data/` as compressed CSV files. Prepare them once:

```bash
python scripts/prepare_data.py
python scripts/verify_data.py
```

The preparation script decompresses the files and verifies their checksums. The compressed repository is below 100 MB; the extracted CSV files occupy approximately 859 MB.

| Dataset | Input steps | Forecast steps | Training windows | Validation windows | Test windows |
|---|---:|---:|---:|---:|---:|
| A | 8 | 3 | 43,013 | 5,377 | 5,376 |
| B | 16 | 3 | 4,555 | 569 | 570 |

Each step spans 30 days. `data_train.csv` is training, `data_test.csv` is validation, and `data_pred.csv` is final testing. `sku_store_mean.csv` contains normalization factors. Product and store identifiers use anonymous tokens; product embeddings are provided as 50-dimensional numerical features. See [data fields](data/README.md).

## Train SKUTSP

Run commands from the repository root:

```bash
python main.py --dataset A --feature-mode memd --prepare --device cuda:0 --output-dir outputs/SKUTSP_A
python main.py --dataset B --feature-mode memd --prepare --device cuda:0 --output-dir outputs/SKUTSP_B
```

`--prepare` generates the MIF decomposition features in the run directory. Use `--device cpu` for CPU execution. Each run saves its configuration, checkpoint, training scaler, losses, predictions, and metrics. Choose a new output directory for each run.

Defaults are in [configs/SKUTSP.json](configs/SKUTSP.json). Options include `--learning-rate`, `--batch-size`, `--epochs`, and `--seed`; run `python main.py --help` for the full interface.

## Baselines

Neural baselines: Informer, DLinear, Crossformer, iTransformer, PatchTST, ModernTCN, TPGN, and TimeMixer.

```bash
python run_baselines.py --model Informer --dataset A --device cuda:0
python run_baselines.py --model Crossformer --dataset A --device cuda:0
python run_baselines.py --model all --dataset B --device cuda:0
```

Run XGBoost:

```bash
python run_baselines.py --model XGBoost --dataset A --output-dir outputs/XGBoost_A
python run_baselines.py --model XGBoost --dataset B --output-dir outputs/XGBoost_B
```

After training SKUTSP on Dataset B, run the statistical comparison with Naive, Seasonal Naive, ETS, and AutoARIMA:

```bash
python run_statistical_baselines.py --skutsp-predictions outputs/SKUTSP_B/pred.npy --output-dir outputs/statistical --workers 8
```

Keep `true.npy` beside `pred.npy`. The evaluator checks the targets before computing the metrics. See [the experimental protocol](docs/PROTOCOL.md) for evaluation details.

## Model structure

| Framework component | Implementation |
|---|---|
| SKUPool | `engines/skutsp/data/data_loader.py` — `Dataset_SKUPool` |
| MIF preprocessing | `engines/skutsp/data/mif_preprocessor.py` — `MIFPreprocessor` |
| GRA and decomposition algorithms | `engines/skutsp/data/gra_memd_processor.py`, `engines/skutsp/models/memd_imp.py` |
| MIF neural forecasting | `engines/skutsp/models/MIF.py` — `MIF` |
| Two-Stage Attention (TSA) | `engines/skutsp/models/TSA.py` |
| Hierarchical Encoder-Decoder (HED) | `engines/skutsp/models/HED.py` |
| SKUTSP model interface | `engines/skutsp/models/SKUTSP_model.py` — `SKUTSP_Model` |

MIF feature decomposition runs before neural training. `SKUTSP_Model` uses the MIF neural architecture to forecast from the augmented inputs.

## Repository layout

```text
main.py                         SKUTSP entry point
run_baselines.py                Unified baseline entry point
baselines/                      Individual baseline launchers
run_statistical_baselines.py    Statistical evaluation
configs/                        Model and training parameters
engines/skutsp/                 SKUPool, MIF, TSA, HED, and training
engines/baselines/              Baseline implementations
reproducibility/                Shared command-line and runtime utilities
scripts/                        Data preparation, checks, and batch runs
data/                           Included compressed data and schema
docs/                           Experimental protocol
provenance/                     Source attribution and release manifest
```

Generated training outputs and extracted CSV files are ignored by Git. The compressed dataset files remain part of the repository.

## Source attribution

SKUTSP source: [SysuLong/SKUTSP_model](https://github.com/SysuLong/SKUTSP_model), commit `18355b703c75ae3f5bfaada667c488e9c144c492`. Source records are in `provenance/`. The baseline license is preserved in [LICENSE.baselines](LICENSE.baselines).

Muon kernels: [KellerJordan/Muon](https://github.com/KellerJordan/Muon), commit `f98f1cacc0263b04290753e32be8d498c1efc806`, under the [MIT license](LICENSE.muon).
