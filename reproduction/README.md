# Reproducing Few-Shot Classifier Updates and Exact Category Refresh for Remote Sensing Archives

Run the verification commands in a Linux checkout with Python 3.10 or later. They use the release inputs.

## Setup

From the repository root, create an environment and install the verification dependencies.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r experiments/configs/requirements-verification.txt
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
```

Download the ZIP files from [the release](https://github.com/Hqa77880011/sba-clip-jiis-reproducibility/releases/tag/reproduction-v1) into a directory named downloads. The installer verifies each ZIP and the SHA-256 of every member, then restores it at the path expected by the experiment code.

| Asset | Entries | Download size |
| --- | ---: | ---: |
| [reproduction-data](https://github.com/Hqa77880011/sba-clip-jiis-reproducibility/releases/download/reproduction-v1/sba-clip-jiis-reproducibility-reproduction-data.zip) | 66 | 29.71 MiB |
| [checkpoints](https://github.com/Hqa77880011/sba-clip-jiis-reproducibility/releases/download/reproduction-v1/sba-clip-jiis-reproducibility-checkpoints.zip) | 942 | 145.56 MiB |

```sh
mkdir -p downloads
gh release download reproduction-v1 -R Hqa77880011/sba-clip-jiis-reproducibility --pattern '*.zip' --dir downloads
python experiments/tools/install_assets.py downloads
```

## Verification

Verify predictions and feature caches with the predictor index and run exact category-refresh checks.

```sh
cd experiments
mkdir -p .replay
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python verify_data.py
PYTHONPATH=code python -m unittest discover -s code -p 'test_indexed_refresh.py'
```

## Running the study

The code includes cached classification, few-shot updates, full and indexed refresh, feature preparation, and the external fMoW, FLAIR and NAIP/NLCD evaluation. Use code/run_cached.py to replay or refit cached heads. The predictor archive contains the heads indexed by data/predictor-index.csv. The full pinned model environment is in code/requirements.txt.

The [configuration index](../experiments/configs/README.md) lists the bundled protocols, seeds and dependency files. The [paper](../paper/main.pdf) specifies the reported comparison and measurement conditions.

## Data and backbone sources

- [EuroSAT](https://github.com/phelber/eurosat)
- [UC Merced Land Use](http://weegee.vision.ucmerced.edu/datasets/landuse.html)
- [fMoW](https://github.com/fMoW/dataset)
- [IGN FLAIR](https://ignf.github.io/FLAIR/)
