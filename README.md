# DGA Sentinel

A production-oriented Domain Generation Algorithm detection platform. It trains and
compares classical machine-learning and character-level recurrent neural models,
selects the production model on validation ROC-AUC, and serves predictions through a
dark Streamlit dashboard.

## Features

- Automatic local discovery of legitimate and DGA CSV datasets
- Domain normalization, validation, de-duplication, shuffling, and stratified splits
- Logistic Regression, Random Forest, XGBoost, Simple RNN, GRU, LSTM, and BiLSTM
- Accuracy, precision, recall, F1, ROC-AUC, and average precision evaluation
- Persisted models, registry, test predictions, plots, training curves, and logs
- Single-domain test and production environments
- CSV batch scanning and downloadable results
- Interactive comparison and analytics pages

## Setup

Python 3.10 or 3.11 is recommended because it has broad TensorFlow support.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

The project uses only the files already present in `Data/`; it never downloads data.
Recognized CSV columns are `domain`, `url`, `hostname`, and `host`.

## Train

Train all available models on the complete dataset:

```bash
python train.py
```

Useful development commands:

```bash
# Faster end-to-end run
python train.py --sample-per-class 50000 --epochs 5

# Classical models only
python train.py --skip-deep

# Selected models
python train.py --models logistic_regression gru --epochs 5
```

Full training on approximately 675,000 domains and four recurrent architectures can
take a significant amount of time. A CUDA-enabled TensorFlow environment is
recommended for that run.

The winning model is selected using validation ROC-AUC, not test performance. The test
set is used only for the final comparison metrics.

## Run

```bash
streamlit run app.py
```

Command-line production inference is also available:

```bash
python predict.py google.com xj3k9q2m.biz
```

## Batch CSV

Upload a CSV containing a `domain` column:

```csv
domain
google.com
xj3k9q2m.biz
```

## Project structure

```text
DGA_Project/
├── Data/                       # Supplied local datasets
├── models/                     # Model artifacts and registry
├── notebooks/                  # Optional experimentation
├── results/                    # Metrics, plots, logs, predictions
├── src/
│   ├── config.py
│   ├── data_processing.py
│   ├── evaluation.py
│   ├── features.py
│   ├── inference.py
│   ├── model_training.py
│   └── utils.py
├── .streamlit/config.toml
├── app.py
├── train.py
├── predict.py
└── requirements.txt
```

## Streamlit Community Cloud

1. Train models before deployment.
2. Commit `models/registry.json`, all referenced model artifacts, and result JSON/CSV
   files. The default `.gitignore` excludes large model binaries, so force-add only
   artifacts that fit the hosting limits.
3. Set `app.py` as the entry point and use Python 3.11.

Large neural artifacts may exceed Git or Streamlit limits. In that case, deploy the
best compact classical model or use Git LFS on a hosting platform that supports it.
