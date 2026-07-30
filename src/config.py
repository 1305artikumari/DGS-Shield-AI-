"""Central project configuration."""

from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "Data"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"


@dataclass(frozen=True)
class TrainingConfig:
    """Settings shared by the training pipelines."""

    random_state: int = 42
    test_size: float = 0.15
    validation_size: float = 0.15
    max_sequence_length: int = 63
    max_vocabulary_size: int = 70
    batch_size: int = 512
    epochs: int = 10
    early_stopping_patience: int = 2


MODEL_DISPLAY_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "gru": "GRU",
    "lstm": "LSTM",
    "bidirectional_lstm": "Bidirectional LSTM",
}
