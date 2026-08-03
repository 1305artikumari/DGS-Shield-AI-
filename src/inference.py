"""Unified loading and inference for persisted ML and DL models."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd

from .config import MODELS_DIR
from .data_processing import DomainDataLoader
from .utils import read_json


class ModelRepository:
    """Discover models and expose a consistent prediction interface."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = Path(models_dir)
        self.registry = read_json(self.models_dir / "registry.json", {})
        if not self.registry:
            raise FileNotFoundError(
                "No trained model registry was found. Run `python train.py` first."
            )

    @property
    def model_names(self) -> list[str]:
        names = list(self.registry["models"])
        try:
            import tensorflow  # noqa: F401
            return names
        except ImportError:
            return [
                name for name in names
                if self.registry["models"][name].get("type") != "deep_learning"
            ]

    @property
    def best_model_name(self) -> str:
        best = self.registry["best_model"]
        metadata = self.registry["models"].get(best, {})
        if metadata.get("type") == "deep_learning":
            try:
                import tensorflow  # noqa: F401
            except ImportError:
                ml_models = [
                    (m_name, m_data)
                    for m_name, m_data in self.registry["models"].items()
                    if m_data.get("type") != "deep_learning"
                ]
                if ml_models:
                    ml_models.sort(
                        key=lambda x: x[1].get("validation_roc_auc", 0), reverse=True
                    )
                    return ml_models[0][0]
        return best

    @lru_cache(maxsize=8)
    def load(self, name: str) -> Any:
        if name not in self.registry["models"]:
            raise KeyError(f"Unknown model: {name}")
        metadata = self.registry["models"][name]
        path = self.models_dir / metadata["artifact"]
        if metadata["type"] == "deep_learning":
            try:
                import tensorflow as tf
            except ImportError as err:
                raise RuntimeError(
                    f"TensorFlow is required for deep learning models ({metadata.get('display_name', name)}). "
                    "Please install tensorflow (`pip install tensorflow`) or select a classical ML model "
                    "(e.g., Logistic Regression, Random Forest, XGBoost) in the model selector."
                ) from err

            return tf.keras.models.load_model(path)
        return joblib.load(path)

    def predict(self, domains: Iterable[str], name: str | None = None) -> pd.DataFrame:
        """Clean domains and return class, confidence, and probabilities."""

        selected_name = name or self.best_model_name
        metadata = self.registry["models"][selected_name]
        raw_domains = [str(domain) for domain in domains]
        cleaned = [DomainDataLoader.clean_domain(domain) for domain in raw_domains]
        valid_indices = [index for index, domain in enumerate(cleaned) if domain]
        probabilities = np.full(len(cleaned), np.nan, dtype=float)
        if valid_indices:
            valid_domains = np.asarray(
                [cleaned[index] for index in valid_indices], dtype=str
            )
            model = self.load(selected_name)
            if metadata["type"] == "deep_learning":
                try:
                    import tensorflow as tf
                except ImportError as err:
                    raise RuntimeError(
                        f"TensorFlow is required for deep learning models ({metadata.get('display_name', selected_name)}). "
                        "Please install tensorflow (`pip install tensorflow`) or select a classical ML model "
                        "(e.g., Logistic Regression, Random Forest, XGBoost) in the model selector."
                    ) from err

                valid_probabilities = np.asarray(
                    model.predict(
                        tf.convert_to_tensor(valid_domains, dtype=tf.string), verbose=0
                    )
                ).reshape(-1)
            else:
                valid_probabilities = model.predict_proba(valid_domains)[:, 1]
            probabilities[valid_indices] = valid_probabilities

        predictions = np.where(
            np.isnan(probabilities),
            "Invalid",
            np.where(probabilities >= 0.5, "DGA", "Legitimate"),
        )
        confidence = np.where(
            np.isnan(probabilities),
            np.nan,
            np.maximum(probabilities, 1 - probabilities),
        )
        return pd.DataFrame(
            {
                "domain": raw_domains,
                "cleaned_domain": cleaned,
                "prediction": predictions,
                "confidence": confidence,
                "dga_probability": probabilities,
                "legitimate_probability": 1 - probabilities,
                "model": metadata["display_name"],
            }
        )
