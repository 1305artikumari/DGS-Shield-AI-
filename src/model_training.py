"""Factories and trainers for classical and neural models."""

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import MODELS_DIR, TrainingConfig
from .features import DomainFeatureExtractor

LOGGER = logging.getLogger(__name__)


def available_ml_models(config: TrainingConfig) -> dict[str, Pipeline]:
    """Build supported classical models; include XGBoost when installed."""

    models: dict[str, Pipeline] = {
        "logistic_regression": Pipeline(
            [
                ("features", DomainFeatureExtractor()),
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=config.random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("features", DomainFeatureExtractor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=config.random_state,
                    ),
                ),
            ]
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["xgboost"] = Pipeline(
            [
                ("features", DomainFeatureExtractor()),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=400,
                        max_depth=8,
                        learning_rate=0.08,
                        subsample=0.85,
                        colsample_bytree=0.9,
                        eval_metric="logloss",
                        n_jobs=-1,
                        random_state=config.random_state,
                    ),
                ),
            ]
        )
    except ImportError:
        LOGGER.warning("XGBoost is unavailable and will be skipped")
    return models


def train_ml_model(
    name: str,
    model: Pipeline,
    train_domains: np.ndarray,
    train_labels: np.ndarray,
    output_dir: Path = MODELS_DIR,
) -> tuple[Pipeline, Path]:
    """Fit and persist one classical model."""

    LOGGER.info("Training %s", name)
    model.fit(train_domains, train_labels)
    path = output_dir / f"{name}.joblib"
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return model, path


def _tensorflow() -> Any:
    try:
        import tensorflow as tf

        return tf
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required for deep-learning models. "
            "Install the dependencies in requirements.txt."
        ) from exc


def build_vectorizer(config: TrainingConfig, train_domains: np.ndarray) -> Any:
    """Fit a character-level integer vectorizer on training data only."""

    tf = _tensorflow()
    vectorizer = tf.keras.layers.TextVectorization(
        standardize="lower_and_strip_punctuation",
        split="character",
        max_tokens=config.max_vocabulary_size,
        output_mode="int",
        output_sequence_length=config.max_sequence_length,
    )
    vectorizer.adapt(tf.convert_to_tensor(train_domains, dtype=tf.string))
    return vectorizer


def build_deep_model(name: str, vectorizer: Any, config: TrainingConfig) -> Any:
    """Create one of the requested recurrent neural architectures."""

    tf = _tensorflow()
    inputs = tf.keras.Input(shape=(), dtype=tf.string, name="domain")
    sequence = vectorizer(inputs)
    vocabulary_size = len(vectorizer.get_vocabulary())
    x = tf.keras.layers.Embedding(
        vocabulary_size, 48, mask_zero=True, name="character_embedding"
    )(sequence)
    recurrent_layers = {
        "gru": tf.keras.layers.GRU(64),
        "lstm": tf.keras.layers.LSTM(64),
        "bidirectional_lstm": tf.keras.layers.Bidirectional(
            tf.keras.layers.LSTM(64)
        ),
    }
    if name not in recurrent_layers:
        raise ValueError(f"Unknown deep model: {name}")
    x = recurrent_layers[name](x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(32, activation="relu")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="probability")(x)
    model = tf.keras.Model(inputs, outputs, name=name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def train_deep_model(
    name: str,
    model: Any,
    train_domains: np.ndarray,
    train_labels: np.ndarray,
    validation_domains: np.ndarray,
    validation_labels: np.ndarray,
    config: TrainingConfig,
    output_dir: Path = MODELS_DIR,
) -> tuple[Any, dict[str, list[float]], Path]:
    """Train a neural model with early stopping and persist it."""

    tf = _tensorflow()
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=config.early_stopping_patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            path, monitor="val_loss", save_best_only=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", patience=1, factor=0.5
        ),
    ]
    LOGGER.info("Training %s", name)
    train_tensor = tf.convert_to_tensor(train_domains, dtype=tf.string)
    validation_tensor = tf.convert_to_tensor(validation_domains, dtype=tf.string)
    history = model.fit(
        train_tensor,
        train_labels,
        validation_data=(validation_tensor, validation_labels),
        epochs=config.epochs,
        batch_size=config.batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    model = tf.keras.models.load_model(path)
    return model, history.history, path
