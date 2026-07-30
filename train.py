"""Train, evaluate, compare, and persist all DGA detection models."""

import argparse
import logging
import time
from dataclasses import asdict, replace

import numpy as np
import pandas as pd

from src.config import MODEL_DISPLAY_NAMES, MODELS_DIR, RESULTS_DIR, TrainingConfig
from src.data_processing import DomainDataLoader
from src.evaluation import (
    evaluate_probabilities,
    predict_probabilities,
    save_evaluation_plots,
    save_training_plot,
)
from src.model_training import (
    available_ml_models,
    build_deep_model,
    build_vectorizer,
    train_deep_model,
    train_ml_model,
)
from src.utils import configure_logging, write_json

LOGGER = logging.getLogger(__name__)
DEEP_MODELS = ("gru", "lstm", "bidirectional_lstm")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-per-class",
        type=int,
        default=None,
        help="Optional per-class cap for development runs; default uses all rows.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--models",
        nargs="+",
        help="Optional model keys to train. By default, train every available model.",
    )
    parser.add_argument(
        "--skip-deep",
        action="store_true",
        help="Train classical models only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_logging(RESULTS_DIR / "training.log")
    config = replace(
        TrainingConfig(), epochs=args.epochs, batch_size=args.batch_size
    )

    data = DomainDataLoader().load(args.sample_per_class)
    splits = DomainDataLoader.split(data, config)
    dataset_stats = {
        "total": len(data),
        "legitimate": int((data["label"] == 0).sum()),
        "dga": int((data["label"] == 1).sum()),
        "train": len(splits.train),
        "validation": len(splits.validation),
        "test": len(splits.test),
    }
    write_json(RESULTS_DIR / "dataset_stats.json", dataset_stats)

    train_x = splits.train["domain"].to_numpy(dtype=str)
    train_y = splits.train["label"].to_numpy(dtype=int)
    validation_x = splits.validation["domain"].to_numpy(dtype=str)
    validation_y = splits.validation["label"].to_numpy(dtype=int)
    test_x = splits.test["domain"].to_numpy(dtype=str)
    test_y = splits.test["label"].to_numpy(dtype=int)

    requested = set(args.models or MODEL_DISPLAY_NAMES)
    registry: dict[str, dict] = {}
    comparison: list[dict] = []
    prediction_frame = pd.DataFrame({"domain": test_x, "actual": test_y})

    candidates: list[tuple[str, object, str, str, dict]] = []
    for name, model in available_ml_models(config).items():
        if name not in requested:
            continue
        started = time.perf_counter()
        try:
            model, artifact_path = train_ml_model(name, model, train_x, train_y)
            candidates.append(
                (
                    name,
                    model,
                    "machine_learning",
                    artifact_path.name,
                    {"training_seconds": time.perf_counter() - started},
                )
            )
        except Exception:
            LOGGER.exception("Training failed for %s; continuing", name)

    if not args.skip_deep and requested.intersection(DEEP_MODELS):
        try:
            vectorizer = build_vectorizer(config, train_x)
            for name in DEEP_MODELS:
                if name not in requested:
                    continue
                started = time.perf_counter()
                try:
                    model = build_deep_model(name, vectorizer, config)
                    model, history, artifact_path = train_deep_model(
                        name,
                        model,
                        train_x,
                        train_y,
                        validation_x,
                        validation_y,
                        config,
                    )
                    save_training_plot(name, history, RESULTS_DIR)
                    write_json(RESULTS_DIR / f"{name}_history.json", history)
                    candidates.append(
                        (
                            name,
                            model,
                            "deep_learning",
                            artifact_path.name,
                            {
                                "training_seconds": time.perf_counter() - started,
                                "epochs_trained": len(history.get("loss", [])),
                            },
                        )
                    )
                except Exception:
                    LOGGER.exception("Training failed for %s; continuing", name)
        except Exception:
            LOGGER.exception("Deep-learning setup failed; continuing with classical models")

    for name, model, model_type, artifact, extra in candidates:
        validation_probabilities = predict_probabilities(model, validation_x, model_type)
        validation_metrics = evaluate_probabilities(
            validation_y, validation_probabilities
        )
        test_probabilities = predict_probabilities(model, test_x, model_type)
        test_metrics = evaluate_probabilities(test_y, test_probabilities)
        prediction_frame[f"{name}_probability"] = test_probabilities
        save_evaluation_plots(name, test_y, test_probabilities, RESULTS_DIR)

        scalar_metrics = {
            key: value
            for key, value in test_metrics.items()
            if key
            in (
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "average_precision",
            )
        }
        comparison.append(
            {
                "model_key": name,
                "model": MODEL_DISPLAY_NAMES[name],
                **scalar_metrics,
                **extra,
            }
        )
        registry[name] = {
            "display_name": MODEL_DISPLAY_NAMES[name],
            "type": model_type,
            "artifact": artifact,
            "validation_roc_auc": validation_metrics["roc_auc"],
            "validation_f1": validation_metrics["f1"],
            "metrics": test_metrics,
            **extra,
        }

    if not registry:
        raise RuntimeError("No model trained successfully. Review results/training.log.")

    best_name = max(
        registry,
        key=lambda key: (
            registry[key]["validation_roc_auc"],
            registry[key]["validation_f1"],
        ),
    )
    for name in registry:
        registry[name]["is_best"] = name == best_name
    write_json(
        MODELS_DIR / "registry.json",
        {
            "best_model": best_name,
            "selection_metric": "validation_roc_auc",
            "models": registry,
            "training_config": asdict(config),
        },
    )
    pd.DataFrame(comparison).sort_values("roc_auc", ascending=False).to_csv(
        RESULTS_DIR / "model_comparison.csv", index=False
    )
    prediction_frame.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)
    LOGGER.info("Training complete. Best model: %s", MODEL_DISPLAY_NAMES[best_name])


if __name__ == "__main__":
    main()
