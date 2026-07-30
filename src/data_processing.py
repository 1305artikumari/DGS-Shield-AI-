"""Dataset discovery, cleaning, and splitting."""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, TrainingConfig

LOGGER = logging.getLogger(__name__)
VALID_DOMAIN = re.compile(r"^(?=.{1,253}$)[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?$")


@dataclass
class DatasetSplits:
    """Train, validation, and test partitions."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


class DomainDataLoader:
    """Load the supplied domain datasets without network access."""

    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = Path(data_dir)

    def _find_dataset(self, keywords: tuple[str, ...]) -> Path:
        csv_files = sorted(self.data_dir.glob("*.csv"))
        for path in csv_files:
            name = path.name.lower()
            if any(keyword in name for keyword in keywords):
                return path
        raise FileNotFoundError(
            f"No CSV matching {keywords} found in {self.data_dir}. "
            f"Available files: {[path.name for path in csv_files]}"
        )

    @staticmethod
    def _read_domains(path: Path, label: int) -> pd.DataFrame:
        frame = pd.read_csv(path)
        normalized_columns = {str(column).lower().strip(): column for column in frame.columns}
        domain_column = next(
            (
                normalized_columns[name]
                for name in ("domain", "url", "hostname", "host")
                if name in normalized_columns
            ),
            None,
        )
        if domain_column is None:
            if len(frame.columns) == 1:
                domain_column = frame.columns[0]
            else:
                raise ValueError(f"Could not identify a domain column in {path.name}")
        return pd.DataFrame({"domain": frame[domain_column], "label": label})

    @staticmethod
    def clean_domain(value: object) -> str | None:
        """Normalize a URL/hostname and reject malformed values."""

        if pd.isna(value):
            return None
        domain = str(value).strip().lower()
        domain = re.sub(r"^[a-z][a-z0-9+.-]*://", "", domain)
        domain = domain.split("/")[0].split("?")[0].split("#")[0]
        domain = domain.rsplit("@", 1)[-1].split(":")[0].strip(".")
        if domain.startswith("www."):
            domain = domain[4:]
        if not VALID_DOMAIN.fullmatch(domain) or ".." in domain:
            return None
        if any(len(part) > 63 or not part for part in domain.split(".")):
            return None
        return domain

    def load(self, max_samples_per_class: int | None = None) -> pd.DataFrame:
        """Load, clean, de-duplicate, balance optionally, and shuffle data."""

        legitimate_path = self._find_dataset(("legit", "alexa", "benign"))
        dga_path = self._find_dataset(("dga", "malicious"))
        LOGGER.info("Loading %s and %s", legitimate_path.name, dga_path.name)
        data = pd.concat(
            [
                self._read_domains(legitimate_path, 0),
                self._read_domains(dga_path, 1),
            ],
            ignore_index=True,
        )
        initial_rows = len(data)
        data["domain"] = data["domain"].map(self.clean_domain)
        data = data.dropna(subset=["domain"]).drop_duplicates(subset=["domain"], keep=False)
        if max_samples_per_class:
            data = pd.concat(
                [
                    group.sample(
                        min(len(group), max_samples_per_class), random_state=42
                    )
                    for _, group in data.groupby("label")
                ],
                ignore_index=True,
            )
        data = data.sample(frac=1, random_state=42).reset_index(drop=True)
        LOGGER.info("Prepared %d rows (removed %d)", len(data), initial_rows - len(data))
        return data

    @staticmethod
    def split(data: pd.DataFrame, config: TrainingConfig) -> DatasetSplits:
        """Create stratified train, validation, and test splits."""

        train, remainder = train_test_split(
            data,
            test_size=config.validation_size + config.test_size,
            stratify=data["label"],
            random_state=config.random_state,
        )
        relative_test_size = config.test_size / (
            config.validation_size + config.test_size
        )
        validation, test = train_test_split(
            remainder,
            test_size=relative_test_size,
            stratify=remainder["label"],
            random_state=config.random_state,
        )
        return DatasetSplits(
            train.reset_index(drop=True),
            validation.reset_index(drop=True),
            test.reset_index(drop=True),
        )
