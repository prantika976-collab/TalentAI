"""
app/core/config.py

Centralized configuration management for the TalentMatch AI Candidate
Ranking System.

Features:
- Dataclass-based configuration models
- YAML configuration loading
- Environment variable overrides
- Configuration validation
- Singleton access helper
- Runtime reload support
- Structured logging
- Production-ready error handling

Environment Variable Examples:
    TALENTMATCH_API_PORT=8080
    TALENTMATCH_DEBUG=true
    TALENTMATCH_TOP_K_RESULTS=50
    TALENTMATCH_SIMILARITY_THRESHOLD=0.35
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import yaml
except ImportError as exc:
    raise ImportError(
        "PyYAML is required for config loading. "
        "Install with: pip install pyyaml"
    ) from exc

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ConfigurationError(Exception):
    """Raised when configuration validation fails."""


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DataConfig:
    """
    Data-related configuration.

    Attributes:
        raw_data_dir: Directory containing raw datasets.
        processed_data_dir: Directory containing processed datasets.
        output_dir: Directory for outputs and reports.
        embeddings_dir: Directory for embedding storage.
    """

    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    output_dir: str = "outputs"
    embeddings_dir: str = "embeddings"


@dataclass(slots=True)
class ModelConfig:
    """
    Model-related configuration.

    Attributes:
        embedding_model_name: SentenceTransformer model name.
        similarity_threshold: Minimum semantic similarity threshold.
        max_candidates: Maximum candidate pool size.
        top_k_results: Default top-k retrieval size.
    """

    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    similarity_threshold: float = 0.30
    max_candidates: int = 100_000
    top_k_results: int = 20


@dataclass(slots=True)
class ScoringConfig:
    """
    Candidate scoring weights.

    Weights must sum to 1.0.
    """

    semantic_weight: float = 0.30
    skill_weight: float = 0.30
    experience_weight: float = 0.20
    behavior_weight: float = 0.10
    integrity_weight: float = 0.10

    def total_weight(self) -> float:
        """Return total scoring weight."""
        return (
            self.semantic_weight
            + self.skill_weight
            + self.experience_weight
            + self.behavior_weight
            + self.integrity_weight
        )


@dataclass(slots=True)
class ValidationConfig:
    """
    Validation-related configuration.
    """

    anomaly_threshold: float = 50.0
    honeypot_threshold: float = 50.0
    minimum_profile_completeness: float = 60.0


@dataclass(slots=True)
class APIConfig:
    """
    API-related configuration.
    """

    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False


@dataclass(slots=True)
class AppConfig:
    """
    Root application configuration.
    """

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    api: APIConfig = field(default_factory=APIConfig)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.

        Returns:
            Dictionary representation of configuration.
        """
        return asdict(self)

    def validate(self) -> None:
        """
        Validate configuration values.

        Raises:
            ConfigurationError: If validation fails.
        """
        logger.debug("Validating application configuration.")

        # Validate scoring weights
        total_weight = self.scoring.total_weight()

        if abs(total_weight - 1.0) > 1e-6:
            raise ConfigurationError(
                f"Scoring weights must sum to 1.0 "
                f"(current={total_weight:.4f})"
            )

        # Validate thresholds
        threshold_fields = [
            self.validation.anomaly_threshold,
            self.validation.honeypot_threshold,
            self.validation.minimum_profile_completeness,
        ]

        for value in threshold_fields:
            if not 0 <= value <= 100:
                raise ConfigurationError(
                    "Validation thresholds must be between 0 and 100."
                )

        # Validate similarity threshold
        if not 0.0 <= self.model.similarity_threshold <= 1.0:
            raise ConfigurationError(
                "similarity_threshold must be between 0 and 1."
            )

        # Validate API port
        if not 1 <= self.api.port <= 65535:
            raise ConfigurationError(
                f"Invalid API port: {self.api.port}"
            )

        # Validate top-k
        if self.model.top_k_results <= 0:
            raise ConfigurationError(
                "top_k_results must be positive."
            )

        if self.model.max_candidates <= 0:
            raise ConfigurationError(
                "max_candidates must be positive."
            )

        logger.info("Configuration validation successful.")


# ---------------------------------------------------------------------------
# Config Loader
# ---------------------------------------------------------------------------


class ConfigLoader:
    """
    Load and validate application configuration.

    Supports:
    - YAML configuration files
    - Environment variable overrides
    - Validation
    """

    ENV_PREFIX = "TALENTMATCH_"

    def __init__(
        self,
        config_path: Optional[str] = None,
    ) -> None:
        """
        Initialize ConfigLoader.

        Args:
            config_path: Optional YAML configuration path.
        """
        self.config_path = config_path

    def load(self) -> AppConfig:
        """
        Load configuration.

        Returns:
            Validated AppConfig instance.
        """
        config = AppConfig()

        if self.config_path:
            config = self._load_yaml(config)

        self._apply_environment_overrides(config)

        config.validate()

        return config

    def reload(self) -> AppConfig:
        """
        Reload configuration.

        Returns:
            Updated AppConfig.
        """
        logger.info("Reloading configuration.")
        return self.load()

    def _load_yaml(self, config: AppConfig) -> AppConfig:
        """
        Load YAML configuration.

        Args:
            config: Existing configuration.

        Returns:
            Updated configuration.
        """
        path = Path(self.config_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {path}"
            )

        logger.info("Loading configuration from %s", path)

        try:
            with path.open("r", encoding="utf-8") as file:
                yaml_data = yaml.safe_load(file) or {}
        except Exception as exc:
            raise ConfigurationError(
                f"Failed to read YAML config: {exc}"
            ) from exc

        self._update_dataclass(config, yaml_data)

        return config

    def _update_dataclass(
        self,
        config: AppConfig,
        data: Dict[str, Any],
    ) -> None:
        """
        Update dataclass values from dictionary.
        """
        for section_name, section_data in data.items():
            if not hasattr(config, section_name):
                continue

            section = getattr(config, section_name)

            if not isinstance(section_data, dict):
                continue

            for key, value in section_data.items():
                if hasattr(section, key):
                    setattr(section, key, value)

    def _apply_environment_overrides(
        self,
        config: AppConfig,
    ) -> None:
        """
        Apply environment variable overrides.
        """
        logger.debug("Applying environment variable overrides.")

        env_map = {
            "TALENTMATCH_API_PORT":
                ("api", "port", int),
            "TALENTMATCH_DEBUG":
                ("api", "debug", self._to_bool),
            "TALENTMATCH_TOP_K_RESULTS":
                ("model", "top_k_results", int),
            "TALENTMATCH_MAX_CANDIDATES":
                ("model", "max_candidates", int),
            "TALENTMATCH_SIMILARITY_THRESHOLD":
                ("model", "similarity_threshold", float),
            "TALENTMATCH_EMBEDDING_MODEL_NAME":
                ("model", "embedding_model_name", str),
            "TALENTMATCH_ANOMALY_THRESHOLD":
                ("validation", "anomaly_threshold", float),
            "TALENTMATCH_HONEYPOT_THRESHOLD":
                ("validation", "honeypot_threshold", float),
        }

        for env_name, mapping in env_map.items():
            value = os.getenv(env_name)

            if value is None:
                continue

            section_name, field_name, converter = mapping

            try:
                converted_value = converter(value)

                section = getattr(config, section_name)

                setattr(
                    section,
                    field_name,
                    converted_value,
                )

                logger.info(
                    "Applied env override: %s=%s",
                    env_name,
                    converted_value,
                )

            except Exception as exc:
                logger.warning(
                    "Failed applying env override %s: %s",
                    env_name,
                    exc,
                )

    @staticmethod
    def _to_bool(value: str) -> bool:
        """
        Convert string to boolean.
        """
        return value.strip().lower() in {
            "1",
            "true",
            "yes",
            "y",
            "on",
        }


# ---------------------------------------------------------------------------
# Singleton Configuration Access
# ---------------------------------------------------------------------------

_CONFIG_INSTANCE: Optional[AppConfig] = None
_CONFIG_PATH: Optional[str] = None


def get_config(
    config_path: Optional[str] = None,
) -> AppConfig:
    """
    Get singleton application configuration.

    Args:
        config_path: Optional config file path.

    Returns:
        AppConfig instance.
    """
    global _CONFIG_INSTANCE
    global _CONFIG_PATH

    if _CONFIG_INSTANCE is None:
        _CONFIG_PATH = config_path

        loader = ConfigLoader(config_path=config_path)

        _CONFIG_INSTANCE = loader.load()

        logger.info("Configuration initialized.")

    return _CONFIG_INSTANCE


def reload_config() -> AppConfig:
    """
    Reload singleton configuration.

    Returns:
        Updated AppConfig.
    """
    global _CONFIG_INSTANCE

    loader = ConfigLoader(config_path=_CONFIG_PATH)

    _CONFIG_INSTANCE = loader.reload()

    return _CONFIG_INSTANCE


# ---------------------------------------------------------------------------
# Main Example
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | "
            "%(name)s | %(message)s"
        ),
    )

    print("\n=== TALENTMATCH CONFIGURATION ===\n")

    config = get_config()

    print("Data Config:")
    print(config.data)

    print("\nModel Config:")
    print(config.model)

    print("\nScoring Config:")
    print(config.scoring)

    print("\nValidation Config:")
    print(config.validation)

    print("\nAPI Config:")
    print(config.api)

    print("\n=== DICTIONARY VIEW ===\n")
    print(config.to_dict())

    print("\n=== VALIDATION ===\n")

    try:
        config.validate()
        print("Configuration validation passed.")
    except ConfigurationError as exc:
        print(f"Validation failed: {exc}")