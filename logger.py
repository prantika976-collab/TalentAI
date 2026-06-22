"""
app/core/logger.py

Centralized logging infrastructure for the TalentMatch AI Candidate
Ranking System.

This module provides production-grade logging capabilities including:

- Structured logging
- Console logging
- Rotating file logging
- Runtime reconfiguration
- Thread-safe logger management
- Singleton logger manager
- Safe directory creation
- Configuration validation

Example:
    from app.core.logger import get_logger

    logger = get_logger(__name__)
    logger.info("Application started")
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

try:
    from constants import (
        DEFAULT_LOG_FORMAT,
        DEFAULT_LOG_LEVEL,
    )
except Exception:
    DEFAULT_LOG_FORMAT = (
        "%(asctime)s | %(levelname)s | %(name)s | "
        "%(filename)s:%(lineno)d | %(message)s"
    )
    DEFAULT_LOG_LEVEL = "INFO"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class LoggerConfigurationError(Exception):
    """Raised when logger configuration is invalid."""


# ---------------------------------------------------------------------------
# Configuration Model
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class LoggerConfig:
    """
    Configuration model for logging infrastructure.

    Attributes:
        log_level:
            Logging level.
        log_format:
            Logging formatter string.
        log_directory:
            Directory used for log files.
        log_filename:
            Log file name.
        max_file_size_mb:
            Maximum file size before rotation.
        backup_count:
            Number of rotated backups to keep.
        enable_console_logging:
            Enable console logging.
        enable_file_logging:
            Enable file logging.
    """

    log_level: str = DEFAULT_LOG_LEVEL
    log_format: str = DEFAULT_LOG_FORMAT

    log_directory: str = "logs"
    log_filename: str = "talentmatch.log"

    max_file_size_mb: int = 10
    backup_count: int = 5

    enable_console_logging: bool = True
    enable_file_logging: bool = True

    def validate(self) -> None:
        """
        Validate logger configuration.

        Raises:
            LoggerConfigurationError:
                If configuration values are invalid.
        """
        valid_levels = {
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
            "CRITICAL",
        }

        if self.log_level.upper() not in valid_levels:
            raise LoggerConfigurationError(
                f"Invalid log level: {self.log_level}"
            )

        if self.max_file_size_mb <= 0:
            raise LoggerConfigurationError(
                "max_file_size_mb must be greater than 0."
            )

        if self.backup_count < 0:
            raise LoggerConfigurationError(
                "backup_count must be >= 0."
            )

        if not self.log_filename.strip():
            raise LoggerConfigurationError(
                "log_filename cannot be empty."
            )

        if not self.log_directory.strip():
            raise LoggerConfigurationError(
                "log_directory cannot be empty."
            )


# ---------------------------------------------------------------------------
# Logger Manager
# ---------------------------------------------------------------------------


class LoggerManager:
    """
    Centralized logger manager.

    Responsible for:

    - Logger initialization
    - Handler configuration
    - Formatter configuration
    - Runtime reconfiguration
    - Thread-safe access
    """

    _instance: Optional["LoggerManager"] = None
    _instance_lock = threading.Lock()

    def __new__(cls) -> "LoggerManager":
        """
        Create singleton instance.

        Returns:
            LoggerManager instance.
        """
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)

        return cls._instance

    def __init__(self) -> None:
        """Initialize manager."""
        if hasattr(self, "_initialized"):
            return

        self._config = LoggerConfig()
        self._loggers: Dict[str, logging.Logger] = {}
        self._logger_lock = threading.RLock()
        self._initialized = True

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    @property
    def config(self) -> LoggerConfig:
        """
        Get current logger configuration.

        Returns:
            LoggerConfig instance.
        """
        return self._config

    def initialize(self, config: Optional[LoggerConfig] = None) -> None:
        """
        Initialize logging system.

        Args:
            config:
                Optional logger configuration.
        """
        with self._logger_lock:
            if config:
                config.validate()
                self._config = config

            self._ensure_log_directory()

            root_logger = logging.getLogger()
            root_logger.handlers.clear()

            root_logger.setLevel(
                getattr(logging, self._config.log_level.upper())
            )

            formatter = logging.Formatter(self._config.log_format)

            if self._config.enable_console_logging:
                console_handler = logging.StreamHandler()
                console_handler.setFormatter(formatter)
                root_logger.addHandler(console_handler)

            if self._config.enable_file_logging:
                file_handler = self._create_file_handler()
                file_handler.setFormatter(formatter)
                root_logger.addHandler(file_handler)

            for logger in self._loggers.values():
                logger.handlers.clear()
                logger.propagate = True

    def reload(self, config: LoggerConfig) -> None:
        """
        Reload logging configuration.

        Args:
            config:
                New configuration.
        """
        config.validate()

        with self._logger_lock:
            self.shutdown()
            self.initialize(config)

    def shutdown(self) -> None:
        """
        Shutdown logging system cleanly.
        """
        with self._logger_lock:
            logging.shutdown()

            root_logger = logging.getLogger()

            for handler in list(root_logger.handlers):
                try:
                    handler.flush()
                    handler.close()
                except Exception:
                    pass

                root_logger.removeHandler(handler)

    # ------------------------------------------------------------------
    # Logger Retrieval
    # ------------------------------------------------------------------

    def get_logger(self, name: str) -> logging.Logger:
        """
        Get application logger.

        Args:
            name:
                Logger name.

        Returns:
            Configured logger.
        """
        with self._logger_lock:
            if name in self._loggers:
                return self._loggers[name]

            logger = logging.getLogger(name)

            logger.setLevel(
                getattr(logging, self._config.log_level.upper())
            )

            logger.propagate = True

            self._loggers[name] = logger

            return logger

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    def _ensure_log_directory(self) -> None:
        """
        Create log directory if needed.
        """
        log_dir = Path(self._config.log_directory)
        log_dir.mkdir(parents=True, exist_ok=True)

    def _create_file_handler(
        self,
    ) -> logging.handlers.RotatingFileHandler:
        """
        Create rotating file handler.

        Returns:
            Configured rotating file handler.
        """
        log_path = (
            Path(self._config.log_directory)
            / self._config.log_filename
        )

        max_bytes = (
            self._config.max_file_size_mb
            * 1024
            * 1024
        )

        return logging.handlers.RotatingFileHandler(
            filename=str(log_path),
            maxBytes=max_bytes,
            backupCount=self._config.backup_count,
            encoding="utf-8",
        )


# ---------------------------------------------------------------------------
# Singleton Manager
# ---------------------------------------------------------------------------


_logger_manager = LoggerManager()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def initialize_logging(
    config: Optional[LoggerConfig] = None,
) -> None:
    """
    Initialize centralized logging.

    Args:
        config:
            Optional logger configuration.
    """
    _logger_manager.initialize(config)


def reload_logging(
    config: LoggerConfig,
) -> None:
    """
    Reload logging configuration.

    Args:
        config:
            New logger configuration.
    """
    _logger_manager.reload(config)


def shutdown_logging() -> None:
    """
    Shutdown logging infrastructure.
    """
    _logger_manager.shutdown()


def get_logger(name: str) -> logging.Logger:
    """
    Retrieve configured logger.

    Args:
        name:
            Logger name.

    Returns:
        Configured logger instance.
    """
    return _logger_manager.get_logger(name)


# ---------------------------------------------------------------------------
# Initialize Default Logging
# ---------------------------------------------------------------------------


try:
    initialize_logging()
except Exception:
    pass


# ---------------------------------------------------------------------------
# Demonstration
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    config = LoggerConfig(
        log_level="DEBUG",
        log_directory="logs",
        log_filename="talentmatch_demo.log",
        max_file_size_mb=5,
        backup_count=3,
        enable_console_logging=True,
        enable_file_logging=True,
    )

    initialize_logging(config)

    app_logger = get_logger("talentmatch.app")
    ranking_logger = get_logger("talentmatch.ranking")

    app_logger.debug("Debug message")
    app_logger.info("Application started")
    app_logger.warning("Warning message")
    app_logger.error("Error message")

    ranking_logger.info("Ranking pipeline initialized")

    print("\n=== Runtime Reconfiguration ===\n")

    new_config = LoggerConfig(
        log_level="INFO",
        log_directory="logs",
        log_filename="reconfigured.log",
        max_file_size_mb=2,
        backup_count=2,
        enable_console_logging=True,
        enable_file_logging=True,
    )

    reload_logging(new_config)

    reloaded_logger = get_logger("talentmatch.reloaded")
    reloaded_logger.info("Logging successfully reconfigured.")

    print(
        "\nLogging demonstration completed.\n"
        f"Log files stored in: "
        f"{os.path.abspath(new_config.log_directory)}"
    )

    shutdown_logging()