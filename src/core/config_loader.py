"""
Configuration loading and composition using Hydra / OmegaConf.

Composes a complete HITL application config by merging framework defaults
with application-specific overrides, following the Habitat-HITL pattern
where ``hitl_defaults.yaml`` provides base parameters and application YAMLs
extend them.

Usage::

    from src.core.config_loader import load_hitl_config

    config = load_hitl_config("config/rearrange_example.yaml")
    print(config.habitat_hitl.window.width)  # 1280
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from omegaconf import DictConfig, OmegaConf

logger = logging.getLogger(__name__)


def load_hitl_config(
    config_path: str,
    overrides: Optional[List[str]] = None,
) -> DictConfig:
    """Load and compose a HITL application configuration.

    Loads the YAML at *config_path*, merges it on top of the framework
    defaults (``config/hitl_defaults.yaml``), then applies any CLI-style
    overrides.

    Args:
        config_path: Path to the application YAML config file.
        overrides: Optional list of dotlist overrides
            (e.g. ``["habitat_hitl.window.width=1920"]``).

    Returns:
        Fully composed ``DictConfig`` ready for use by the driver.

    Raises:
        FileNotFoundError: If *config_path* does not exist.
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # Locate the defaults file relative to the config directory
    defaults_path = config_file.parent / "hitl_defaults.yaml"
    if not defaults_path.exists():
        # Fall back to the project-level config directory
        defaults_path = Path("config") / "hitl_defaults.yaml"

    # Load base defaults
    if defaults_path.exists():
        base_config = OmegaConf.load(str(defaults_path))
        logger.info("Loaded base defaults from %s", defaults_path)
    else:
        base_config = OmegaConf.create({})
        logger.warning("No hitl_defaults.yaml found; using empty base config")

    # Load application config
    app_config = OmegaConf.load(str(config_file))
    logger.info("Loaded application config from %s", config_path)

    # Merge: app overrides base
    merged = OmegaConf.merge(base_config, app_config)

    # Apply CLI overrides
    if overrides:
        override_conf = OmegaConf.from_dotlist(overrides)
        merged = OmegaConf.merge(merged, override_conf)
        logger.info("Applied %d CLI overrides", len(overrides))

    return merged


def get_hitl_section(config: DictConfig) -> DictConfig:
    """Extract the ``habitat_hitl`` section from a full config.

    Args:
        config: Full application config.

    Returns:
        The ``habitat_hitl`` sub-config.
    """
    return config.get("habitat_hitl", OmegaConf.create({}))


def validate_config(config: DictConfig) -> None:
    """Run basic validation on a HITL config.

    Checks that required fields exist and have sensible values.

    Args:
        config: Full application config to validate.

    Raises:
        ValueError: If the config is missing required fields or has
            invalid values.
    """
    hitl = get_hitl_section(config)

    if not hitl:
        raise ValueError("Config is missing the 'habitat_hitl' section.")

    window = hitl.get("window", {})
    if window.get("width", 0) <= 0 or window.get("height", 0) <= 0:
        raise ValueError("Window width and height must be positive integers.")

    target_sps = hitl.get("target_sps", 0)
    if target_sps <= 0:
        raise ValueError("target_sps must be a positive number.")

    networking = hitl.get("networking", {})
    if networking.get("enable", False):
        port = networking.get("port", 0)
        if not (1024 <= port <= 65535):
            raise ValueError(
                f"Networking port must be between 1024 and 65535, got {port}."
            )

    logger.info("Config validation passed.")
