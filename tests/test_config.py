"""Tests for configuration loading and validation."""

import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.core.config_loader import load_hitl_config, validate_config


def test_load_defaults(tmp_path: Path) -> None:
    """Loading a minimal config that includes defaults produces valid output."""
    defaults = tmp_path / "hitl_defaults.yaml"
    defaults.write_text(
        "habitat_hitl:\n  window:\n    width: 1280\n    height: 720\n  target_sps: 30\n"
    )
    app_cfg = tmp_path / "app.yaml"
    app_cfg.write_text("habitat_hitl:\n  window:\n    title: Test\n")

    config = load_hitl_config(str(app_cfg))
    assert config.habitat_hitl.window.width == 1280
    assert config.habitat_hitl.window.title == "Test"


def test_validate_config_missing_section() -> None:
    """Validation fails when habitat_hitl section is missing."""
    config = OmegaConf.create({"other": True})
    with pytest.raises(ValueError, match="missing"):
        validate_config(config)


def test_validate_config_bad_window() -> None:
    """Validation fails for non-positive window dimensions."""
    config = OmegaConf.create(
        {"habitat_hitl": {"window": {"width": 0, "height": 720}, "target_sps": 30}}
    )
    with pytest.raises(ValueError, match="positive"):
        validate_config(config)
