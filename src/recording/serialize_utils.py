"""
Serialization utilities for saving and loading recorded data.

Supports compressed JSON and pickle formats.  Includes a type-conversion
helper that makes numpy arrays and other non-JSON-native types
serializable.

Mirrors ``habitat-hitl/habitat_hitl/core/serialize_utils.py``.
"""

from __future__ import annotations

import gzip
import json
import logging
import pickle
from pathlib import Path
from typing import Any, Union

import numpy as np

logger = logging.getLogger(__name__)


def convert_to_json_friendly(obj: Any) -> Any:
    """Recursively convert an object to JSON-serializable form.

    Handles ``numpy`` arrays and scalars, ``dict``, ``list``, ``tuple``,
    and falls back to ``str()`` for unknown types.

    Args:
        obj: Object to convert.

    Returns:
        A JSON-serializable equivalent.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): convert_to_json_friendly(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [convert_to_json_friendly(item) for item in obj]
    if isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    # Fallback
    return str(obj)


def save_as_json_gzip(obj: Any, filepath: Union[str, Path]) -> None:
    """Save *obj* as a gzip-compressed JSON file.

    Args:
        obj: Object to serialize (must be JSON-friendly or will be
            converted via :func:`convert_to_json_friendly`).
        filepath: Destination path (typically ending in ``.json.gz``).
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    friendly = convert_to_json_friendly(obj)
    data = json.dumps(friendly, indent=2).encode("utf-8")

    with gzip.open(filepath, "wb") as fh:
        fh.write(data)

    logger.info("Saved JSON gzip: %s (%.1f KB)", filepath, len(data) / 1024)


def load_json_gzip(filepath: Union[str, Path]) -> Any:
    """Load a gzip-compressed JSON file.

    Args:
        filepath: Path to the ``.json.gz`` file.

    Returns:
        Parsed JSON object.
    """
    filepath = Path(filepath)
    with gzip.open(filepath, "rb") as fh:
        data = fh.read()
    return json.loads(data.decode("utf-8"))


def save_as_pickle_gzip(obj: Any, filepath: Union[str, Path]) -> None:
    """Save *obj* as a gzip-compressed pickle file.

    Args:
        obj: Object to serialize.
        filepath: Destination path (typically ending in ``.pkl.gz``).
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(filepath, "wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info("Saved pickle gzip: %s", filepath)


def load_pickle_gzip(filepath: Union[str, Path]) -> Any:
    """Load a gzip-compressed pickle file.

    Args:
        filepath: Path to the ``.pkl.gz`` file.

    Returns:
        Deserialized Python object.
    """
    filepath = Path(filepath)
    with gzip.open(filepath, "rb") as fh:
        return pickle.load(fh)
