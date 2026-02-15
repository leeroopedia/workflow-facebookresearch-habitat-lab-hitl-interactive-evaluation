#!/usr/bin/env python3
"""
Validate a HITL configuration file without running a session.

Loads and validates the config, printing any errors found.  Useful for
CI or pre-flight checks.

Usage:
    python scripts/validate_config.py --config config/rearrange_example.yaml
    python scripts/validate_config.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.core.config_loader import load_hitl_config, validate_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML config file to validate.",
    )
    args = parser.parse_args()

    try:
        config = load_hitl_config(args.config)
        validate_config(config)
        print(f"Config '{args.config}' is valid.")
    except Exception as exc:
        print(f"Config validation FAILED: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
