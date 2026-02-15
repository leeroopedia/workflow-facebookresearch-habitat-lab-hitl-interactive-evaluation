#!/usr/bin/env python3
"""
Export recorded session data to various formats.

Reads raw step-recorder output (JSON gzip) and converts it to a
summary CSV, re-compressed JSON, or uploads to S3.

Usage:
    python scripts/export_session.py --input output/session.json.gz --format csv
    python scripts/export_session.py --input output/session.json.gz --upload-s3
    python scripts/export_session.py --help
"""

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.recording.serialize_utils import load_json_gzip, save_as_json_gzip
from src.recording.s3_upload import generate_session_id, make_s3_filename, upload_file_to_s3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def export_to_csv(data: dict, output_path: Path) -> None:
    """Export step-level data to a flat CSV.

    Args:
        data: Loaded session data dict.
        output_path: Destination CSV file path.
    """
    steps = data.get("steps", [])
    if not steps:
        logger.warning("No steps found in session data.")
        return

    # Collect all keys across steps
    all_keys = set()
    for step in steps:
        all_keys.update(step.keys())
    all_keys = sorted(all_keys)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=all_keys, extrasaction="ignore")
        writer.writeheader()
        for step in steps:
            flat = {}
            for k, v in step.items():
                flat[k] = json.dumps(v) if isinstance(v, (dict, list)) else v
            writer.writerow(flat)

    logger.info("Exported %d steps to %s", len(steps), output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to a recorded session file (.json.gz).",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["csv", "json"],
        default="csv",
        help="Output format (default: csv).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path. Auto-generated if omitted.",
    )
    parser.add_argument(
        "--upload-s3",
        action="store_true",
        help="Upload the input file to S3 instead of converting.",
    )
    parser.add_argument(
        "--s3-folder",
        type=str,
        default="hitl_sessions",
        help="S3 folder/prefix for upload.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        sys.exit(1)

    if args.upload_s3:
        session_id = generate_session_id(episode_indices=[0])
        s3_name = make_s3_filename(session_id)
        result = upload_file_to_s3(
            local_file=str(input_path),
            file_name=s3_name,
            s3_folder=args.s3_folder,
        )
        if result:
            logger.info("Uploaded to: %s", result)
        else:
            logger.error("Upload failed.")
            sys.exit(1)
        return

    logger.info("Loading session data from: %s", input_path)
    data = load_json_gzip(input_path)

    output_path = Path(args.output) if args.output else input_path.with_suffix(f".{args.format}")

    if args.format == "csv":
        export_to_csv(data, output_path)
    elif args.format == "json":
        save_as_json_gzip(data, output_path.with_suffix(".json.gz"))

    logger.info("Export complete: %s", output_path)


if __name__ == "__main__":
    main()
