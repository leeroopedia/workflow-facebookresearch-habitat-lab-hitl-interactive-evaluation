"""
S3 upload utilities for persisting session data to cloud storage.

Provides helpers for uploading recorded session files to an AWS S3
bucket.  Requires ``boto3`` and valid AWS credentials.

Mirrors ``examples/hitl/rearrange_v2/s3_upload.py``.
"""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def upload_file_to_s3(
    local_file: str,
    file_name: str,
    s3_folder: str,
    bucket: Optional[str] = None,
) -> Optional[str]:
    """Upload a local file to S3.

    Args:
        local_file: Path to the file on disk.
        file_name: Object key name (filename in S3).
        s3_folder: S3 prefix / folder.
        bucket: S3 bucket name.  Falls back to the ``S3_BUCKET``
            environment variable.

    Returns:
        The S3 URI (``s3://bucket/folder/name``) on success, or
        ``None`` on failure.
    """
    bucket = bucket or os.environ.get("S3_BUCKET", "")
    if not bucket:
        logger.error("No S3 bucket specified. Set S3_BUCKET env var or pass bucket=.")
        return None

    try:
        import boto3

        s3_client = boto3.client("s3")
        s3_key = f"{s3_folder}/{file_name}" if s3_folder else file_name

        logger.info("Uploading %s -> s3://%s/%s", local_file, bucket, s3_key)
        s3_client.upload_file(local_file, bucket, s3_key)

        s3_uri = f"s3://{bucket}/{s3_key}"
        logger.info("Upload complete: %s", s3_uri)
        return s3_uri

    except ImportError:
        logger.error("boto3 is not installed. Run: pip install boto3")
        return None
    except Exception as exc:
        logger.error("S3 upload failed: %s", exc)
        return None


def generate_session_id(
    episode_indices: list,
    num_users: int = 1,
) -> str:
    """Generate a unique session identifier.

    Combines episode info, user count, and a timestamp.

    Args:
        episode_indices: Episode indices in this session.
        num_users: Number of participating users.

    Returns:
        A human-readable session ID string.
    """
    ts = int(time.time())
    ep_str = "-".join(str(e) for e in episode_indices[:5])
    return f"session_{num_users}u_{ep_str}_{ts}"


def make_s3_filename(name: str, extension: str = ".json.gz") -> str:
    """Sanitize a name for use as an S3 object key.

    Args:
        name: Raw name string.
        extension: File extension to append.

    Returns:
        Sanitized filename string.
    """
    safe = re.sub(r"[^a-zA-Z0-9_\-]", "_", name)
    return f"{safe}{extension}"
