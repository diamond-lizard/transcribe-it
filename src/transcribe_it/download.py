#!/usr/bin/env python3
# Purpose: download and verify the Nano model. The only code that goes online.
# Usage: make model
"""One-time model installation, kept apart from transcription."""

import hashlib
import os
import shutil
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from huggingface_hub import snapshot_download

from transcribe_it.assets import MODEL_DIR, MODEL_FILES, WEIGHTS, is_complete
from transcribe_it.errors import TranscriptionError

# The exact published model that was tested.
REPOSITORY: str = "CohereLabs/cohere-transcribe-2.0-nano"
REVISION: str = "d99838e261282b5198596c33d7a106ca66230ff0"

# SHA-256 of the weights at that revision.
WEIGHTS_DIGEST: str = "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14"


def fetch_nano(directory: Path) -> None:
    """Download the model files into directory, without any credentials."""
    snapshot_download(
        repo_id=REPOSITORY,
        revision=REVISION,
        token=False,
        local_dir=directory,
        allow_patterns=list(MODEL_FILES),
    )


def is_verified(directory: Path, digest: str) -> bool:
    """Return whether the model is complete and its weights match digest."""
    if not is_complete(directory):
        return False
    with (directory / WEIGHTS).open("rb") as weights:
        return hashlib.file_digest(weights, "sha256").hexdigest() == digest


def install(directory: Path, fetch: Callable[[Path], None], digest: str) -> None:
    """Make directory a verified model, calling fetch only if it is absent.

    The files are fetched into a temporary sibling that is renamed once it is
    verified, so directory never holds a partial model. Raises
    TranscriptionError if directory holds something else or the check fails.
    """
    if is_verified(directory, digest):
        return
    if os.path.lexists(directory):
        raise TranscriptionError(f"{directory} is not a valid model; move it aside")
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".nano-", dir=directory.parent))
    try:
        fetch(staging)
        if not is_verified(staging, digest):
            raise TranscriptionError("the downloaded model failed verification")
        staging.rename(directory)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main() -> int:
    """Install Nano, report the outcome on stderr and return an exit status."""
    try:
        install(MODEL_DIR, fetch_nano, WEIGHTS_DIGEST)
    except TranscriptionError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 1
    print(f"Nano is verified and ready in {MODEL_DIR}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
