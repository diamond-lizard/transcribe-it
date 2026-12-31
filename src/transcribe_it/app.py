#!/usr/bin/env python3
# Purpose: connect the workflow to ffmpeg, Nano and the filesystem.
# Usage: from transcribe_it.app import run_request
"""The only place where the real parts of the program are put together."""

import os
import sys

from transcribe_it.destination import check_output
from transcribe_it.privacy import require_isolation
from transcribe_it.request import Request


def notify(message: str) -> None:
    """Print a progress message on stderr."""
    print(message, file=sys.stderr, flush=True)


def run_request(request: Request) -> None:
    """Carry out request, or raise TranscriptionError and write no output."""
    require_isolation(os.environ)
    check_output(request)
    # Slower to import, so refuse unsafe requests first.
    from transcribe_it.assets import MODEL_DIR
    from transcribe_it.audio import open_audio
    from transcribe_it.nano import load_nano
    from transcribe_it.publish import publish
    from transcribe_it.workflow import transcribe

    transcribe(
        request,
        open_audio=lambda recording: open_audio(
            recording, skip_damaged=request.skip_damaged
        ),
        load=lambda job: load_nano(job, MODEL_DIR, notify),
        publish=publish,
        notify=notify,
    )
