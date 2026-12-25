#!/usr/bin/env python3
# Purpose: write the output file completely or not at all.
# Usage: from transcribe_it.publish import publish
"""A private temporary file that becomes the output in a single step."""

import os
from collections.abc import Sequence

from transcribe_it.destination import check_destination, private_sibling, write_error
from transcribe_it.render import render
from transcribe_it.request import Request
from transcribe_it.result import Segment


def publish(request: Request, segments: Sequence[Segment]) -> None:
    """Write the transcript to the output, which is never left half-written.

    Without force, a file that appeared in the meantime is kept and
    TranscriptionError is raised.
    """
    try:
        with private_sibling(request.output) as temporary:
            with temporary.open("w", encoding="utf-8") as stream:
                stream.write(render(segments, request.suffix, request.language))
                stream.flush()
                os.fsync(stream.fileno())
            check_destination(request)
            if request.force:
                os.replace(temporary, request.output)
            else:
                os.link(temporary, request.output)
    except OSError as error:
        raise write_error(error) from error
