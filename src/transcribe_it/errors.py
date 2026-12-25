#!/usr/bin/env python3
# Purpose: the one exception type for failures the user can act on.
# Usage: from transcribe_it.errors import TranscriptionError
"""Expected operational failures."""


class TranscriptionError(Exception):
    """A failure to report to the user without a traceback.

    The message names the stage that failed and what to do about it. It must
    never contain transcript text, audio data or a library's raw error.
    """


class InvalidRequest(TranscriptionError):
    """A mistake in the command itself, reported as a usage error."""
