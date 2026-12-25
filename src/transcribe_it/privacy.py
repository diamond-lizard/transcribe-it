#!/usr/bin/env python3
# Purpose: refuse to handle a recording while the network is reachable.
# Usage: from transcribe_it.privacy import require_isolation
"""Check that bin/transcribe-it moved this process to its own network."""

import os
from collections.abc import Mapping
from pathlib import Path

from transcribe_it.errors import TranscriptionError

# Set by bin/transcribe-it to the network namespace that it started in.
PARENT_VARIABLE: str = "TRANSCRIBE_IT_PARENT_NETNS"

# The link that identifies this process's network namespace.
NAMESPACE: Path = Path("/proc/self/ns/net")


def require_isolation(
    environment: Mapping[str, str], namespace: Path = NAMESPACE
) -> None:
    """Raise TranscriptionError unless the network namespace has changed.

    This catches a launch without bin/transcribe-it. It trusts unshare to have
    made the new namespace an empty one.
    """
    parent = environment.get(PARENT_VARIABLE)
    try:
        current = os.readlink(namespace)
    except OSError as error:
        raise TranscriptionError("cannot tell if the network is blocked") from error
    if not parent or parent == current:
        raise TranscriptionError("the network isn't blocked; run bin/transcribe-it")
