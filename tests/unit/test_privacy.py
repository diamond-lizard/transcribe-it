#!/usr/bin/env python3
# Purpose: prove that nothing runs unless the network was blocked.
# Usage: make test
"""Compare stand-in network namespace links."""

from pathlib import Path

import pytest

from transcribe_it.errors import TranscriptionError
from transcribe_it.privacy import PARENT_VARIABLE, require_isolation


@pytest.fixture
def namespace(tmp_path: Path) -> Path:
    """Return a link like /proc/self/ns/net."""
    link = tmp_path / "net"
    link.symlink_to("net:[2]")
    return link


def test_changed_namespace_is_accepted(namespace: Path) -> None:
    require_isolation({PARENT_VARIABLE: "net:[1]"}, namespace)


@pytest.mark.parametrize(
    "environment", [{}, {PARENT_VARIABLE: ""}, {PARENT_VARIABLE: "net:[2]"}]
)
def test_missing_or_unchanged_namespace_is_refused(
    environment: dict[str, str], namespace: Path
) -> None:
    with pytest.raises(TranscriptionError, match="run bin/transcribe-it"):
        require_isolation(environment, namespace)


def test_unreadable_namespace_is_refused(tmp_path: Path) -> None:
    with pytest.raises(TranscriptionError, match="cannot tell"):
        require_isolation({PARENT_VARIABLE: "net:[1]"}, tmp_path / "missing")
