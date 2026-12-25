#!/usr/bin/env python3
# Purpose: decide whether the output file may be written, without writing it.
# Usage: from transcribe_it.destination import check_output
"""Checks that protect existing files, and private temporary files."""

import errno
import os
import stat
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from transcribe_it.errors import TranscriptionError
from transcribe_it.request import Request

# How filesystems without hard links refuse one. EPERM is what FAT returns.
NO_LINKS: frozenset[int] = frozenset({errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS})


def write_error(error: OSError) -> TranscriptionError:
    """Return error as a failure to report to the user."""
    return TranscriptionError(f"cannot write the output: {error.strerror}")


def check_destination(request: Request) -> None:
    """Raise unless the output is absent or may be replaced."""
    try:
        existing = request.output.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(existing.st_mode):
        raise TranscriptionError("the output exists and is not a regular file")
    if os.path.samestat(existing, request.recording.stat()):
        raise TranscriptionError("the output is the recording itself")
    if not request.force:
        raise TranscriptionError("the output already exists; use --force to replace it")


@contextmanager
def private_sibling(output: Path) -> Iterator[Path]:
    """Yield an empty file beside output that only the user can read.

    It is deleted afterwards unless it was renamed.
    """
    descriptor, name = tempfile.mkstemp(prefix=".transcribe-it-", dir=output.parent)
    path = Path(name)
    try:
        os.close(descriptor)
        yield path
    finally:
        path.unlink(missing_ok=True)


def _probe_link(temporary: Path, link: Callable[[Path, Path], None]) -> None:
    """Raise unless a file here can be given a second name."""
    probe = temporary.with_name(f"{temporary.name}.link")
    try:
        link(temporary, probe)
    except OSError as error:
        if error.errno not in NO_LINKS:
            raise
        raise TranscriptionError(
            "this filesystem can't guarantee that no existing file is replaced; "
            "use --force to allow replacing one"
        ) from error
    finally:
        probe.unlink(missing_ok=True)


def check_output(
    request: Request, *, link: Callable[[Path, Path], None] = os.link
) -> None:
    """Raise TranscriptionError now if publishing would certainly fail later."""
    try:
        check_destination(request)
        with private_sibling(request.output) as temporary:
            if not request.force:
                _probe_link(temporary, link)
    except OSError as error:
        raise write_error(error) from error
