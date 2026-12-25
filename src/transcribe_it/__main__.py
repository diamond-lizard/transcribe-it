#!/usr/bin/env python3
# Purpose: run the command and turn its outcome into an exit status.
# Usage: bin/transcribe-it, which runs this with the network blocked
"""Entry point. Exits with 2 for usage errors and 1 for other failures."""

import sys
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import click

from transcribe_it.main import main

if TYPE_CHECKING:
    from transcribe_it.request import Request


def run(
    arguments: Sequence[str] | None = None,
    runner: "Callable[[Request], None] | None" = None,
) -> int:
    """Run the command and return its exit status.

    arguments default to those of this process, and runner to the real program.
    An interruption is silent.
    """
    try:
        status: int | None = main.main(
            arguments, prog_name="transcribe-it", standalone_mode=False, obj=runner
        )
    except click.ClickException as error:
        error.show()
        return error.exit_code
    except (click.Abort, KeyboardInterrupt):
        return 1
    return status or 0


if __name__ == "__main__":
    sys.exit(run())
