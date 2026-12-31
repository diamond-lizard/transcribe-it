#!/usr/bin/env python3
# Purpose: define the transcribe-it command line.
# Usage: transcribe-it RECORDING --output FILE
"""Options and help. Imports only click, so that --help is immediate."""

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

import click

if TYPE_CHECKING:
    from transcribe_it.request import DeviceChoice, Mode, Request

# "auto", then every language that Nano supports.
LANGUAGES: list[str] = "auto ar de el en es fr it ja ko nl pl pt vi zh".split()


@click.command(name="transcribe-it")
@click.argument("recording")
@click.option(
    "--output",
    metavar="FILE",
    multiple=True,
    required=True,
    help="Where to write the transcript: a .txt, .srt or .json file.",
)
@click.option("--model", type=click.Choice(["nano"]), default="nano", show_default=True)
@click.option(
    "--language",
    type=click.Choice(LANGUAGES),
    default="auto",
    show_default=True,
    help="The language that is spoken.",
)
@click.option(
    "--mode",
    type=click.Choice(["verbatim", "clean"]),
    default="verbatim",
    show_default=True,
    help="Keep fillers and repetitions, or leave them out.",
)
@click.option(
    "--device",
    type=click.Choice(["auto", "cuda", "cpu"]),
    default="auto",
    show_default=True,
    help="Use the GPU (cuda) or the CPU. The default is the GPU if there is one.",
)
@click.option("--force", is_flag=True, help="Replace FILE if it already exists.")
@click.option(
    "--skip-damaged",
    is_flag=True,
    help="Leave out parts of RECORDING that can't be decoded, instead of failing.",
)
@click.pass_obj
def main(
    runner: "Callable[[Request], None] | None",
    recording: str,
    output: tuple[str, ...],
    model: Literal["nano"],
    language: str,
    mode: "Mode",
    device: "DeviceChoice",
    force: bool,
    skip_damaged: bool,
) -> None:
    """Transcribe RECORDING, a local audio or video file, without the network.

    FILE is written only once the whole transcript is finished. If any part of
    it is cut off, or a word can't be timed for an .srt or .json file, the
    command fails and leaves an existing FILE as it was. With --skip-damaged,
    the transcript may lack the damaged parts of RECORDING.

    Other programs can still read both files, so keep them out of folders that
    are synchronized or shared.
    """
    from transcribe_it.errors import InvalidRequest, TranscriptionError
    from transcribe_it.request import build_request

    if len(output) != 1:
        raise click.UsageError("--output must be given exactly once")
    try:
        request = build_request(
            recording,
            output[0],
            model=model,
            language=language,
            mode=mode,
            device=device,
            force=force,
            skip_damaged=skip_damaged,
        )
        if runner is None:
            from transcribe_it.app import run_request

            runner = run_request
        runner(request)
    except InvalidRequest as error:
        raise click.UsageError(str(error)) from error
    except TranscriptionError as error:
        raise click.ClickException(str(error)) from error
    except KeyboardInterrupt:
        # Click would print a blank line if this reached it.
        raise click.exceptions.Exit(1) from None
