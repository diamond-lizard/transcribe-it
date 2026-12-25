#!/usr/bin/env python3
# Purpose: say where the Nano model lives and whether all of it is there.
# Usage: from transcribe_it.assets import MODEL_DIR, require_model
"""Location and completeness of the installed model. Never uses the network."""

from pathlib import Path

from transcribe_it.errors import TranscriptionError

# The project directory, found through the editable install.
ROOT: Path = Path(__file__).resolve().parents[2]

# Where "make model" installs the model.
MODEL_DIR: Path = ROOT / "models" / "nano"

# The one large file, whose checksum is verified when it is downloaded.
WEIGHTS: str = "model.safetensors"

# Every file that Nano needs, relative to the model directory.
MODEL_FILES: tuple[str, ...] = (
    WEIGHTS,
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "alignment_tokenizer/tokenizer.json",
    "alignment_tokenizer/tokenizer_config.json",
)


def _is_own_file(directory: Path, name: str) -> bool:
    """Return whether name is a nonempty file in directory, not a symlink."""
    path = directory / name
    is_direct = path.resolve() == directory.resolve() / name
    return is_direct and path.is_file() and path.stat().st_size > 0


def is_complete(directory: Path) -> bool:
    """Return whether directory holds every model file."""
    return all(_is_own_file(directory, name) for name in MODEL_FILES)


def require_model(directory: Path) -> None:
    """Raise TranscriptionError unless directory holds every model file."""
    if not is_complete(directory):
        raise TranscriptionError("Nano model missing or incomplete; run make model")
