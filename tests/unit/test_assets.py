#!/usr/bin/env python3
# Purpose: prove that only a complete, verified model is ever installed.
# Usage: make test
"""Install tiny stand-in models with a fake fetch function."""

import hashlib
from collections.abc import Callable
from pathlib import Path

import pytest

from transcribe_it.assets import MODEL_FILES, WEIGHTS, require_model
from transcribe_it.download import install
from transcribe_it.errors import TranscriptionError

DIGEST = hashlib.sha256(WEIGHTS.encode()).hexdigest()


def fetch_all(directory: Path) -> None:
    """Write every model file, using its own name as its contents."""
    for name in MODEL_FILES:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)


def fetch_without_config(directory: Path) -> None:
    """Write every model file except one."""
    fetch_all(directory)
    (directory / "config.json").unlink()


def fetch_wrong_weights(directory: Path) -> None:
    """Write every model file, with weights that don't match the digest."""
    fetch_all(directory)
    (directory / WEIGHTS).write_text("tampered")


def fetch_interrupted(directory: Path) -> None:
    """Write every model file, then act as if the user pressed Ctrl-C."""
    fetch_all(directory)
    raise KeyboardInterrupt


def fetch_unexpectedly(directory: Path) -> None:
    """Fail the test, because nothing should be fetched."""
    pytest.fail(f"fetched into {directory}")


def test_installed_model_is_usable_and_not_fetched_again(tmp_path: Path) -> None:
    model = tmp_path / "models" / "nano"
    install(model, fetch_all, DIGEST)
    require_model(model)
    install(model, fetch_unexpectedly, DIGEST)


@pytest.mark.parametrize("fetch", [fetch_without_config, fetch_wrong_weights])
def test_bad_download_leaves_nothing_behind(
    tmp_path: Path, fetch: Callable[[Path], None]
) -> None:
    with pytest.raises(TranscriptionError, match="failed verification"):
        install(tmp_path / "nano", fetch, DIGEST)
    assert list(tmp_path.iterdir()) == []


def test_interrupted_download_leaves_nothing_behind(tmp_path: Path) -> None:
    with pytest.raises(KeyboardInterrupt):
        install(tmp_path / "nano", fetch_interrupted, DIGEST)
    assert list(tmp_path.iterdir()) == []


def test_unrecognized_directory_is_left_alone(tmp_path: Path) -> None:
    (tmp_path / "notes").write_text("mine")
    with pytest.raises(TranscriptionError, match="move it aside"):
        install(tmp_path, fetch_unexpectedly, DIGEST)
    assert (tmp_path / "notes").read_text() == "mine"


def test_missing_model_names_the_remedy(tmp_path: Path) -> None:
    with pytest.raises(TranscriptionError, match="run make model"):
        require_model(tmp_path)


def test_model_file_linked_from_elsewhere_is_rejected(tmp_path: Path) -> None:
    model = tmp_path / "nano"
    fetch_all(model)
    (model / WEIGHTS).rename(tmp_path / "elsewhere")
    (model / WEIGHTS).symlink_to(tmp_path / "elsewhere")
    with pytest.raises(TranscriptionError):
        require_model(model)
