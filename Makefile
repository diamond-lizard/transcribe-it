# Development tasks. Run these on the machine that owns .venv.
# Every task except help is logged in scratch/test-logs/.

.DEFAULT_GOAL := help
.PHONY: help setup lock ruff ruff-fix mypy test model test-gpu

help:
	@echo "make setup     install the locked dependencies into the existing .venv"
	@echo "make lock      update uv.lock after changing pyproject.toml"
	@echo "make ruff      check style and formatting"
	@echo "make ruff-fix  fix style and formatting"
	@echo "make mypy      check types"
	@echo "make test      run ruff, then mypy, then the unit tests"
	@echo "make model     download the Nano model (about 0.9 GB) into models/"
	@echo "make test-gpu  transcribe a public sample with the real model"

setup lock ruff ruff-fix mypy test model test-gpu:
	@tools/checks.sh $@
