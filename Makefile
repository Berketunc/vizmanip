PYTHON ?= python3.12
VENV := .venv
BIN := $(VENV)/bin
RUN := $(BIN)/python -I

.PHONY: help setup check doctor render

help:
	@printf '%s\n' 'make setup  - create the Python environment and install locked dependencies' 'make check  - lint, format check, dependency check, and environment diagnostics' 'make doctor - run environment diagnostics' 'make render - verify EGL rendering and save outputs/setup-render.png'

$(BIN)/python:
	$(PYTHON) -I -m venv $(VENV)

setup: $(BIN)/python
	$(RUN) -m pip install -r requirements.lock
	$(RUN) -m pip install --no-build-isolation --no-deps -e '.[dev]'

check:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .
	$(RUN) -m pip check
	$(RUN) -m vizmanip doctor

doctor:
	$(RUN) -m vizmanip doctor

render:
	MUJOCO_GL=egl $(RUN) -m vizmanip doctor --render outputs/setup-render.png
