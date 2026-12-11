PYTHON ?= python3.12
VENV := .venv
BIN := $(VENV)/bin
RUN := $(BIN)/python -I

.PHONY: help setup check test doctor render

help:
	@printf '%s\n' 'make setup  - create the Python environment and install locked dependencies' 'make check  - lint, tests, dependency check, and environment diagnostics' 'make test   - run calibration regression tests' 'make doctor - run environment diagnostics' 'make render - verify EGL rendering and save outputs/setup-render.png' 'Calibration commands: .venv/bin/python -I -m vizmanip calibration --help'

$(BIN)/python:
	$(PYTHON) -I -m venv $(VENV)

setup: $(BIN)/python
	$(RUN) -m pip install -r requirements.lock
	$(RUN) -m pip install --no-build-isolation --no-deps -e '.[dev]'

check:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .
	$(MAKE) test
	$(RUN) -m pip check
	$(RUN) -m vizmanip doctor

doctor:
	$(RUN) -m vizmanip doctor

test:
	$(RUN) -m unittest discover -s tests -v

render:
	MUJOCO_GL=egl $(RUN) -m vizmanip doctor --render outputs/setup-render.png
