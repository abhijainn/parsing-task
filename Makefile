.PHONY: setup pipeline clean

VENV := .venv

# Detect Windows vs Unix-like
ifeq ($(OS),Windows_NT)
    PYTHON := $(VENV)/Scripts/python.exe
    CREATE_VENV := if not exist "$(PYTHON)" py -3.11 -m venv $(VENV)
else
    PYTHON := $(VENV)/bin/python
    CREATE_VENV := [ -x "$(PYTHON)" ] || python -m venv $(VENV)
endif

setup:
	@echo ">>> Creating virtualenv and installing Python dependencies"
	$(CREATE_VENV)
	"$(PYTHON)" -m pip install --upgrade pip
	"$(PYTHON)" -m pip install -r requirements.txt

pipeline:
	@echo ">>> Running Bakersfield parsing pipeline"
	"$(PYTHON)" -m pipeline.run

clean:
	@echo ">>> Removing generated outputs"
	rm -rf outputs/intermediate/* outputs/structured/* outputs/reports/* outputs/assets/*
