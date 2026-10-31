# Thin wrapper over tasks.py (also runnable directly: `python tasks.py <target>`).
ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python
else
PY ?= .venv/bin/python
endif

.PHONY: db-init db-reset generate load-synthetic setup-terms features train predict lint test

# Extra flags: make generate ARGS="--seed 7 --bias on"; make load-synthetic ARGS="data/synthetic/<run>"
ARGS ?=

db-init:
	$(PY) tasks.py db-init

db-reset:
	$(PY) tasks.py db-reset

generate:
	$(PY) tasks.py generate $(ARGS)

load-synthetic:
	$(PY) tasks.py load-synthetic $(ARGS)

setup-terms:
	$(PY) tasks.py setup-terms

features:
	$(PY) tasks.py features $(ARGS)

train:
	$(PY) tasks.py train $(ARGS)

predict:
	$(PY) tasks.py predict $(ARGS)

lint:
	$(PY) tasks.py lint

test:
	$(PY) tasks.py test
