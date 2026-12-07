# Thin wrapper over tasks.py (also runnable directly: `python tasks.py <target>`).
ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python
else
PY ?= .venv/bin/python
endif

.PHONY: db-init db-reset db-migrate generate load-synthetic setup-terms features train predict profiles fairness mitigate retention effectiveness sequence simulate-feedback tokens api dashboard lint test

# Extra flags: make generate ARGS="--seed 7 --bias on"; make load-synthetic ARGS="data/synthetic/<run>"
ARGS ?=

db-init:
	$(PY) tasks.py db-init

db-reset:
	$(PY) tasks.py db-reset

db-migrate:
	$(PY) tasks.py db-migrate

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

profiles:
	$(PY) tasks.py profiles $(ARGS)

fairness:
	$(PY) tasks.py fairness $(ARGS)

mitigate:
	$(PY) tasks.py mitigate $(ARGS)

retention:
	$(PY) tasks.py retention $(ARGS)

effectiveness:
	$(PY) tasks.py effectiveness $(ARGS)

sequence:
	$(PY) tasks.py sequence $(ARGS)

simulate-feedback:
	$(PY) tasks.py simulate-feedback $(ARGS)

tokens:
	$(PY) tasks.py tokens $(ARGS)

api:
	$(PY) tasks.py api $(ARGS)

dashboard:
	$(PY) tasks.py dashboard $(ARGS)

lint:
	$(PY) tasks.py lint

test:
	$(PY) tasks.py test
