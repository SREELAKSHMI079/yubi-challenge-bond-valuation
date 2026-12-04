PY := .venv/bin/python
export PYTHONPATH := src

.PHONY: run test benchmark docker clean

.venv/.ok: requirements.txt
	python3 -m venv .venv
	$(PY) -m pip install -q -r requirements.txt
	touch $@

run: test
	$(PY) -m illiquid.cli demo

test: .venv/.ok
	$(PY) -m pytest -q

benchmark: .venv/.ok
	$(PY) -m illiquid.cli benchmark

docker:
	docker build -t illiquid . && docker run --rm illiquid

clean:
	rm -rf .venv out .pytest_cache
