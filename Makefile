.PHONY: install test run benchmark serve docker-build docker-run

PYTHON ?= python

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest

run:
	$(PYTHON) -m src.cli run

benchmark:
	$(PYTHON) -m src.cli benchmark --sizes 1000 10000 50000

serve:
	$(PYTHON) -m uvicorn src.api:app --host 0.0.0.0 --port 8000

docker-build:
	docker build -t yubi-bond-pricer:1.0.0 .

docker-run: docker-build
	docker run --rm yubi-bond-pricer:1.0.0
