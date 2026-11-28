.PHONY: install lint test train train-quick monitor serve docker smoke

install:
	pip install -r requirements-dev.txt

lint:
	ruff check src tests scripts

test:
	PYTHONPATH=src pytest -q --cov=faceverif --cov-report=term-missing

train:            ## LFW real (descarga ~200 MB la primera vez)
	PYTHONPATH=src python -m faceverif.train --params params.yaml

train-quick:      ## datos sintéticos, sin red
	PYTHONPATH=src python -m faceverif.train --params params.yaml --source synthetic

monitor:
	PYTHONPATH=src python -m faceverif.monitor --params params.yaml --model artifacts/models/$$(python -c "import json;print(json.load(open('reports/decision.json'))['model_file'])")

serve:
	PYTHONPATH=src python -m faceverif.serve

docker:
	docker build -t faceverif:local .

smoke:
	python scripts/smoke_test.py --url http://localhost:8080
