.PHONY: all setup data evaluate characterize robustness plots drift test app clean

PYTHON ?= python

all: data evaluate characterize robustness drift plots test

setup:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) data/download_data.py
	$(PYTHON) data/prepare_splits.py

evaluate:
	$(PYTHON) -u src/evaluate.py --stage all

characterize:
	$(PYTHON) -u src/characterize.py

robustness:
	$(PYTHON) -u src/robustness.py

drift:
	$(PYTHON) -u src/drift.py --retrain

plots:
	$(PYTHON) -u src/plots.py

test:
	$(PYTHON) -m pytest -c pytest.ini tests/ -v

app:
	$(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port 8000

clean:
	rm -rf .pytest_cache __pycache__ src/__pycache__ app/__pycache__ tests/__pycache__
