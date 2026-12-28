PY := .venv/bin/python
.PHONY: reproduce setup test data dev final topics report dashboard
.NOTPARALLEL:

reproduce: setup test data dev final topics report  ## everything, from download to result files

setup:
	python3 -m venv .venv
	$(PY) -m pip install -q -r requirements.txt
	$(PY) -m pip install -q --no-deps -e .
	./setup_llm.sh

test:
	$(PY) -m pytest -q

data:
	$(PY) -m complaints_insight.download
	$(PY) -m complaints_insight.prepare
	$(PY) -m complaints_insight.embed

dev:  ## settings chosen on validation months only
	$(PY) -m complaints_insight.classify dev
	$(PY) -m complaints_insight.llm dev

final:  ## final evaluation on test months
	$(PY) -m complaints_insight.llm test
	$(PY) -m complaints_insight.classify test
	$(PY) -m complaints_insight.extract llm
	$(PY) -m complaints_insight.extract evaluate

topics:
	$(PY) -m complaints_insight.topics fit
	$(PY) -m complaints_insight.topics trends

report:  ## dashboard findings and README tables, from result files
	$(PY) -m complaints_insight.report

dashboard:
	$(PY) -m streamlit run dashboard/app.py
