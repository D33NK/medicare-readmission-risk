.PHONY: install schema bigquery demo train dashboard test

install:
	pip install -r requirements.txt && pip install -e .

schema:          ## check column names in the BigQuery copy of SynPUF
	python -m medrisk.pipeline schema

bigquery:        ## build every table in BigQuery and download to data/
	python -m medrisk.pipeline all

demo:            ## offline fake data with the same schema (smoke test only)
	python -m medrisk.demo_data

train:
	python -m medrisk.train

dashboard:
	streamlit run dashboard/app.py

test:
	pytest -q
