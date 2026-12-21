.PHONY: install test lint app api ingest eval-retrieval eval-faithfulness docker

install:
	pip install -e ".[embeddings,app,api,dev]"

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

app:
	streamlit run app/streamlit_app.py

api:
	uvicorn studylens.api:app --reload

ingest:
	python scripts/ingest.py data/kb/*.md

eval-retrieval:
	python -m studylens.eval.retrieval_eval --methods bm25 dense hybrid

eval-faithfulness:
	python -m studylens.eval.faithfulness

docker:
	docker build -t studylens . && docker run -p 8501:8501 --env-file .env studylens
