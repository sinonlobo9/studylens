FROM python:3.11-slim
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[embeddings,app,api]"
COPY app ./app
COPY data/kb ./data/kb
EXPOSE 8501 8000
# Streamlit UI by default; for the API: docker run -p 8000:8000 studylens uvicorn studylens.api:app --host 0.0.0.0
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0"]
