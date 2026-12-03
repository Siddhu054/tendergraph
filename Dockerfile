FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[parsing,models]"
EXPOSE 8000
CMD ["uvicorn", "tendergraph.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
