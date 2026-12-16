# CPU-only image for the API (Track 3 deployment requirement).
# Models are mounted or downloaded at start-up, never baked into git.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml .
COPY configs ./configs
COPY src ./src
RUN pip install --no-deps .

EXPOSE 8000
CMD ["uvicorn", "orgmemory.app.api:app", "--host", "0.0.0.0", "--port", "8000"]
