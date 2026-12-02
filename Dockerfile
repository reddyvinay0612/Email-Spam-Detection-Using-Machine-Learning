FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download NLTK stopwords for offline container inference
RUN python -c "import nltk; nltk.download('stopwords', quiet=True)"

COPY src/ ./src/
COPY app/ ./app/
COPY results/models/ ./results/models/
COPY results/tables/ ./results/tables/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
