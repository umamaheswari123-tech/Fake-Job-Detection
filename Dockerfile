# Build:  docker build -t job-offer-scam-checker .
# Train first on your machine (python -m fakejob train ...) so models/model.joblib exists, then:
#   docker run -p 8000:8000 -v "%cd%/models:/app/models" job-offer-scam-checker
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && python -m nltk.downloader stopwords wordnet
COPY . .
ENV FJD_DB_PATH=/app/data/predictions.db
EXPOSE 8000
# waitress = production WSGI server that also works on Windows
CMD ["python", "-m", "fakejob", "api", "--host", "0.0.0.0", "--port", "8000"]
