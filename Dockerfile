FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir --default-timeout=1000 --retries=10 torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.docker.txt .
RUN pip install --no-cache-dir -r requirements.docker.txt

COPY src/ ./src/
COPY data/policies.json ./data/policies.json

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]