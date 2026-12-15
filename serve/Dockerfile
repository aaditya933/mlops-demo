FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# The pipeline puts the approved model (and its info + drift report) next to app.py
COPY . .

EXPOSE 8000
# Render tells the app which port to use through $PORT (8000 when run locally)
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
