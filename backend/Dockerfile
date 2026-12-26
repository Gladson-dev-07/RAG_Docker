# 1. Base image: slim Debian + Python 3.12 (same version as your venv)
FROM python:3.12-slim

# 2. Python/pip settings for containers
#    - no .pyc files, logs appear immediately, no pip cache (smaller image)
#    - DATA_DIR tells config.py where to store uploads + ChromaDB
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATA_DIR=/data

# 3. All following commands run inside /app
WORKDIR /app

# 4. Install dependencies FIRST (this layer is cached until requirements.txt changes)
COPY requirements.txt .
RUN pip install -r requirements.txt

# 5. Then copy the code (changes often, so it goes last)
COPY app ./app

# 6. Security: don't run as root. Create a user that owns /data
RUN useradd --create-home appuser && mkdir -p /data && chown appuser /data
USER appuser

# 7. Document the port, then define how the container starts
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]