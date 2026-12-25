
FROM python:3.11-slim

WORKDIR /app

# Install Linux system dependencies for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libxcb1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application and model
COPY app/ ./app/
COPY models/best.pt ./models/best.pt

# Create application directories
RUN mkdir -p data/input data/output

ENV DOCKER_ENV=true

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
