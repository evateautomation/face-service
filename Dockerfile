FROM python:3.10-slim

# Install OS packages required for dlib and face_recognition
RUN apt-get update && apt-get install -y \
    build-essential cmake \
    libopenblas-dev liblapack-dev \
    libx11-dev libgtk-3-dev \
    libboost-all-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Ensure data dir exists (where encodings.json lives)
RUN mkdir -p data

EXPOSE 5000

ENV DATA_DIR=data
ENV DEFAULT_THRESHOLD=0.6

CMD ["python", "face_service.py"]
