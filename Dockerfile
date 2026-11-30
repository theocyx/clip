FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg tzdata fontconfig fonts-montserrat fonts-dejavu-core fonts-inter fonts-noto-color-emoji ca-certificates \
        intel-media-va-driver mesa-va-drivers vainfo tesseract-ocr tesseract-ocr-fra \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY tower ./tower

ENV DATA_DIR=/data PYTHONUNBUFFERED=1 TZ=Europe/Paris
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "app.web.main:app", "--host", "0.0.0.0", "--port", "8000"]
