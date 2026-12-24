FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch wheels keep the image far smaller than the default CUDA build.
RUN pip install --no-cache-dir torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY tradedoc ./tradedoc
COPY frontend ./frontend
COPY models/classifier.pt ./models/classifier.pt
EXPOSE 8000 8501
CMD ["uvicorn", "tradedoc.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
