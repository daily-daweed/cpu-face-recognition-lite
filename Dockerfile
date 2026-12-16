FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    GLOG_minloglevel=2 \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

# Runtime shared libraries for OpenCV, MediaPipe, PyTorch, and FAISS on CPU
RUN apt-get -o Acquire::ForceIPv4=true update && apt-get -o Acquire::ForceIPv4=true install -y --no-install-recommends \
    libgl1 \
    libegl1 \
    libgles2 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy lightweight application code and CPU PyTorch + MediaPipe models
COPY config.py face_pipeline.py build_db.py run_webcam.py ./
COPY models/detection/blaze_face_short_range.tflite ./models/detection/
COPY models/recognition/w600k_mbf.pt ./models/recognition/

RUN mkdir -p /app/gallery /app/database

CMD ["python", "run_webcam.py"]
