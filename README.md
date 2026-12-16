# Educational Face Recognition: Ultra-Lightweight & Fast on CPU
# پروژه آموزشی تشخیص چهره: سبک و سریع روی CPU

<div align="center">

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU%20TorchScript-ee4c2c.svg)](https://pytorch.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-BlazeFace-0097a7.svg)](https://developers.google.com/mediapipe)
[![FAISS](https://img.shields.io/badge/FAISS-IndexFlatIP-0467df.svg)](https://github.com/facebookresearch/faiss)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ed.svg)](./Dockerfile)

**[English](#-english-documentation) | [فارسی](#-مستندات-فارسی)**

</div>

---

## 🇬🇧 English Documentation

### Overview

An **educational, zero-bloat, real-time face recognition pipeline** engineered specifically to run fast on **weak CPU-only laptops** without a GPU.

Instead of heavy multi-process IPC (ZeroMQ/gRPC), bulky ResNet-100 models, or full vector database servers (ChromaDB/SQLite), the entire system is distilled into **4 clean, readable Python files** totaling ~250 lines of core logic—delivering **~8.4 ms per frame** (~119 FPS theoretical CPU throughput) using:

- **MediaPipe `FaceDetector` (`blaze_face_short_range.tflite`, 224 KB):** Ultra-fast CPU face and 4-keypoint detection (~1.65 ms per 640×480 frame), paired with canonical **ArcFace 112×112 similarity alignment** (`cv2.estimateAffinePartial2D`).
- **PyTorch TorchScript (`w600k_mbf.pt`, MobileFaceNet, 13 MB):** Frozen CPU TorchScript model running under `torch.inference_mode()` with tuned `CPU_NUM_THREADS=4` and direct NumPy-to-Tensor normalization (no `PIL` or `torchvision` overhead).
- **FAISS (`IndexIDMap2(IndexFlatIP)`):** Minimal, high-speed in-memory/on-disk similarity search storing only 3 fields: **`id`**, **`name`**, and **`embedding`** (512-d L2-normalized vector).

> **Educational Note:** Lightweight ONNX models (`w600k_mbf.onnx`, `edgeface_xs.onnx`, `retinaface_mnet025.onnx`) are also included in `models/` for learning and ONNX-to-PyTorch experimentation, while the Docker image and runtime pipeline use only the lightweight PyTorch `.pt` and MediaPipe `.tflite` models.

---

### Pipeline Architecture

```mermaid
flowchart LR
    A["Webcam / Gallery Image"] --> B["MediaPipe BlazeFace<br/>(224 KB, ~1.65 ms)"]
    B --> C["4-Point ArcFace Align<br/>(112x112 BGR)"]
    C --> D["PyTorch MobileFaceNet<br/>(w600k_mbf.pt, ~6.71 ms)"]
    D --> E["FAISS IndexIDMap2<br/>(id, name, embedding)"]
    E --> F["Live Overlay +<br/>ENTRY / EXIT Events"]
```

---

### CPU Performance Benchmarks

Measured on CPU-only execution (`torch==2.15.0+cpu`, `mediapipe==1.4.0`, `faiss-cpu==1.16.1`, 640×480 input, Intel Core i7-13700H CPU):

#### 1. End-to-End Stage Latency (Single Face, 4 CPU Threads)

```mermaid
xychart-beta
    title "CPU Latency per Stage (ms) - Lower is Better"
    x-axis ["MediaPipe Detect", "PyTorch MobileFaceNet", "FAISS (100 vecs)", "Total Pipeline"]
    y-axis "Latency (ms)" 0 --> 10
    bar [1.65, 6.71, 0.01, 8.37]
```

| Stage | Technology | Model / Index | Latency (CPU) |
| :--- | :--- | :--- | :---: |
| Face Detection + Alignment | MediaPipe Tasks + OpenCV | `blaze_face_short_range.tflite` (224 KB) | **1.65 ms** |
| Embedding Extraction | PyTorch TorchScript (`threads=4`) | `w600k_mbf.pt` (13 MB, 512-d) | **6.71 ms** |
| Similarity Search | FAISS Cosine (`IndexFlatIP`) | 100 stored embeddings | **0.0055 ms** |
| **Total (Single Face)** | **Single-Process Python** | **End-to-End** | **~8.37 ms (~119 FPS)** |

#### 2. PyTorch CPU Thread Scaling (`w600k_mbf.pt`, Batch=1)

```mermaid
xychart-beta
    title "PyTorch CPU Inference Latency vs Thread Count"
    x-axis ["1 Thread", "2 Threads", "4 Threads", "8 Threads"]
    y-axis "Latency (ms)" 0 --> 15
    bar [13.27, 9.15, 6.71, 6.92]
```

*Why `CPU_NUM_THREADS = 4`?* For compact CNNs like MobileFaceNet, 4 threads maximizes cache locality and avoids thread-synchronization overhead. Even on a **single CPU core (1 thread)**, total pipeline latency is **~14.9 ms (~67 FPS)**—well above standard 30 FPS webcams.

#### 3. Batching & FAISS Database Scaling

| Batch Size (`threads=4`) | Total Time | Time per Face | FAISS Vectors (`dim=512`) | Search Latency |
| :---: | :---: | :---: | :---: | :---: |
| 1 face | 6.72 ms | 6.72 ms | 10 vectors | 0.0036 ms |
| 2 faces | 10.61 ms | 5.31 ms | 100 vectors | 0.0055 ms |
| 4 faces | 20.79 ms | 5.20 ms | 1,000 vectors | 0.0439 ms |
| — | — | — | 10,000 vectors | 0.3982 ms |

---

### Project Structure

```text
.
├── config.py                 # Paths, CPU thread count, threshold, webcam settings
├── face_pipeline.py          # MediaPipe aligner, PyTorch embedder, FAISS database
├── build_db.py               # Builds FAISS database from gallery/<person_name>/
├── run_webcam.py             # Real-time webcam recognition & ENTRY/EXIT tracking
├── requirements.txt          # Minimal CPU-only Python dependencies
├── Dockerfile                # Lightweight container with PyTorch .pt & MediaPipe models
├── gallery/                  # Put one folder per person (e.g., gallery/Alice/1.jpg)
├── database/                 # Generated FAISS index (faces.index + labels.json)
└── models/
    ├── detection/
    │   ├── blaze_face_short_range.tflite   # Active MediaPipe detector (224 KB)
    │   └── retinaface_mnet025.onnx         # Optional lightweight ONNX reference
    └── recognition/
        ├── w600k_mbf.pt                    # Active CPU PyTorch TorchScript model
        ├── w600k_mbf.onnx                  # Source MobileFaceNet ONNX (13 MB)
        └── edgeface_xs.onnx                # Optional EdgeFace-XS ONNX (6.9 MB)
```

---

### Quick Start (Local Python)

1. **Create a virtual environment and install CPU-only dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   *(Or faster with `uv`: `uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt`)*

2. **Prepare the `gallery/` folder (How to Build Your Gallery):**
   Create one subfolder per person inside `gallery/` — the **folder name becomes the person's label** in the database. Put 1 to 5 clear photos of each person inside their folder (`.jpg`, `.jpeg`, `.png`, `.bmp`, or `.webp`):
   ```text
   gallery/
   ├── Alice/
   │   ├── front.jpg
   │   └── smile.jpg
   └── Bob/
       └── portrait.png
   ```
   > **Privacy:** User photos in `gallery/` and generated embeddings in `database/` are excluded in `.gitignore` so personal faces are never pushed to Git.

3. **Build the FAISS database (`id`, `name`, `embedding`):**
   ```bash
   python build_db.py
   ```
   This detects and aligns each face with MediaPipe, extracts 512-d embeddings using PyTorch `w600k_mbf.pt`, and saves `database/faces.index` + `database/labels.json`.

4. **Run real-time webcam recognition (press `q` or `ESC` to quit):**
   ```bash
   python run_webcam.py
   ```
   You can adjust `RECOGNITION_THRESHOLD` (default `0.45`), `CPU_NUM_THREADS` (default `4`), or `CAMERA_INDEX` (default `0`) in `config.py`.

---

### Run with Docker

The Docker image bundles the Python runtime, CPU-only PyTorch, MediaPipe, FAISS, and the converted PyTorch `.pt` + `.tflite` models:

1. **Build the Docker image:**
   ```bash
   docker build -t cpu-face-recognition .
   ```

2. **Build the FAISS database from your local `gallery/` folder:**
   ```bash
   docker run --rm \
     -v "$(pwd)/gallery:/app/gallery" \
     -v "$(pwd)/database:/app/database" \
     cpu-face-recognition python build_db.py
   ```

3. **Run real-time webcam recognition inside Docker (Linux X11):**
   ```bash
   xhost +local:docker
   docker run --rm -it \
     --device=/dev/video0:/dev/video0 \
     -e DISPLAY="$DISPLAY" \
     -v /tmp/.X11-unix:/tmp/.X11-unix \
     -v "$(pwd)/database:/app/database" \
     cpu-face-recognition
   ```

---
---

## 🇮🇷 مستندات فارسی

### معرفی پروژه

این پروژه یک **پایپ‌لاین آموزشی، فوق‌سبک و سریع برای تشخیص چهره در لحظه (Real-Time)** است که مخصوص **لپ‌تاپ‌های ضعیف و سیستم‌های بدون کارت گرافیک (CPU-Only)** طراحی شده است.

به جای استفاده از معماری‌های سنگین چندپروسه‌ای (ZeroMQ / gRPC)، مدل‌های بزرگ ResNet-100 یا دیتابیس‌های سنگین (ChromaDB / SQLite)، تمام منطق برنامه در **۴ فایل تمیز و خوانا** پیاده‌سازی شده تا هم برای یادگیری کاملاً شفاف باشد و هم روی ضعیف‌ترین سیستم‌ها با نرخ فریم بالا خروجی بدهد:

- **MediaPipe `FaceDetector` (`blaze_face_short_range.tflite`، ۲۲۴ کیلوبایت):** تشخیص سریع چهره و نقاط کلیدی روی CPU (~۱.۶۵ میلی‌ثانیه روی تصویر ۶۴۰×۴۸۰) همراه با هم‌ترازی استاندارد ۴ نقطه‌ای **ArcFace (`112×112`)** با `cv2.estimateAffinePartial2D`.
- **PyTorch TorchScript (`w600k_mbf.pt`، MobileFaceNet، ۱۳ مگابایت):** مدل فریز شده PyTorch روی CPU با `torch.inference_mode()`، تنظیم بهینه تردها (`CPU_NUM_THREADS=4`) و تبدیل مستقیم ماتریس NumPy به Tensor (بدون سربار `PIL` و `torchvision`).
- **FAISS (`IndexIDMap2(IndexFlatIP)`):** جستجوی فوق‌سریع شباهت کسینوسی فقط با ذخیره ۳ فیلد **`id`**، **`name`** و **`embedding`** (بردار ۵۱۲ بعدی نرمالایزشده) در `faces.index` و `labels.json`.

> **نکته آموزشی:** مدل‌های سبک ONNX (`w600k_mbf.onnx`، `edgeface_xs.onnx` و `retinaface_mnet025.onnx`) نیز برای مطالعه و تمرین تبدیل مدل در مخزن گیت قرار گرفته‌اند؛ اما در اجرای برنامه و ایمیج داکر، فقط از مدل سبک PyTorch (`.pt`) و مدل MediaPipe (`.tflite`) استفاده می‌شود.

---

### نمودار معماری پایپ‌لاین

```mermaid
flowchart LR
    A["وب‌کم / عکس گالری"] --> B["MediaPipe BlazeFace<br/>(۲۲۴ کیلوبایت، ~۱.۶۵ms)"]
    B --> C["هم‌ترازی ۴ نقطه‌ای ArcFace<br/>(سایز ۱۱۲×۱۱۲)"]
    C --> D["مدل PyTorch MobileFaceNet<br/>(w600k_mbf.pt، ~۶.۷۱ms)"]
    D --> E["جستجوی FAISS<br/>(id, name, embedding)"]
    E --> F["نمایش زنده کادر +<br/>رویداد ENTRY / EXIT"]
```

---

### بنچمارک و نمودار سرعت روی CPU

تمام اعداد زیر به صورت واقعی روی CPU (`torch==2.15.0+cpu`، `mediapipe==1.4.0`، `faiss-cpu==1.16.1` و تصویر ۶۴۰×۴۸۰) اندازه‌گیری شده‌اند:

#### ۱. زمان اجرای هر مرحله (یک چهره، ۴ ترد CPU)

```mermaid
xychart-beta
    title "زمان اجرای هر مرحله روی CPU (میلی‌ثانیه)"
    x-axis ["MediaPipe Detect", "PyTorch MobileFaceNet", "FAISS (100 vecs)", "Total Pipeline"]
    y-axis "Latency (ms)" 0 --> 10
    bar [1.65, 6.71, 0.01, 8.37]
```

| مرحله | تکنولوژی | مدل / ایندکس | زمان اجرا روی CPU |
| :--- | :--- | :--- | :---: |
| تشخیص و هم‌ترازی چهره | MediaPipe Tasks + OpenCV | `blaze_face_short_range.tflite` (224 KB) | **1.65 ms** |
| استخراج امبدینگ | PyTorch TorchScript (`threads=4`) | `w600k_mbf.pt` (13 MB، ۵۱۲ بعدی) | **6.71 ms** |
| جستجوی شباهت | FAISS Cosine (`IndexFlatIP`) | ۱۰۰ چهره در دیتابیس | **0.0055 ms** |
| **مجموع کل (یک چهره)** | **اجرای تک‌پروسه‌ای پایتون** | **سر تا سر** | **~8.37 ms (~119 FPS)** |

#### ۲. تاثیر تعداد ترد CPU بر سرعت مدل PyTorch

- **۱ ترد (تک‌هسته‌ای):** `13.27 ms` (~۶۷ فریم بر ثانیه در کل پایپ‌لاین — حتی روی لپ‌تاپ‌های تک‌هسته‌ای ضعیف هم سریع‌تر از وب‌کم ۳۰ فریم است!)
- **۲ ترد:** `9.15 ms`
- **۴ ترد (پیشنهادی پیش‌فرض):** `6.71 ms`
- **۸ ترد:** `6.92 ms` (به دلیل سربار همگام‌سازی تردها در شبکه سبک، ۴ ترد سریع‌ترین حالت است)

#### ۳. مقیاس‌پذیری Batch و جستجوی FAISS

| تعداد چهره هم‌زمان (`threads=4`) | زمان کل بچ | میانگین هر چهره | تعداد بردار در FAISS | زمان جستجو |
| :---: | :---: | :---: | :---: | :---: |
| ۱ چهره | 6.72 ms | 6.72 ms | ۱۰ چهره | 0.0036 ms |
| ۲ چهره | 10.61 ms | 5.31 ms | ۱۰۰ چهره | 0.0055 ms |
| ۴ چهره | 20.79 ms | 5.20 ms | ۱,۰۰۰ چهره | 0.0439 ms |
| — | — | — | ۱۰,۰۰۰ چهره | 0.3982 ms |

---

### راهنمای اجرای سریع و آموزش ساخت گالری (محلی)

۱. **ساخت محیط مجازی و نصب کتابخانه‌های سبک CPU:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

۲. **آموزش ساخت پوشه گالری (`gallery/`):**
داخل پوشه `gallery/`، برای **هر شخص یک زیرپوشه با نام آن شخص** بسازید (نام پوشه به عنوان لیبل فرد در دیتابیس ثبت می‌شود) و ۱ تا ۵ عکس واضح از چهره فرد داخل پوشه‌اش قرار دهید (فرمت‌های مجاز: `.jpg`، `.jpeg`، `.png`، `.bmp`، `.webp`):
```text
gallery/
├── Ali/
│   ├── photo1.jpg
│   └── photo2.jpg
└── Sara/
    └── face.png
```
> **نکته حریم خصوصی:** پوشه `gallery/` (عکس‌های افراد) و `database/` (دیتابیس ساخته‌شده) در `.gitignore` قرار دارند و روی گیت پوش نمی‌شوند.

۳. **ساخت دیتابیس FAISS (ذخیره ۳ فیلد `id`، `name` و `embedding`):**
```bash
python build_db.py
```
این دستور چهره هر عکس را با MediaPipe پیدا و هم‌تراز می‌کند، امبدینگ ۵۱۲ بعدی را با مدل PyTorch (`w600k_mbf.pt`) می‌سازد و خروجی را در `database/faces.index` و `database/labels.json` ذخیره می‌کند. هر زمان عکس جدیدی اضافه کردید کافیست دوباره `build_db.py` را اجرا کنید.

۴. **اجرای تشخیص چهره زنده از وب‌کم لپ‌تاپ (خروج با `q` یا `ESC`):**
```bash
python run_webcam.py
```
در فایل `config.py` می‌توانید آستانه تشخیص (`RECOGNITION_THRESHOLD = 0.45`)، تعداد ترد CPU (`CPU_NUM_THREADS = 4`) و شماره وب‌کم (`CAMERA_INDEX = 0`) را به دلخواه تنظیم کنید.

---

### اجرا با Docker (شامل مدل‌های PyTorch)

۱. **ساخت ایمیج داکر:**
```bash
docker build -t cpu-face-recognition .
```

۲. **ساخت دیتابیس از پوشه `gallery/` با کانتینر:**
```bash
docker run --rm \
  -v "$(pwd)/gallery:/app/gallery" \
  -v "$(pwd)/database:/app/database" \
  cpu-face-recognition python build_db.py
```

۳. **اجرای وب‌کم زنده داخل داکر (لینوکس X11):**
```bash
xhost +local:docker
docker run --rm -it \
  --device=/dev/video0:/dev/video0 \
  -e DISPLAY="$DISPLAY" \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$(pwd)/database:/app/database" \
  cpu-face-recognition
```
