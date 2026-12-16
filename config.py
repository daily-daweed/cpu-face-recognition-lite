"""Central configuration for the lightweight CPU face recognition pipeline."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Directories & database files
GALLERY_DIR = BASE_DIR / "gallery"
DATABASE_DIR = BASE_DIR / "database"
FAISS_INDEX_PATH = DATABASE_DIR / "faces.index"
LABELS_PATH = DATABASE_DIR / "labels.json"

# Lightweight models (CPU)
DETECTOR_MODEL_PATH = BASE_DIR / "models" / "detection" / "blaze_face_short_range.tflite"
RECOGNITION_MODEL_PATH = BASE_DIR / "models" / "recognition" / "w600k_mbf.pt"

# CPU performance tuning
CPU_NUM_THREADS = 4

# Detection & recognition settings
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DETECTION_CONFIDENCE = 0.55
RECOGNITION_THRESHOLD = 0.45
MAX_FACES_PER_FRAME = 5

# Webcam settings
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
EXIT_TIMEOUT_SEC = 3.0
WINDOW_NAME = "Face Recognition (CPU)"
