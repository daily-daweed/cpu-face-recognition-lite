"""Lightweight CPU face detection, alignment, PyTorch embedding, and FAISS search."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import faiss
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import config

# Canonical ArcFace 112x112 reference points: left eye, right eye, nose tip, mouth center
_ARCFACE_REF_4PTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [56.1396, 92.2848],
    ],
    dtype=np.float32,
)
_ALIGNED_SIZE = (112, 112)


@dataclass(frozen=True)
class DetectedFace:
    """Detected face bounding box in pixel coordinates and aligned 112x112 BGR crop."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    aligned_bgr: np.ndarray


@dataclass(frozen=True)
class RecognitionMatch:
    """FAISS match result containing the three stored schema fields plus similarity."""

    person_id: int
    name: str
    score: float


class FaceDetectorAligner:
    """MediaPipe BlazeFace detector with ArcFace-compatible 112x112 alignment."""

    def __init__(
        self,
        model_path: Path = config.DETECTOR_MODEL_PATH,
        min_confidence: float = config.DETECTION_CONFIDENCE,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Detector model not found: {model_path}")

        options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            min_detection_confidence=min_confidence,
        )
        self._detector = vision.FaceDetector.create_from_options(options)

    def __enter__(self) -> FaceDetectorAligner:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if self._detector is not None:
            self._detector.close()
            self._detector = None

    def detect_and_align(
        self,
        bgr_image: np.ndarray,
        max_faces: int = config.MAX_FACES_PER_FRAME,
    ) -> list[DetectedFace]:
        """Detect faces in a BGR image and return bbox + 112x112 aligned BGR crops."""
        if bgr_image is None or bgr_image.size == 0:
            return []

        h, w = bgr_image.shape[:2]
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect(mp_image)
        if not result.detections:
            return []

        faces: list[DetectedFace] = []
        for det in result.detections[:max_faces]:
            box = det.bounding_box
            x1 = max(0, int(box.origin_x))
            y1 = max(0, int(box.origin_y))
            x2 = min(w, int(box.origin_x + box.width))
            y2 = min(h, int(box.origin_y + box.height))
            if x2 <= x1 or y2 <= y1:
                continue

            aligned = self._align_from_keypoints(bgr_image, det.keypoints, (x1, y1, x2, y2), w, h)
            if aligned is not None:
                faces.append(DetectedFace(bbox=(x1, y1, x2, y2), aligned_bgr=aligned))

        return faces

    @staticmethod
    def _align_from_keypoints(
        bgr_image: np.ndarray,
        keypoints: list | None,
        bbox: tuple[int, int, int, int],
        w: int,
        h: int,
    ) -> np.ndarray | None:
        """Warp face to canonical 112x112 ArcFace alignment using BlazeFace keypoints."""
        if keypoints and len(keypoints) >= 4:
            eye_a = (keypoints[0].x * w, keypoints[0].y * h)
            eye_b = (keypoints[1].x * w, keypoints[1].y * h)
            # Keep left-most eye in image coordinates mapped to left reference eye.
            left_eye, right_eye = (eye_a, eye_b) if eye_a[0] <= eye_b[0] else (eye_b, eye_a)
            nose = (keypoints[2].x * w, keypoints[2].y * h)
            mouth = (keypoints[3].x * w, keypoints[3].y * h)

            src_pts = np.array([left_eye, right_eye, nose, mouth], dtype=np.float32)
            matrix, _ = cv2.estimateAffinePartial2D(src_pts, _ARCFACE_REF_4PTS, method=cv2.LMEDS)
            if matrix is not None:
                return cv2.warpAffine(
                    bgr_image,
                    matrix,
                    _ALIGNED_SIZE,
                    flags=cv2.INTER_LINEAR,
                    borderValue=(0, 0, 0),
                )

        # Fallback to safe bbox resize when keypoints are degenerate.
        x1, y1, x2, y2 = bbox
        crop = bgr_image[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        return cv2.resize(crop, _ALIGNED_SIZE, interpolation=cv2.INTER_LINEAR)


class PyTorchFaceEmbedder:
    """Lightweight TorchScript MobileFaceNet embedder optimized for CPU inference."""

    def __init__(
        self,
        model_path: Path = config.RECOGNITION_MODEL_PATH,
        num_threads: int = config.CPU_NUM_THREADS,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"PyTorch recognition model not found: {model_path}")

        torch.set_num_threads(num_threads)
        self.device = torch.device("cpu")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.model = torch.jit.load(str(model_path), map_location=self.device)
        self.model.eval()

        with torch.inference_mode():
            dummy = torch.zeros(1, 3, 112, 112, dtype=torch.float32)
            out = self.model(dummy)
        self.embedding_dim = int(out.shape[1])

    def extract_batch(self, aligned_bgr_faces: Iterable[np.ndarray]) -> np.ndarray:
        """Return L2-normalized (N, D) float32 embeddings for aligned 112x112 BGR faces."""
        face_list = [f for f in aligned_bgr_faces if f is not None and f.size > 0]
        if not face_list:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        # Convert BGR->RGB and stack as (N, H, W, C) uint8 before single float normalization.
        rgb_batch = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in face_list], axis=0)
        tensor = torch.from_numpy(rgb_batch).permute(0, 3, 1, 2).contiguous().float()
        tensor.mul_(1.0 / 127.5).sub_(1.0)

        with torch.inference_mode():
            embeddings = self.model(tensor).cpu().numpy().astype(np.float32, copy=False)

        faiss.normalize_L2(embeddings)
        return embeddings


class FaceDatabase:
    """FAISS-backed face database storing (id, name, embedding)."""

    def __init__(
        self,
        index_path: Path = config.FAISS_INDEX_PATH,
        labels_path: Path = config.LABELS_PATH,
    ) -> None:
        self.index_path = index_path
        self.labels_path = labels_path
        self.index: faiss.IndexIDMap2 | None = None
        self.id_to_name: dict[int, str] = {}

    def build_and_save(
        self,
        ids: list[int],
        names: list[str],
        embeddings: np.ndarray,
    ) -> None:
        """Build a FAISS IndexIDMap2(IndexFlatIP) from embeddings and persist to disk."""
        if len(ids) == 0 or embeddings.shape[0] == 0:
            raise ValueError("Cannot build an empty face database.")
        if not (len(ids) == len(names) == embeddings.shape[0]):
            raise ValueError("ids, names, and embeddings must have matching lengths.")

        vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(vecs)
        id_arr = np.asarray(ids, dtype=np.int64)

        dim = vecs.shape[1]
        base_index = faiss.IndexFlatIP(dim)
        index = faiss.IndexIDMap2(base_index)
        index.add_with_ids(vecs, id_arr)

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.index_path))

        records = [{"id": int(pid), "name": str(name)} for pid, name in zip(ids, names)]
        self.labels_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

        self.index = index
        self.id_to_name = {int(pid): str(name) for pid, name in zip(ids, names)}

    def load(self) -> None:
        """Load persisted FAISS index and id->name label map."""
        if not self.index_path.exists() or not self.labels_path.exists():
            raise FileNotFoundError(
                f"Database not found at {self.index_path.parent}. Run build_db.py first."
            )

        self.index = faiss.read_index(str(self.index_path))
        records = json.loads(self.labels_path.read_text(encoding="utf-8"))
        self.id_to_name = {int(r["id"]): str(r["name"]) for r in records}

    def search(
        self,
        query_embeddings: np.ndarray,
        threshold: float = config.RECOGNITION_THRESHOLD,
    ) -> list[RecognitionMatch]:
        """Search FAISS index for the closest stored face per query embedding."""
        if self.index is None:
            raise RuntimeError("FaceDatabase is not loaded.")
        if query_embeddings.shape[0] == 0:
            return []

        queries = np.ascontiguousarray(query_embeddings, dtype=np.float32)
        faiss.normalize_L2(queries)

        scores, matched_ids = self.index.search(queries, 1)
        results: list[RecognitionMatch] = []
        for i in range(queries.shape[0]):
            pid = int(matched_ids[i][0])
            score = float(scores[i][0])
            if pid >= 0 and score >= threshold:
                name = self.id_to_name.get(pid, "Unknown")
                results.append(RecognitionMatch(person_id=pid, name=name, score=score))
            else:
                results.append(RecognitionMatch(person_id=-1, name="Unknown", score=score))
        return results
