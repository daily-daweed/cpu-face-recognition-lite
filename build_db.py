"""Build the FAISS face database from gallery/<person_name>/* images."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

import config
from face_pipeline import FaceDatabase, FaceDetectorAligner, PyTorchFaceEmbedder


def collect_gallery_images(gallery_dir: Path) -> list[tuple[str, Path]]:
    """Collect (person_name, image_path) pairs from person subfolders."""
    if not gallery_dir.exists():
        return []

    records: list[tuple[str, Path]] = []
    for person_dir in sorted(p for p in gallery_dir.iterdir() if p.is_dir()):
        person_name = person_dir.name.strip()
        if not person_name:
            continue
        for img_path in sorted(person_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in config.IMAGE_EXTENSIONS:
                records.append((person_name, img_path))
    return records


def main() -> None:
    t0 = time.perf_counter()
    records = collect_gallery_images(config.GALLERY_DIR)
    if not records:
        print(f"No images found in '{config.GALLERY_DIR}'.")
        print("Create a subfolder per person, e.g.: gallery/YourName/photo.jpg")
        return

    print(f"Found {len(records)} image(s) in '{config.GALLERY_DIR}'.")
    embedder = PyTorchFaceEmbedder()

    aligned_faces: list[np.ndarray] = []
    ids: list[int] = []
    names: list[str] = []

    with FaceDetectorAligner() as detector:
        for person_name, img_path in records:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"[skip] Cannot read image: {img_path}")
                continue

            faces = detector.detect_and_align(img, max_faces=1)
            if not faces:
                print(f"[skip] No face detected: {img_path}")
                continue

            entry_id = len(ids)
            ids.append(entry_id)
            names.append(person_name)
            aligned_faces.append(faces[0].aligned_bgr)
            print(f"[ok] id={entry_id} name={person_name} <- {img_path.name}")

    if not aligned_faces:
        print("No valid faces detected in gallery. Database was not created.")
        return

    embeddings = embedder.extract_batch(aligned_faces)
    db = FaceDatabase()
    db.build_and_save(ids=ids, names=names, embeddings=embeddings)

    elapsed = time.perf_counter() - t0
    print(f"Saved {len(ids)} face embedding(s) to '{config.DATABASE_DIR}' in {elapsed:.2f}s.")


if __name__ == "__main__":
    main()
