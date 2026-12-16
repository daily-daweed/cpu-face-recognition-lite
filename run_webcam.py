"""Real-time laptop webcam face recognition using MediaPipe, PyTorch, and FAISS."""

from __future__ import annotations

import time

import cv2

import config
from face_pipeline import FaceDatabase, FaceDetectorAligner, PyTorchFaceEmbedder


def main() -> None:
    db = FaceDatabase()
    db.load()
    print(f"Loaded {db.index.ntotal} face(s) from FAISS database.")

    embedder = PyTorchFaceEmbedder()
    detector = FaceDetectorAligner()

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        detector.close()
        raise RuntimeError(f"Could not open webcam index {config.CAMERA_INDEX}.")

    print("Webcam started. Press 'q' or ESC to quit.")
    last_seen: dict[str, float] = {}
    fps_smooth = 0.0

    try:
        while True:
            t_frame = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break

            detected = detector.detect_and_align(frame)
            if detected:
                embeddings = embedder.extract_batch([f.aligned_bgr for f in detected])
                matches = db.search(embeddings, threshold=config.RECOGNITION_THRESHOLD)
            else:
                matches = []

            now = time.time()
            for face, match in zip(detected, matches):
                x1, y1, x2, y2 = face.bbox
                known = match.name != "Unknown"
                color = (0, 200, 0) if known else (0, 0, 220)
                label = f"{match.name} ({match.score:.2f})" if known else f"Unknown ({match.score:.2f})"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                    cv2.LINE_AA,
                )

                if known:
                    if match.name not in last_seen:
                        print(f"[ENTRY] id={match.person_id} name={match.name} score={match.score:.2f}")
                    last_seen[match.name] = now

            for name in list(last_seen.keys()):
                if now - last_seen[name] > config.EXIT_TIMEOUT_SEC:
                    print(f"[EXIT] name={name}")
                    del last_seen[name]

            dt = max(time.perf_counter() - t_frame, 1e-6)
            fps = 1.0 / dt
            fps_smooth = fps if fps_smooth == 0.0 else (0.9 * fps_smooth + 0.1 * fps)
            cv2.putText(
                frame,
                f"FPS: {fps_smooth:.1f}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 220, 0),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow(config.WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        print("Webcam stopped cleanly.")


if __name__ == "__main__":
    main()
