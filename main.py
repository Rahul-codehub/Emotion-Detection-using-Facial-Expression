"""Real-time facial emotion detection with OpenCV and a trained Keras CNN."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from utils import (
    DEFAULT_LOG_PATH,
    IMAGE_SIZE,
    LABELS_PATH,
    MODEL_PATH,
    append_emotion_log,
    configure_tensorflow_runtime,
    detect_faces,
    draw_prediction,
    load_face_detector,
    load_labels,
    preprocess_face,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run real-time facial emotion detection.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to trained .h5 model.")
    parser.add_argument("--labels", type=Path, default=LABELS_PATH, help="Path to labels.json.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index.")
    parser.add_argument("--cascade", type=Path, default=None, help="Optional Haar cascade XML path.")
    parser.add_argument("--min-confidence", type=float, default=0.0, help="Hide labels below this confidence.")
    parser.add_argument("--save-logs", action="store_true", help="Save timestamped predictions to CSV.")
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_PATH)
    parser.add_argument("--log-interval", type=float, default=1.0, help="Seconds between saved log rows.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.model.exists():
        raise FileNotFoundError(
            f"Model not found: {args.model}\n"
            "Train the model first with: python train.py --dataset dataset/fer2013.csv"
        )

    configure_tensorflow_runtime()
    from keras.models import load_model

    model = load_model(args.model)
    labels = load_labels(args.labels)
    detector = load_face_detector(args.cascade)

    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open webcam with index {args.camera}.")

    print("Starting webcam. Press 'q' or Esc to quit.")
    last_log_time = 0.0

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a frame from the webcam.")
                break

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detect_faces(gray, detector)

            for face in faces:
                x, y, width, height = [int(value) for value in face]
                roi = gray[y : y + height, x : x + width]
                model_input = preprocess_face(roi, IMAGE_SIZE)

                probabilities = model.predict(model_input, verbose=0)[0]
                emotion_index = int(probabilities.argmax())
                confidence = float(probabilities[emotion_index])
                emotion = labels[emotion_index] if emotion_index < len(labels) else str(emotion_index)

                if confidence >= args.min_confidence:
                    draw_prediction(frame, (x, y, width, height), emotion, confidence)

                    now = time.time()
                    if args.save_logs and now - last_log_time >= args.log_interval:
                        append_emotion_log(emotion, confidence, args.log_file)
                        last_log_time = now

            cv2.imshow("Emotion Detection Using Facial Expression", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
