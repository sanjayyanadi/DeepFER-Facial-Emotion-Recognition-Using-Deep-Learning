"""
DeepFER real-time demo: webcam -> face detection -> emotion classification -> overlay.

Requirements on your machine:  pip install numpy pillow opencv-python
Run:                            python realtime_demo.py deepfer_weights.npz [camera_index]

Pipeline per frame
  1. Grayscale conversion and Haar-cascade face detection (OpenCV, CPU, ~5 ms)
  2. Each face crop is resized to 48x48 and normalised exactly as during training
  3. DeepFER predicts 7 emotion probabilities (mirror test-time augmentation)
  4. Exponential moving average over frames smooths flicker; label + confidence drawn on frame
Press 'q' to quit.
"""
import sys, time
import numpy as np
import cv2
from inference import DeepFERPredictor, CLASSES

COLORS = {'angry': (0, 0, 255), 'disgust': (0, 128, 0), 'fear': (128, 0, 128), 'happy': (0, 215, 255),
          'neutral': (200, 200, 200), 'sad': (255, 0, 0), 'surprise': (0, 165, 255)}


def main():
    weights = sys.argv[1] if len(sys.argv) > 1 else "deepfer_weights.npz"
    cam = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    fer = DeepFERPredictor(weights)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    cap = cv2.VideoCapture(cam)
    smooth, alpha, fps = None, 0.6, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.time()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = detector.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
        crops = [gray[y:y + h, x:x + w] for (x, y, w, h) in boxes]
        probs = fer.predict_faces(crops)
        if len(probs):
            smooth = probs[0] if smooth is None or len(smooth) != 7 else alpha * smooth + (1 - alpha) * probs[0]
        for k, ((x, y, w, h), p) in enumerate(zip(boxes, probs)):
            p = smooth if k == 0 and smooth is not None else p
            label = CLASSES[int(p.argmax())]
            cv2.rectangle(frame, (x, y), (x + w, y + h), COLORS[label], 2)
            cv2.putText(frame, f"{label} {p.max():.0%}", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        COLORS[label], 2)
        fps = 0.9 * fps + 0.1 / max(time.time() - t0, 1e-3)
        cv2.putText(frame, f"{fps:.0f} FPS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("DeepFER", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
