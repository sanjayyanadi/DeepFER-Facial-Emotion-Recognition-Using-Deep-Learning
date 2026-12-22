"""
DeepFER inference API - used by the evaluation notebook, the image CLI and the real-time demo.

    from inference import DeepFERPredictor
    fer = DeepFERPredictor("deepfer_weights.npz")
    probs = fer.predict_faces(list_of_grayscale_face_crops)   # (N, 7) probabilities
"""
import numpy as np
from PIL import Image
from nn import build_deepfer, softmax, DT

CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']


class DeepFERPredictor:
    def __init__(self, weights_path, mean=0.5054, std=0.2549, tta=True):
        st = dict(np.load(weights_path))
        self.mean = float(st.pop("norm_mean", mean))
        self.std = float(st.pop("norm_std", std))
        self.net = build_deepfer(n_out=7)
        self.net.load(st)
        self.net.set_train(False)
        self.tta = tta

    def preprocess(self, face):
        """face: HxW grayscale uint8 array or PIL image of a cropped face -> (48,48,1) float32."""
        if not isinstance(face, Image.Image):
            face = Image.fromarray(np.asarray(face).astype(np.uint8))
        face = face.convert("L").resize((48, 48), Image.BILINEAR)
        x = np.asarray(face, np.float32) / 255.0
        return ((x - self.mean) / self.std).astype(DT)[..., None]

    def predict_faces(self, faces):
        if len(faces) == 0:
            return np.zeros((0, 7), DT)
        xb = np.stack([self.preprocess(f) for f in faces])
        p = softmax(self.net.forward(xb))
        if self.tta:
            p = 0.5 * (p + softmax(self.net.forward(xb[:, :, ::-1, :].copy())))
        return p

    def predict_label(self, face):
        p = self.predict_faces([face])[0]
        return CLASSES[int(p.argmax())], float(p.max()), dict(zip(CLASSES, p.round(4).tolist()))


if __name__ == "__main__":
    import sys
    fer = DeepFERPredictor(sys.argv[1])
    for path in sys.argv[2:]:
        label, conf, _ = fer.predict_label(Image.open(path))
        print(f"{path}: {label} ({conf:.1%})")
