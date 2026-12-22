# DeepFER: Facial Emotion Recognition Using Deep Learning

Seven-class facial emotion recognition (angry, disgust, fear, happy, neutral, sad, surprise) on 48x48 grayscale faces.
Everything runs on a plain CPU with NumPy, Pillow, scikit-learn and matplotlib; no deep-learning framework or GPU is required.

## Contents

| File | Purpose |
|---|---|
| `DeepFER_Facial_Emotion_Recognition.ipynb` | Executed end-to-end notebook: audit, cleaning, features, training, evaluation, interpretability, real-time |
| `nn.py` | NumPy deep-learning engine: Conv2D (im2col + GEMM), BatchNorm+ReLU, MaxPool, GAP, Dropout, Dense, AdamW, weighted cross-entropy with label smoothing; `build_deepfer()` defines the CNN |
| `prepare_data.py` | Integrity audit and cleaning (blank images, duplicates, conflicting labels, train/test leakage), stratified train/val split |
| `features_baseline.py` | HOG + uniform-LBP features, ANOVA feature selection, logistic-regression baseline, regional importance |
| `train.py` | Training: `scratch`, `ssl` (self-supervised rotation pre-training) and `transfer` (frozen-backbone head training, then full fine-tuning) |
| `evaluate.py` | Test metrics (plain and test-time augmentation), confusion matrix, Grad-CAM, occlusion sensitivity, latency |
| `inference.py` | `DeepFERPredictor`, the deployable inference API (also a command-line image classifier) |
| `realtime_demo.py` | Webcam demo: OpenCV face detection, DeepFER classification, temporal smoothing, on-screen overlay |
| `gpu_transfer_learning_pytorch.py` | Optional ImageNet ResNet-18 transfer learning for GPU machines (not run in the delivery environment) |
| `deepfer_weights.npz` | Trained weights of the selected model, with its normalisation constants |

## Quick start

```bash
pip install numpy pillow scikit-learn matplotlib seaborn pandas
# classify image files
python inference.py deepfer_weights.npz face1.jpg face2.jpg
# live webcam demo (also needs: pip install opencv-python)
python realtime_demo.py deepfer_weights.npz
```

Reproduce the full pipeline (place the dataset zip next to the notebook):

```bash
export FER_WORK=fer_work FER_ZIP="Face Emotion Recognition Dataset.zip"
python prepare_data.py fer_work          # after the notebook has cached raw arrays, or run the notebook
python features_baseline.py
python train.py scratch && python train.py ssl && python train.py transfer
python evaluate.py scratch transfer
```

Set `RUN_TRAINING = True` in the notebook to retrain inside it (about 4 minutes per epoch on one CPU core).
