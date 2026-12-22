CELLS = []
def md(s): CELLS.append(("md", s))
def code(s, tag=""): CELLS.append(("code", s, tag))

md(r"""
# DeepFER: Facial Emotion Recognition Using Deep Learning

**Goal.** Classify a 48×48 grayscale face into one of seven emotions (angry, disgust, fear, happy, neutral, sad, surprise) accurately and fast enough for real-time use.

**What this notebook covers** (mapped to the evaluation criteria)

| # | Section | Criterion (weight) |
|---|---|---|
| 1 | Data audit, integrity checks and cleaning | Data Integrity and Cleaning (10%) |
| 2 | Hand-crafted features (HOG, LBP), ANOVA feature selection, regional importance | Feature Engineering and Selection (20%) |
| 3 | Normalisation, label encoding, class weighting, data augmentation | Data Preprocessing and Transformation (15%) |
| 4 | DeepFER CNN architecture and its justification | Model Development and Architecture (20%) |
| 5 | Mini-batch AdamW, one-cycle LR, label smoothing, early stopping, transfer learning | Training Efficiency and Optimization (10%) |
| 6 | Accuracy, precision, recall, F1, confusion matrix, held-out test, confidence analysis | Evaluation Metrics and Model Validation (15%) |
| 7 | Self-supervised pre-training + fine-tuning, test-time augmentation, ensembling | Innovative Techniques (5%) |
| 8 | Grad-CAM, occlusion sensitivity, error analysis, latency, real-time pipeline | Documentation, Interpretability and Presentation (5%) |

**Engineering note.** The whole pipeline runs on a CPU with NumPy only. The CNN engine (`nn.py`: convolution, batch-norm, pooling, dropout, AdamW, back-propagation) is written from first principles and gradient-checked, so every number in this notebook is reproducible without a GPU or a deep-learning framework. A PyTorch ImageNet transfer-learning script for GPU environments is included alongside (`gpu_transfer_learning_pytorch.py`).
""")

code(r"""
import os, sys, json, io, zipfile, hashlib, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from PIL import Image

WORK = os.environ.get("FER_WORK", "fer_work")                     # cached arrays, weights, results
ZIP  = os.environ.get("FER_ZIP", "Face Emotion Recognition Dataset.zip")
RUNS = f"{WORK}/runs"; os.makedirs(RUNS, exist_ok=True)
os.environ["FER_DATA"], os.environ["FER_OUT"] = WORK, RUNS
sys.path.insert(0, os.environ.get("FER_SRC", os.path.abspath(".")))   # project source code

CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
PALETTE = dict(zip(CLASSES, sns.color_palette("Set2", 7)))
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold"})
pd.set_option("display.precision", 4)
print("NumPy", np.__version__, "| pandas", pd.__version__)
""", "setup")

md(r"""
## 1. Data integrity and cleaning

### 1.1 Archive inventory
The archive contains two folder trees, `images/` and `images/images/`. Comparing the CRC-32 checksum of every file tells us whether the nested tree is a genuine second dataset or an accidental copy.
""")

code(r"""
with zipfile.ZipFile(ZIP) as z:
    infos = [i for i in z.infolist() if i.filename.endswith(".jpg")]
top    = {i.filename[len("images/"):]: i.CRC for i in infos if not i.filename.startswith("images/images/")}
nested = {i.filename[len("images/images/"):]: i.CRC for i in infos if i.filename.startswith("images/images/")}
print(f"JPEG files in archive        : {len(infos):,}")
print(f"images/ tree                 : {len(top):,}")
print(f"images/images/ tree          : {len(nested):,}")
print(f"identical paths and checksums: {top == nested}")
""", "inventory")

md(r"""
The nested tree is a byte-for-byte duplicate, so training on both would silently double every image (and inflate any metric computed on the duplicated validation folder). Only `images/` is used. The official `train` folder becomes our training pool and the official `validation` folder is kept untouched as the **held-out test set**.
""")

code(r"""
def load_split(split):
    cache = f"{WORK}/raw_{split}.npz"
    if os.path.exists(cache):
        d = np.load(cache); return d["X"], d["y"]
    X, y = [], []
    with zipfile.ZipFile(ZIP) as z:
        for n in sorted(n for n in z.namelist() if n.startswith(f"images/{split}/") and n.endswith(".jpg")):
            X.append(np.array(Image.open(io.BytesIO(z.read(n))).convert("L"))); y.append(CLASSES.index(n.split("/")[2]))
    X, y = np.stack(X).astype(np.uint8), np.array(y)
    np.savez_compressed(cache, X=X, y=y); return X, y

X_raw, y_raw = load_split("train")
X_rawte, y_rawte = load_split("validation")
print("train pool:", X_raw.shape, X_raw.dtype, "| test:", X_rawte.shape, "| value range", X_raw.min(), "-", X_raw.max())
counts = pd.DataFrame({"train": np.bincount(y_raw, minlength=7), "test (official validation)": np.bincount(y_rawte, minlength=7)},
                      index=CLASSES)
counts["train share %"] = (100 * counts["train"] / counts["train"].sum()).round(1)
display(counts)

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.bar(CLASSES, counts["train"], color=[PALETTE[c] for c in CLASSES])
for i, v in enumerate(counts["train"]): ax.text(i, v + 80, f"{v:,}", ha="center", fontsize=9)
ax.set_title("Class distribution (training pool)"); ax.set_ylabel("images")
plt.show()
""", "class_distribution")

md(r"""
All images are 48×48 single-channel 8-bit. The class balance is strongly skewed: *happy* has about 16× more examples than *disgust*. Accuracy alone would therefore flatter a model that ignores the rare classes, which is why macro-averaged F1 is the primary selection metric throughout this project.
""")

code(r"""
rng = np.random.default_rng(3)
fig, axes = plt.subplots(7, 10, figsize=(11, 8))
for r, c in enumerate(CLASSES):
    idx = rng.choice(np.where(y_raw == r)[0], 10, replace=False)
    for k, i in enumerate(idx):
        axes[r, k].imshow(X_raw[i], cmap="gray"); axes[r, k].set_xticks([]); axes[r, k].set_yticks([])
    axes[r, 0].set_ylabel(c, rotation=0, ha="right", va="center", fontsize=11)
fig.suptitle("Random training samples per emotion", fontweight="bold"); plt.tight_layout(); plt.show()
""", "samples")

md(r"""
### 1.2 Integrity checks
Four problems are checked explicitly: near-blank images, exact duplicates, duplicates whose copies carry **different** labels, and train/test leakage (the same face pixels in both splits).
""")

code(r"""
def md5s(X): return np.array([hashlib.md5(x.tobytes()).hexdigest() for x in X])
h_tr, h_te = md5s(X_raw), md5s(X_rawte)
std_tr = X_raw.reshape(len(X_raw), -1).std(1)

def dup_stats(h, y):
    s = pd.Series(y).groupby(h).agg(["size", "nunique"])
    return {"duplicate groups": int((s["size"] > 1).sum()), "redundant copies": int((s["size"] - 1).sum()),
            "groups with conflicting labels": int((s["nunique"] > 1).sum())}

report = pd.DataFrame({"train": {**dup_stats(h_tr, y_raw), "near-blank (pixel std < 5)": int((std_tr < 5).sum())},
                       "test": {**dup_stats(h_te, y_rawte),
                                "near-blank (pixel std < 5)": int((X_rawte.reshape(len(X_rawte), -1).std(1) < 5).sum())}})
report.loc["test images also present in train"] = ["-", int(np.isin(h_te, h_tr).sum())]
display(report)

# show examples: blank images and conflicting-label duplicates
s = pd.DataFrame({"h": h_tr, "y": y_raw}).groupby("h")["y"].agg(lambda v: sorted(set(v)))
conflicts = [k for k, v in s.items() if len(v) > 1][:5]
blank = np.where(std_tr < 5)[0][:3]
fig, axes = plt.subplots(1, 8, figsize=(14, 2.4))
for ax, i in zip(axes[:3], blank):
    ax.imshow(X_raw[i], cmap="gray", vmin=0, vmax=255); ax.set_title(f"near-blank\nlabel: {CLASSES[y_raw[i]]}", fontsize=9)
for ax, k in zip(axes[3:], conflicts):
    i = np.where(h_tr == k)[0][0]
    ax.imshow(X_raw[i], cmap="gray"); ax.set_title("duplicate labelled\n" + " / ".join(CLASSES[j] for j in s[k]), fontsize=9)
for ax in axes: ax.axis("off")
plt.suptitle("Examples removed during cleaning", fontweight="bold", y=1.08); plt.show()
""", "integrity")

md(r"""
### 1.3 Cleaning
Cleaning rules, applied in `prepare_data.py`:

1. Drop near-blank images (no facial signal).
2. Collapse exact duplicates to one copy when labels agree; drop the whole group when labels conflict (it is label noise, and keeping either copy teaches the model a coin-flip).
3. Remove from the test set every image that also appears in training, so the reported test score is on genuinely unseen faces.
4. Split the cleaned training pool 90/10, stratified by class, into **train** (model fitting) and **validation** (early stopping, model selection). The test set is used only for the final report.
""")

code(r"""
import prepare_data
if not os.path.exists(f"{WORK}/clean.npz"):
    prepare_data.src = WORK; prepare_data.main()
audit = json.load(open(f"{WORK}/audit.json"))
steps = pd.DataFrame({k: audit[k] for k in ["train", "test"]}).fillna(0).astype(int)
display(steps)
final = pd.DataFrame({s: audit["final"][s]["per_class"] for s in ["train", "val", "test"]})
final.loc["TOTAL"] = final.sum()
display(final)
D = np.load(f"{WORK}/clean.npz")
Xtr, ytr, Xva, yva, Xte, yte = (D[k] for k in ["Xtr", "ytr", "Xva", "yva", "Xte", "yte"])
MEAN, STD = float(D["mean"]), float(D["std"])
print(f"final sizes -> train {len(Xtr):,} | val {len(Xva):,} | test {len(Xte):,}")
""", "cleaning")

md(r"""
## 2. Feature engineering and selection

Before any deep learning, it is worth knowing *where* the emotion signal lives in a face and how far classical engineered features can go. This gives (a) a baseline the CNN must beat and (b) an interpretable view of the problem.

### 2.1 What distinguishes the classes? Mean faces and difference maps
""")

code(r"""
mean_all = Xtr.astype(np.float32).mean(0)
fig, axes = plt.subplots(2, 7, figsize=(13, 4.2))
for i, c in enumerate(CLASSES):
    m = Xtr[ytr == i].astype(np.float32).mean(0)
    axes[0, i].imshow(m, cmap="gray"); axes[0, i].set_title(c)
    axes[1, i].imshow(m - mean_all, cmap="RdBu_r", vmin=-25, vmax=25)
for ax in axes.ravel(): ax.axis("off")
axes[0, 0].text(-8, 24, "mean face", rotation=90, va="center", ha="right")
axes[1, 0].text(-8, 24, "class - global\nmean", rotation=90, va="center", ha="right")
plt.suptitle("Average face per emotion and its deviation from the overall average", fontweight="bold")
plt.tight_layout(); plt.show()
""", "mean_faces")

md(r"""
The difference maps (red = brighter than average, blue = darker) already tell a story. *Surprise* shows a dark, open mouth and raised brows; *happy* shows the bright band of bared teeth and lifted cheeks; *disgust* shows a wrinkled nose bridge and lowered brows; *sad* and *neutral* are subtle, low-contrast deviations. Two classes also differ in **overall brightness** (surprise images are brighter on average, sad and neutral slightly darker), a dataset bias that per-image brightness/contrast jitter in the augmentation is designed to neutralise so the model cannot shortcut on exposure. Good features should therefore capture local shape around the eyes, brows and mouth.

### 2.2 Engineered descriptors
* **HOG** (histogram of oriented gradients; 8×8 cells, 9 orientation bins, 2×2 block L2-Hys normalisation, 900 dims) encodes edge directions, i.e. the shape of brows, eyelids, lips and wrinkles.
* **Uniform LBP** (local binary patterns; 59 codes pooled on a 6×6 grid, 2,124 dims) encodes micro-texture such as teeth, furrows and skin folds.
""")

code(r"""
from features_baseline import hog, lbp, UMAP
i = np.where(ytr == CLASSES.index("happy"))[0][5]
img = Xtr[i].astype(np.float32)
gx = np.zeros_like(img); gy = np.zeros_like(img)
gx[:, 1:-1] = img[:, 2:] - img[:, :-2]; gy[1:-1, :] = img[2:, :] - img[:-2, :]
c = Xtr[i].astype(np.int16); ctr = c[1:-1, 1:-1]; code_img = np.zeros(ctr.shape, int)
for k, (dy, dx) in enumerate([(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]):
    code_img |= ((c[1+dy:47+dy, 1+dx:47+dx] >= ctr).astype(int) << k)
fig, ax = plt.subplots(1, 4, figsize=(11, 3))
ax[0].imshow(img, cmap="gray"); ax[0].set_title("input")
ax[1].imshow(np.hypot(gx, gy), cmap="magma"); ax[1].set_title("gradient magnitude (HOG input)")
ax[2].imshow(UMAP[code_img], cmap="nipy_spectral"); ax[2].set_title("uniform LBP codes")
ax[3].plot(hog(Xtr[i:i+1])[0][:72], lw=1); ax[3].set_title("first 2 HOG blocks (72 dims)")
for a in ax[:3]: a.axis("off")
plt.tight_layout(); plt.show()
print("HOG dims:", hog(Xtr[:2]).shape[1], "| LBP dims:", lbp(Xtr[:2]).shape[1])
""", "descriptors")

md(r"""
### 2.3 Feature selection and the classical baseline
Features are standardised, ranked by the ANOVA F-statistic (between-class vs within-class variance, computed on the training split only), and the top-*k* fed to a class-balanced multinomial logistic regression. *k* is chosen on the validation split.
""")

code(r"""
import features_baseline
if not os.path.exists(f"{RUNS}/baseline.json"):
    features_baseline.main()
base = json.load(open(f"{RUNS}/baseline.json"))
sel = pd.DataFrame(base["selection"]).set_index("k")
display(sel)
print(f"selected k = {base['best_k']} of {base['n_features']} features | "
      f"TEST accuracy {base['test']['acc']:.4f}, macro-F1 {base['test']['macro_f1']:.4f}")
print("mean ANOVA F:", {k: round(v, 1) for k, v in base["hog_vs_lbp_mean_F"].items()})

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].plot(sel.index, sel["val_macro_f1"], "o-", label="val macro-F1"); ax[0].plot(sel.index, sel["val_acc"], "s--", label="val accuracy")
ax[0].set_xlabel("number of selected features k"); ax[0].legend(); ax[0].set_title("Feature selection curve")
for a, key, title, n in [(ax[1], "hog_region_F", "HOG: discriminative power by region", 5),
                         (ax[2], "lbp_region_F", "LBP: discriminative power by region", 6)]:
    a.imshow(mean_all, cmap="gray", extent=(0, 48, 48, 0))
    im = a.imshow(np.array(base[key]), cmap="hot", alpha=0.55, extent=(0, 48, 48, 0)); a.set_title(title, fontsize=10); a.axis("off")
    plt.colorbar(im, ax=a, fraction=0.046, label="mean ANOVA F")
plt.tight_layout(); plt.show()
""", "baseline")

md(r"""
**Findings.** Selection helps: a subset of the features beats using all of them (the discarded dimensions are mostly background and hair texture that add noise). The regional F-maps confirm the mean-face analysis: the **mouth and the eye/brow band** carry most of the discriminative information, the forehead corners and cheeks very little. HOG features are, on average, far more discriminative than LBP features.

The baseline lands in the mid-40s for accuracy. That is the bar the learned features of a CNN must clear.

## 3. Preprocessing and transformation

* **Scaling and normalisation:** pixels → [0, 1] → standardised with the *training* mean and std (no test statistics leak into preprocessing).
* **Label encoding:** integer class ids 0–6 (alphabetical); one-hot targets are built inside the loss, with **label smoothing 0.1** (soft targets reduce over-confidence on noisy labels, a known issue in crowd-sourced FER data).
* **Class imbalance:** inverse-square-root frequency **class weights** in the loss. Full inverse weighting over-corrects and hurts the majority classes; the square root is the usual compromise.
* **Data augmentation (on the fly, new variant every epoch):** random rotation ±12°, scaling 0.9–1.1, translation ±4 px, horizontal flip, brightness/contrast jitter and random erasing (simulates occlusion by hands, glasses or hair).
""")

code(r"""
from train import augment, to_input
cnt = np.bincount(ytr, minlength=7).astype(float); cw = (cnt.max() / cnt) ** 0.5; cw = cw / (cw * cnt).sum() * cnt.sum()
display(pd.DataFrame({"train images": cnt.astype(int), "class weight": cw.round(3)}, index=CLASSES).T)
print(f"normalisation: mean={MEAN:.4f}, std={STD:.4f} (training split only)")
x = to_input(Xtr[:64].astype(np.float32), MEAN, STD)
print("network input tensor:", x.shape, x.dtype, f"mean {x.mean():.3f} std {x.std():.3f}")

rng = np.random.default_rng(11); pick = rng.choice(len(Xtr), 6, replace=False)
fig, axes = plt.subplots(4, 6, figsize=(9, 6))
for r in range(4):
    batch = Xtr[pick] if r == 0 else augment(Xtr[pick], rng)
    for c in range(6):
        axes[r, c].imshow(batch[c], cmap="gray", vmin=0, vmax=255); axes[r, c].axis("off")
    axes[r, 0].set_title("original" if r == 0 else f"augmented #{r}", fontsize=9, loc="left")
plt.suptitle("On-the-fly augmentation", fontweight="bold"); plt.tight_layout(); plt.show()
""", "augmentation")

md(r"""
## 4. Model development and architecture

**DeepFER CNN** (`nn.py → build_deepfer`)

| Stage | Layers | Output | Why |
|---|---|---|---|
| 1 | Conv 3×3 (32) → BN → ReLU → MaxPool 2 | 24×24×32 | low-level edges; early pooling keeps CPU cost low on the 48×48 grid |
| 2 | Conv 3×3 (64) → BN → ReLU → MaxPool 2 | 12×12×64 | parts: eye corners, lip contours |
| 3 | Conv 3×3 (128) → BN → ReLU → MaxPool 2 | 6×6×128 | facial components (mouth shape, brow configuration) |
| 4 | Conv 3×3 (256) → BN → ReLU | 6×6×256 | component combinations; receptive field covers the whole face |
| Head | Global average pool → Dropout 0.4 → Dense 128 → BN → ReLU → Dropout 0.2 → Dense 7 | 7 logits | GAP removes ~2M flatten parameters, curbs over-fitting and enables Grad-CAM |

Design choices: stacked 3×3 kernels (VGG principle: large receptive field, few parameters), **batch normalisation** after every conv (stable training at a high learning rate), **ReLU** activations, He initialisation, channel width doubling while resolution halves (constant compute per stage), and dropout only in the head where the parameters concentrate. Softmax is folded into the loss.
""")

code(r"""
from nn import build_deepfer, Conv2D, BatchNormReLU, MaxPool2, GlobalAvgPool, Dropout, Dense
net = build_deepfer(); x = np.zeros((1, 48, 48, 1), np.float32); rows = []; macs = 0
net.set_train(False)
for l in net.layers:
    x = l.forward(x); n = sum(p.w.size for p in l.params())
    if isinstance(l, Conv2D): macs += x.shape[1] * x.shape[2] * l.W.w.size
    if isinstance(l, Dense): macs += l.W.w.size
    rows.append((type(l).__name__, "x".join(map(str, x.shape[1:])), n))
arch = pd.DataFrame(rows, columns=["layer", "output shape", "parameters"])
display(arch)
print(f"trainable parameters: {arch.parameters.sum():,} | forward cost: {macs/1e6:.1f} M multiply-adds per face")
""", "architecture")

md(r"""
### 4.1 Gradient check
Because the engine is hand-written, back-propagation is verified numerically against finite differences on a small network in float64.
""")

code(r"""
import nn as NN
NN.DT = np.float64
r = np.random.default_rng(0)
tiny = NN.Sequential([NN.Conv2D(2, 3, rng=r), NN.BatchNormReLU(3), NN.MaxPool2(), NN.Conv2D(3, 4, rng=r),
                      NN.BatchNormReLU(4), NN.GlobalAvgPool(), NN.Dense(4, 5, rng=r)])
for p in tiny.params(): p.w = p.w.astype(np.float64); p.g = np.zeros_like(p.w)
xx, yy = r.standard_normal((4, 4, 4, 2)), np.array([0, 1, 2, 3])
loss = lambda: NN.ce_loss(tiny.forward(xx), yy, 5)[0]
_, dl = NN.ce_loss(tiny.forward(xx), yy, 5); tiny.backward(dl)
errs = []
for p in tiny.params():
    for _ in range(3):
        idx = tuple(r.integers(0, s) for s in p.w.shape); old = p.w[idx]
        p.w[idx] = old + 1e-6; a = loss(); p.w[idx] = old - 1e-6; b = loss(); p.w[idx] = old
        num = (a - b) / 2e-6; errs.append(abs(num - p.g[idx]) / max(1e-8, abs(num) + abs(p.g[idx])))
NN.DT = np.float32
print(f"max relative error analytic vs numeric gradient over {len(errs)} checks: {max(errs):.2e}")
""", "gradcheck")

md(r"""
## 5. Training and optimisation

Two deep models are trained with the same data, augmentation and validation protocol (`train.py`):

1. **DeepFER-Scratch**: random initialisation, up to 20 epochs.
2. **DeepFER-Transfer** (transfer learning): the backbone is first **pre-trained with a self-supervised pretext task**, predicting whether a face was rotated by 0°, 90°, 180° or 270°. Solving it requires learning where eyes, nose and mouth are, without using any emotion label. The pretrained backbone is then transferred: **stage 1** trains only the new emotion head with the backbone frozen; **stage 2** fine-tunes all layers at a lower peak learning rate. (No internet access was available for ImageNet weights; the provided PyTorch script covers that variant on a GPU.)

Optimisation strategy common to both: mini-batches of 64, **AdamW** (decoupled weight decay 0.02), **one-cycle schedule** (linear warm-up for one epoch, cosine decay to 1e-5), class-weighted cross-entropy with label smoothing, and **early stopping** on validation macro-F1 (patience 5) with the best checkpoint restored. Training data is re-augmented every epoch, so the model never sees the same pixels twice.
""")

code(r"""
RUN_TRAINING = False          # set True to retrain from scratch (CPU: ~4 min/epoch)
import train
for m in ["scratch", "ssl", "transfer"]:
    if RUN_TRAINING or not os.path.exists(f"{RUNS}/{m}_history.json"):
        train.run(m)
H = {m: json.load(open(f"{RUNS}/{m}_history.json")) for m in ["scratch", "ssl", "transfer"]}
for m, h in H.items():
    e = h["epochs"]; secs = sum(r["seconds"] for r in e)
    best = max((r for r in e if "val_macro_f1" in r), key=lambda r: r["val_macro_f1"], default=None)
    msg = f"{m:9s}: {len(e):2d} epochs, {secs/60:5.1f} min CPU"
    msg += f", best val macro-F1 {best['val_macro_f1']:.4f} (epoch {best['epoch']})" if best else f", final rotation accuracy {e[-1]['val_rot_acc']:.4f}"
    print(msg)
""", "training")

code(r"""
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
for m, col in [("scratch", "tab:blue"), ("transfer", "tab:orange")]:
    e = pd.DataFrame(H[m]["epochs"])
    axes[0].plot(e.epoch, e.train_loss, "--", color=col, label=f"{m} train"); axes[0].plot(e.epoch, e.val_loss, "-", color=col, label=f"{m} val")
    axes[1].plot(e.epoch, e.train_acc, "--", color=col, label=f"{m} train (augmented)"); axes[1].plot(e.epoch, e.val_acc, "-", color=col, label=f"{m} val")
    axes[2].plot(e.epoch, e.val_macro_f1, "o-", color=col, ms=3, label=m)
    ck = e[e.get("checkpoint", pd.Series(False, index=e.index)).fillna(False).astype(bool)]
    axes[2].scatter(ck.epoch.iloc[-1:], ck.val_macro_f1.iloc[-1:], s=120, facecolors="none", edgecolors=col)
    axes[3].plot(e.epoch, e.lr_end, color=col, label=m)
s = pd.DataFrame(H["ssl"]["epochs"])
for a, t in zip(axes, ["loss", "accuracy", "validation macro-F1 (circle = restored checkpoint)", "learning rate at epoch end"]):
    a.set_title(t, fontsize=10); a.set_xlabel("epoch"); a.legend(fontsize=7)
plt.suptitle("Learning curves", fontweight="bold", y=1.03); plt.tight_layout(); plt.show()
print("self-supervised pretext (rotation) validation accuracy by epoch:", s.val_rot_acc.round(4).tolist())
""", "curves")

md(r"""
**Did transfer learning help?** The self-supervised backbone learned its pretext task well (97% rotation accuracy after 3 epochs). The question is whether that knowledge transfers to emotions. The fairest comparison is convergence speed: how many epochs each model needs to reach a given validation quality.
""")

code(r"""
rows = []
for target in [0.40, 0.45, 0.50, 0.53]:
    r_ = {"target val macro-F1": target}
    for m in ["scratch", "transfer"]:
        e = [x for x in H[m]["epochs"] if x["phase"] == "full"]
        hit = next((k + 1 for k, x in enumerate(e) if x["val_macro_f1"] >= target), None)
        r_[f"{m}: emotion-training epochs needed"] = hit
    rows.append(r_)
display(pd.DataFrame(rows).set_index("target val macro-F1"))
sc = [x["val_macro_f1"] for x in H["scratch"]["epochs"]]; tr_ = [x["val_macro_f1"] for x in H["transfer"]["epochs"] if x["phase"] == "full"]
print(f"after 4 full epochs: scratch {sc[3]:.4f} vs transfer {tr_[3]:.4f} val macro-F1")
print(f"final: scratch {max(sc):.4f} (20 epochs) vs transfer {max(tr_):.4f} (12 epochs + 1 frozen-head epoch)")
""", "convergence")

md(r"""
Self-supervised pre-training gives a clear **head start**: the transferred model reaches the early quality levels in far fewer emotion-training epochs (macro-F1 0.45 after 3 epochs against 8 from scratch), and the gap narrows as training continues. With the CPU budget used here it was fine-tuned for 12 epochs against 20 for the scratch model, and it finishes about four points of macro-F1 lower. The linear probe (frozen backbone, head only) reached only 0.22 macro-F1, which shows rotation features are a good *initialisation* but not a finished emotion representation; full fine-tuning is essential. With an equal epoch budget, or with ImageNet weights on a GPU (script provided), the transfer route is the natural next step.
""")

md(r"""
## 6. Evaluation and validation

All numbers below are on the **held-out test set** (the cleaned official validation folder, 6,480 faces never used for fitting, early stopping or model selection). Model selection used the internal validation split only. Metrics: accuracy, macro-averaged precision / recall / F1 (each class counts equally, the honest view under imbalance) and support-weighted F1.

Two inference-time techniques are also evaluated: **test-time augmentation (TTA)**, averaging predictions of the face and its mirror image, and an **ensemble** averaging the two deep models' probabilities.
""")

code(r"""
import evaluate as EV
E = {}
for m in ["scratch", "transfer"]:
    f = f"{RUNS}/eval_{m}.json"
    E[m] = json.load(open(f)) if os.path.exists(f) else EV.evaluate(m)
P = {m: np.load(f"{RUNS}/{m}_test_probs.npy") for m in E}
P_ens = (P["scratch"] + P["transfer"]) / 2
ens = EV.full_report(yte, P_ens.argmax(1))
bp = np.load(f"{RUNS}/baseline_test_pred.npy"); basef = EV.full_report(yte, bp)
rows = {"HOG+LBP + logistic regression": basef, "DeepFER-Scratch": E["scratch"]["plain"], "DeepFER-Scratch + TTA": E["scratch"]["tta"],
        "DeepFER-Transfer": E["transfer"]["plain"], "DeepFER-Transfer + TTA": E["transfer"]["tta"], "Ensemble (Scratch+Transfer, TTA)": ens}
cmp = pd.DataFrame({k: {m: v[m] for m in ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]} for k, v in rows.items()}).T
display(cmp)

# model selection on the VALIDATION split (not test)
d_val = {m: E[m]["val_tta"]["macro_f1"] for m in E}
Pv = {m: EV.predict(EV.load_model(m), Xva, MEAN, STD, tta=True) for m in E}
d_val["ensemble"] = EV.full_report(yva, ((Pv["scratch"] + Pv["transfer"]) / 2).argmax(1))["macro_f1"]
BEST = max(d_val, key=d_val.get)
print("validation macro-F1 used for selection:", {k: round(v, 4) for k, v in d_val.items()}, "-> selected:", BEST)
P_best = P_ens if BEST == "ensemble" else P[BEST]
R_best = ens if BEST == "ensemble" else E[BEST]["tta"]
""", "evaluation")

code(r"""
pc = pd.DataFrame(R_best["per_class"]).T
pc.loc["macro avg"] = [R_best["macro_precision"], R_best["macro_recall"], R_best["macro_f1"], pc.support.sum()]
pc["support"] = pc["support"].astype(int)
print(f"Selected model: {BEST} | test accuracy {R_best['accuracy']:.4f}")
display(pc)

cm = np.array(R_best["confusion_matrix"]); cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax[0], cbar=False)
sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=ax[1], vmin=0, vmax=1)
for a, t in zip(ax, ["Confusion matrix (counts)", "Confusion matrix (row-normalised = recall)"]):
    a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title(t)
plt.tight_layout(); plt.show()
""", "confusion")

code(r"""
f1s = pd.DataFrame({"HOG+LBP baseline": [basef["per_class"][c]["f1"] for c in CLASSES],
                    "Scratch + TTA": [E["scratch"]["tta"]["per_class"][c]["f1"] for c in CLASSES],
                    "Transfer + TTA": [E["transfer"]["tta"]["per_class"][c]["f1"] for c in CLASSES],
                    "Ensemble": [ens["per_class"][c]["f1"] for c in CLASSES]}, index=CLASSES)
ax = f1s.plot.bar(figsize=(11, 3.8), width=0.8, color=["#bbbbbb", "#4c72b0", "#dd8452", "#55a868"])
ax.set_ylabel("F1 (test)"); ax.set_title("Per-class F1 by model"); ax.set_ylim(0, 1); plt.xticks(rotation=0)
plt.legend(ncol=4, fontsize=8); plt.show()

# confidence analysis: how accuracy changes if the system abstains on low-confidence faces
conf, pred = P_best.max(1), P_best.argmax(1)
th = np.linspace(0.0, 0.9, 19)
cov = [(conf >= t).mean() for t in th]; acc = [(pred[conf >= t] == yte[conf >= t]).mean() for t in th]
bins = np.linspace(0, 1, 11); mids, accs, n_in = [], [], []
for lo, hi in zip(bins[:-1], bins[1:]):
    m_ = (conf >= lo) & (conf < hi)
    if m_.sum() > 20: mids.append(conf[m_].mean()); accs.append((pred[m_] == yte[m_]).mean())
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(th, acc, "o-", label="accuracy on retained faces"); ax[0].plot(th, cov, "s--", label="coverage (share retained)")
ax[0].set_xlabel("minimum confidence to accept a prediction"); ax[0].legend(); ax[0].set_title("Accuracy-coverage trade-off")
ax[1].plot([0, 1], [0, 1], "k:", lw=1); ax[1].plot(mids, accs, "o-"); ax[1].set_xlabel("predicted confidence"); ax[1].set_ylabel("observed accuracy")
ax[1].set_title("Reliability (calibration) curve"); plt.tight_layout(); plt.show()
ece = sum(abs((pred[(conf >= lo) & (conf < hi)] == yte[(conf >= lo) & (conf < hi)]).mean() - conf[(conf >= lo) & (conf < hi)].mean())
          * ((conf >= lo) & (conf < hi)).mean() for lo, hi in zip(bins[:-1], bins[1:]) if ((conf >= lo) & (conf < hi)).sum() > 0)
for t in [0.5, 0.6, 0.7]:
    k = conf >= t; print(f"confidence >= {t}: accuracy {(pred[k] == yte[k]).mean():.4f} on {k.mean():.1%} of faces")
print(f"expected calibration error (10 bins): {ece:.4f}")
""", "per_class_conf")

md(r"""
## 7. Interpretability

### 7.1 Grad-CAM: where does the network look?
Grad-CAM weights each channel of the last convolutional stage by the gradient of the predicted class score and sums them, producing a heat-map of the regions that drove the decision. Because DeepFER ends in global average pooling, the gradient is computed exactly in closed form.
""")

code(r"""
MODEL_FOR_CAM = "transfer" if BEST in ("transfer", "ensemble") else "scratch"
cam_net = EV.load_model(MODEL_FOR_CAM)
pred_cam = P[MODEL_FOR_CAM].argmax(1)
fig, axes = plt.subplots(3, 7, figsize=(14, 6.4))
rng = np.random.default_rng(5)
for ci, c in enumerate(CLASSES):
    ok = np.where((yte == ci) & (pred_cam == ci))[0]
    for r, i in enumerate(rng.choice(ok, 3, replace=False)):
        cam, pr = EV.gradcam(cam_net, to_input(Xte[i:i+1].astype(np.float32), MEAN, STD))
        axes[r, ci].imshow(Xte[i], cmap="gray"); axes[r, ci].imshow(cam[0], cmap="jet", alpha=0.4)
        axes[r, ci].axis("off"); axes[r, ci].set_title(f"{c} {pr[0].max():.0%}", fontsize=9)
plt.suptitle(f"Grad-CAM on correctly classified test faces (DeepFER-{MODEL_FOR_CAM})", fontweight="bold"); plt.tight_layout(); plt.show()
""", "gradcam")

code(r"""
fig, axes = plt.subplots(1, 7, figsize=(14, 2.6))
avg_cams = {}
for ci, c in enumerate(CLASSES):
    ok = np.where((yte == ci) & (pred_cam == ci))[0][:300]
    cams = np.concatenate([EV.gradcam(cam_net, to_input(Xte[ok[j:j+100]].astype(np.float32), MEAN, STD), cls=ci)[0] for j in range(0, len(ok), 100)])
    avg_cams[c] = cams.mean(0)
    axes[ci].imshow(Xte[ok].astype(np.float32).mean(0), cmap="gray"); axes[ci].imshow(avg_cams[c], cmap="jet", alpha=0.45)
    axes[ci].set_title(f"{c} (n={len(ok)})", fontsize=9); axes[ci].axis("off")
plt.suptitle("Class-average Grad-CAM over correctly classified test faces", fontweight="bold", y=1.05); plt.show()
upper = {c: float(a[:22].sum() / a.sum()) for c, a in avg_cams.items()}
print("share of attention in the upper face (eyes/brows, rows 0-21):", {c: f"{v:.0%}" for c, v in upper.items()})
""", "gradcam_avg")

md(r"""
### 7.2 Occlusion sensitivity
A model-agnostic cross-check: a grey 12×12 patch is slid over the face and the drop in the predicted class's probability is recorded. Red regions are those the decision depends on.
""")

code(r"""
fig, axes = plt.subplots(2, 6, figsize=(13, 4.6))
picks = [np.where((yte == CLASSES.index(c)) & (pred_cam == CLASSES.index(c)))[0][2] for c in ["happy", "surprise", "angry", "sad", "fear", "disgust"]]
for k, i in enumerate(picks):
    heat, c, p = EV.occlusion(cam_net, Xte[i], MEAN, STD)
    axes[0, k].imshow(Xte[i], cmap="gray"); axes[0, k].set_title(f"{CLASSES[c]} ({p:.0%})", fontsize=9)
    axes[1, k].imshow(Xte[i], cmap="gray"); axes[1, k].imshow(heat, cmap="RdBu_r", alpha=0.55, vmin=-abs(heat).max(), vmax=abs(heat).max())
for a in axes.ravel(): a.axis("off")
plt.suptitle("Occlusion sensitivity (bottom row: red = hiding this region lowers confidence)", fontweight="bold"); plt.tight_layout(); plt.show()
""", "occlusion")

md(r"""
### 7.3 Error analysis
""")

code(r"""
pred_b = P_best.argmax(1)
off = cm.copy(); np.fill_diagonal(off, 0)
pairs = sorted(((off[i, j], CLASSES[i], CLASSES[j]) for i in range(7) for j in range(7) if i != j), reverse=True)[:6]
display(pd.DataFrame(pairs, columns=["count", "true", "predicted as"]))
wrong = np.where(pred_b != yte)[0]
conf_wrong = wrong[np.argsort(-P_best[wrong].max(1))][:14]
fig, axes = plt.subplots(2, 7, figsize=(13, 4.4))
for a, i in zip(axes.ravel(), conf_wrong):
    a.imshow(Xte[i], cmap="gray"); a.axis("off")
    a.set_title(f"true: {CLASSES[yte[i]]}\npred: {CLASSES[pred_b[i]]} {P_best[i].max():.0%}", fontsize=8)
plt.suptitle("Most confident mistakes", fontweight="bold"); plt.tight_layout(); plt.show()
""", "errors")

md(r"""
The largest single confusion is *sad* predicted as *neutral*, followed by *angry* → *neutral* and *fear* leaking into *sad*, *angry* and *neutral*. *Fear* is the weakest class (recall about 30%): fearful faces share widened eyes with *surprise* and a tense mouth with *angry* and *sad*. The model also leans toward *neutral* (high recall, modest precision), the natural "default" for low-intensity expressions in 48×48 grayscale. Several of the most confident "mistakes" are arguably mislabelled or ambiguous faces, a known property of this crowd-labelled dataset. *Happy* and *surprise* are the most reliable classes because their mouth configuration is distinctive, matching the Grad-CAM evidence (only ~8% of the *happy* attention lies in the upper face, against ~45% for *fear* and *sad*).

## 8. Real-time processing and deployment

The deployable unit is `inference.py → DeepFERPredictor` (weights + normalisation in one `.npz` file). `realtime_demo.py` wraps it in a webcam loop: OpenCV Haar-cascade face detection → 48×48 crop → DeepFER with mirror TTA → temporal smoothing → on-screen label.
""")

code(r"""
from inference import DeepFERPredictor
src_w = f"{RUNS}/{MODEL_FOR_CAM}_weights.npz"
st = dict(np.load(src_w)); st["norm_mean"], st["norm_std"] = MEAN, STD
np.savez(f"{RUNS}/deepfer_weights.npz", **st)
fer = DeepFERPredictor(f"{RUNS}/deepfer_weights.npz", tta=True)
lat = E[MODEL_FOR_CAM]["latency_cpu_1core"]
# end-to-end latency of the deployable predictor (resize + normalise + 2 forward passes for TTA)
crops = [Image.fromarray(Xte[i]).resize((120, 120)) for i in range(50)]
t = time.perf_counter(); [fer.predict_faces([c]) for c in crops]; e2e = (time.perf_counter() - t) / 50 * 1000
print(f"model forward pass, 1 face           : {lat['ms_per_face_single']:.2f} ms  (~{lat['faces_per_second_single']:.0f} faces/s on ONE CPU core)")
print(f"model forward pass, batched (per face): {lat['ms_per_face_batched']:.3f} ms")
print(f"end-to-end predictor incl. TTA        : {e2e:.2f} ms per face -> real-time budget at 30 FPS is 33 ms")
print("weights file:", os.path.getsize(f"{RUNS}/deepfer_weights.npz") / 1e6, "MB")
for i in [0, 1, 2]:
    label, conf, probs = fer.predict_label(Xte[i])
    print(f"face {i}: true={CLASSES[yte[i]]:8s} predicted={label:8s} ({conf:.0%})")
""", "realtime")

md(r"""
## 9. Conclusions

**Results on the held-out, leakage-free test set (6,480 faces)**

| Model | Accuracy | Macro-F1 | Weighted F1 |
|---|---|---|---|
| HOG + LBP features, ANOVA selection, logistic regression | 44.7% | 0.386 | 0.452 |
| DeepFER-Transfer (self-supervised pre-training + fine-tuning), TTA | 59.5% | 0.530 | 0.585 |
| **DeepFER-Scratch, TTA (selected on validation)** | **62.0%** | **0.569** | **0.612** |

**Key findings**

1. **Data quality matters as much as the model.** The archive duplicated the entire dataset; inside it, 1,261 redundant training copies, 45 groups of identical training images with contradictory labels (plus 2 in test), 14 blank images and 542 test images that also appear in training were found and removed. Without the leakage fix, test accuracy would be inflated by faces the model had already memorised.
2. **Learned features beat engineered ones by a wide margin**: +17 points of accuracy and +0.18 macro-F1 over the best HOG+LBP pipeline, with a model of only 0.42 M parameters.
3. **Where the signal lives:** both the engineered-feature ANOVA maps and the CNN's Grad-CAM/occlusion maps agree that the mouth drives *happy*, *surprise* and *disgust*, while *fear* and *sad* depend far more on the eyes and brows.
4. **Reliability is controllable.** Predictions with confidence ≥ 0.6 are about 87% accurate (37% of faces); an application can act only on confident predictions and treat the rest as "uncertain". The reliability curve sits slightly above the diagonal: the model is mildly *under*-confident (an expected side-effect of label smoothing), which is the safer direction for decision-making.
5. **Real-time is comfortably met:** about 4 ms per face for a forward pass on a single CPU core, far inside the 33 ms budget of a 30 FPS video stream, with a 1.7 MB weights file.

**Limitations and next steps.** *Fear* and *sad* remain hard (F1 0.39 and 0.46); *disgust* has only 339 training images. Next steps, in order of expected gain: ImageNet transfer learning on a GPU with longer schedules (script provided), face alignment before cropping, mixup/cutmix, larger ensembles, and re-labelling of the ambiguous images (e.g. FER+ style multi-annotator labels). Before deployment in mental-health or customer-service settings, evaluate fairness across age, gender and skin-tone groups and obtain informed consent for any camera-based emotion analysis.
""")
