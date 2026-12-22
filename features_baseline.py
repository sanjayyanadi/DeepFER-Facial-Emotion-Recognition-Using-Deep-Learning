"""
Step 2 - Feature engineering & selection baseline (classical computer vision).

Hand-crafted descriptors computed in NumPy:
  * HOG  - histograms of oriented gradients (8x8 cells, 9 bins, 2x2 block L2-Hys norm) -> 900 dims
           captures the shape of brows, eyes, mouth and wrinkles
  * LBP  - uniform local binary patterns (59 codes) pooled over a 6x6 grid              -> 2124 dims
           captures micro-texture (teeth, furrows, skin folds)
Feature selection: standardisation -> ANOVA F-test SelectKBest (k tuned on validation)
Classifier       : multinomial logistic regression with balanced class weights
The ANOVA scores are also mapped back onto the 6x6 face grid to show WHICH facial regions
carry the most emotion information (interpretability of engineered features).
"""
import json, os, time
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score

DATA = os.environ.get("FER_DATA", "fer_work")


def hog(X, cell=8, bins=9):
    X = X.astype(np.float32)
    gx = np.zeros_like(X); gy = np.zeros_like(X)
    gx[:, :, 1:-1] = X[:, :, 2:] - X[:, :, :-2]
    gy[:, 1:-1, :] = X[:, 2:, :] - X[:, :-2, :]
    mag = np.hypot(gx, gy)
    ang = (np.rad2deg(np.arctan2(gy, gx)) % 180) / (180 / bins)
    b0 = np.floor(ang).astype(int) % bins; w1 = ang - np.floor(ang); b1 = (b0 + 1) % bins
    N, H, W = X.shape; ch, cw = H // cell, W // cell
    hist = np.zeros((N, ch, cw, bins), np.float32)
    cy = np.arange(H) // cell; cx = np.arange(W) // cell
    ci = np.broadcast_to(cy[:, None], (H, W)); cj = np.broadcast_to(cx[None, :], (H, W))
    n_idx = np.arange(N)[:, None, None]
    np.add.at(hist, (n_idx, ci[None], cj[None], b0), mag * (1 - w1))
    np.add.at(hist, (n_idx, ci[None], cj[None], b1), mag * w1)
    blocks = []
    for i in range(ch - 1):
        for j in range(cw - 1):
            v = hist[:, i:i + 2, j:j + 2, :].reshape(N, -1)
            v = v / np.sqrt((v ** 2).sum(1, keepdims=True) + 1e-6)
            v = np.minimum(v, 0.2)
            v = v / np.sqrt((v ** 2).sum(1, keepdims=True) + 1e-6)
            blocks.append(v)
    return np.concatenate(blocks, 1)


def _uniform_map():
    m = np.full(256, 58)
    k = 0
    for c in range(256):
        b = [(c >> i) & 1 for i in range(8)]
        if sum(b[i] != b[(i + 1) % 8] for i in range(8)) <= 2:
            m[c] = k; k += 1
    return m


UMAP = _uniform_map()


def lbp(X, grid=6):
    X = X.astype(np.int16)
    c = X[:, 1:-1, 1:-1]
    offs = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    code = np.zeros(c.shape, np.int32)
    for k, (dy, dx) in enumerate(offs):
        nb = X[:, 1 + dy:X.shape[1] - 1 + dy, 1 + dx:X.shape[2] - 1 + dx]
        code |= ((nb >= c).astype(np.int32) << k)
    u = UMAP[code]                       # (N,46,46)
    N, H, W = u.shape
    edges = np.linspace(0, H, grid + 1).astype(int)
    feats = []
    for i in range(grid):
        for j in range(grid):
            patch = u[:, edges[i]:edges[i + 1], edges[j]:edges[j + 1]].reshape(N, -1)
            h = np.zeros((N, 59), np.float32)
            np.add.at(h, (np.arange(N)[:, None], patch), 1)
            feats.append(h / patch.shape[1])
    return np.concatenate(feats, 1)


def extract(X, bs=2000):
    return np.concatenate([np.concatenate([hog(X[i:i + bs]), lbp(X[i:i + bs])], 1)
                           for i in range(0, len(X), bs)])


def main():
    t0 = time.time()
    d = np.load(f"{DATA}/clean.npz")
    Ftr, Fva, Fte = extract(d["Xtr"]), extract(d["Xva"]), extract(d["Xte"])
    ytr, yva, yte = d["ytr"], d["yva"], d["yte"]
    print("features", Ftr.shape, round(time.time() - t0, 1), "s", flush=True)
    sc = StandardScaler().fit(Ftr)
    Ftr, Fva, Fte = sc.transform(Ftr), sc.transform(Fva), sc.transform(Fte)
    F, _ = f_classif(Ftr, ytr)
    F = np.nan_to_num(F)
    res = {"n_features": int(Ftr.shape[1]), "selection": []}
    best = None
    for k in [300, 800, 1500, 3024]:
        sel = SelectKBest(f_classif, k=min(k, Ftr.shape[1])).fit(Ftr, ytr)
        clf = LogisticRegression(max_iter=300, C=0.05, class_weight="balanced")
        clf.fit(sel.transform(Ftr), ytr)
        p = clf.predict(sel.transform(Fva))
        r = {"k": k, "val_acc": accuracy_score(yva, p), "val_macro_f1": f1_score(yva, p, average="macro")}
        res["selection"].append(r); print(r, flush=True)
        if best is None or r["val_macro_f1"] > best[0]["val_macro_f1"]:
            best = (r, sel, clf)
    r, sel, clf = best
    pte = clf.predict(sel.transform(Fte))
    res["best_k"] = r["k"]
    res["test"] = {"acc": accuracy_score(yte, pte), "macro_f1": f1_score(yte, pte, average="macro"),
                   "per_class_f1": f1_score(yte, pte, average=None).tolist()}
    # regional importance: mean ANOVA F per spatial cell (HOG blocks 5x5, LBP cells 6x6)
    hogF = F[:900].reshape(5, 5, 36).mean(2)
    lbpF = F[900:].reshape(6, 6, 59).mean(2)
    res["hog_region_F"] = hogF.tolist(); res["lbp_region_F"] = lbpF.tolist()
    res["hog_vs_lbp_mean_F"] = {"hog": float(F[:900].mean()), "lbp": float(F[900:].mean())}
    res["seconds"] = round(time.time() - t0, 1)
    np.save(f"{DATA}/runs/baseline_test_pred.npy", pte)
    json.dump(res, open(f"{DATA}/runs/baseline.json", "w"), indent=1)
    print(json.dumps(res["test"]), res["seconds"])


if __name__ == "__main__":
    main()
