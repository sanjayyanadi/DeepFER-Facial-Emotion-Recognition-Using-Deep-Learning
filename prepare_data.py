"""
Step 1 - Data integrity audit and cleaning for the Face Emotion Recognition dataset.

Input : raw_train.npz / raw_validation.npz (48x48 grayscale images read from the zip)
Output: clean.npz with train / val / test splits + audit.json describing every removal.

Cleaning rules (applied in this order)
  1. The archive ships the dataset twice (images/ and images/images/). Byte-identical,
     so only one copy is used.
  2. Near-blank images (pixel std < 5) carry no facial information -> removed.
  3. Exact pixel duplicates inside a split: if all copies share a label keep one;
     if copies carry conflicting labels the whole group is dropped (label noise).
  4. Train/test leakage: any test image whose pixels also appear in train is removed
     from the test set, so the test score is measured on genuinely unseen faces.
  5. The cleaned official "train" folder is split 90/10 (stratified) into train/val for
     early stopping & tuning; the official "validation" folder is the held-out TEST set.
"""
import hashlib, json, sys
import numpy as np

CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
src = sys.argv[1] if len(sys.argv) > 1 else "fer_work"


def md5s(X):
    return np.array([hashlib.md5(x.tobytes()).hexdigest() for x in X])


def clean_split(X, y, name, audit):
    n0 = len(X)
    std = X.reshape(len(X), -1).std(1)
    keep = std >= 5
    audit[name] = {"raw": int(n0), "near_blank_removed": int((~keep).sum())}
    X, y = X[keep], y[keep]
    h = md5s(X)
    order = {}
    for i, k in enumerate(h):
        order.setdefault(k, []).append(i)
    keep_idx, dup_removed, conflict_removed, conflict_groups = [], 0, 0, 0
    for k, idx in order.items():
        labels = set(y[idx].tolist())
        if len(labels) > 1:
            conflict_removed += len(idx); conflict_groups += 1
        else:
            keep_idx.append(idx[0]); dup_removed += len(idx) - 1
    keep_idx = np.array(sorted(keep_idx))
    audit[name].update({"duplicate_copies_removed": int(dup_removed),
                        "conflicting_label_groups": int(conflict_groups),
                        "conflicting_label_images_removed": int(conflict_removed)})
    return X[keep_idx], y[keep_idx], h[keep_idx]


def main():
    tr = np.load(f"{src}/raw_train.npz"); te = np.load(f"{src}/raw_validation.npz")
    audit = {"note": "images/ and images/images/ folders are byte-identical copies; one copy used"}
    Xtr, ytr, htr = clean_split(tr["X"], tr["y"], "train", audit)
    Xte, yte, hte = clean_split(te["X"], te["y"], "test", audit)
    leak = np.isin(hte, htr)
    audit["test"]["train_overlap_removed"] = int(leak.sum())
    Xte, yte = Xte[~leak], yte[~leak]
    # stratified 90/10 train/val split
    rng = np.random.default_rng(42)
    val_idx = []
    for c in range(len(CLASSES)):
        idx = np.where(ytr == c)[0]
        rng.shuffle(idx)
        val_idx += idx[: int(round(0.10 * len(idx)))].tolist()
    val_mask = np.zeros(len(ytr), bool); val_mask[val_idx] = True
    Xva, yva = Xtr[val_mask], ytr[val_mask]
    Xtr, ytr = Xtr[~val_mask], ytr[~val_mask]
    audit["final"] = {
        s: {"n": int(len(y)), "per_class": dict(zip(CLASSES, np.bincount(y, minlength=7).tolist()))}
        for s, y in [("train", ytr), ("val", yva), ("test", yte)]}
    mean, std = float(Xtr.mean() / 255), float(Xtr.std() / 255)
    audit["normalisation"] = {"mean": mean, "std": std}
    np.savez_compressed(f"{src}/clean.npz", Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte,
                        mean=mean, std=std)
    json.dump(audit, open(f"{src}/audit.json", "w"), indent=2)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
