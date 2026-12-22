"""
Step 4 - Evaluation, interpretability and latency benchmarking for DeepFER models.

Produces (in OUT/):
  eval_<model>.json      accuracy, macro/weighted precision-recall-F1, per-class report,
                         confusion matrix, with and without test-time augmentation (TTA)
  gradcam helpers        class activation maps on the last conv stage (6x6 -> 48x48)
  occlusion helpers      sensitivity of the predicted class to an 12x12 grey patch
"""
import json, os, time
import numpy as np
from nn import build_deepfer, softmax, DT, GlobalAvgPool
from train import predict, to_input, CLASSES

DATA = os.environ.get("FER_DATA", "fer_work")
OUT = os.environ.get("FER_OUT", "fer_work/runs")


def full_report(y, p, k=7):
    cm = np.zeros((k, k), int)
    np.add.at(cm, (y, p), 1)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    sup = cm.sum(1)
    return {
        "accuracy": float(tp.sum() / cm.sum()),
        "macro_precision": float(prec.mean()), "macro_recall": float(rec.mean()), "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * sup).sum() / sup.sum()),
        "per_class": {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
                          "support": int(sup[i])} for i, c in enumerate(CLASSES)},
        "confusion_matrix": cm.tolist(),
    }


def load_model(name):
    net = build_deepfer(n_out=7)
    net.load(dict(np.load(f"{OUT}/{name}_weights.npz")))
    net.set_train(False)
    return net


def gradcam(net, xb, cls=None):
    """Grad-CAM on the last conv stage. Because the head is GAP -> Dense -> BN -> ReLU -> Dense,
    the gradient of the class logit w.r.t. the pooled features is computed exactly in closed
    form (eval mode: dropout = identity, BN = fixed affine)."""
    gi = next(i for i, l in enumerate(net.layers) if isinstance(l, GlobalAvgPool))
    h = xb
    for l in net.layers[:gi]:
        h = l.forward(h)
    A = h                                               # (N,6,6,256)
    g = A.mean(axis=(1, 2))
    d1, bn, d2 = net.layers[gi + 2], net.layers[gi + 3], net.layers[gi + 5]
    z = g @ d1.W.w + d1.b.w
    a = bn.gamma.w / np.sqrt(bn.rv + bn.eps)
    u = np.maximum((z - bn.rm) * a + bn.beta.w, 0)
    logits = u @ d2.W.w + d2.b.w
    cls = logits.argmax(1) if cls is None else np.full(len(xb), cls)
    dz = d2.W.w[:, cls].T * (u > 0) * a                 # dlogit/dz  (N,128)
    alpha = dz @ d1.W.w.T                               # dlogit/dg  (N,256) = channel weights
    cam = np.maximum((A * alpha[:, None, None, :]).sum(-1), 0)   # (N,6,6)
    cam = cam / (cam.max(axis=(1, 2), keepdims=True) + 1e-8)
    up = np.kron(cam, np.ones((8, 8)))                  # nearest 6->48
    # light smoothing for display
    k = np.ones(5) / 5
    up = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 2, up)
    up = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, up)
    return up / (up.max(axis=(1, 2), keepdims=True) + 1e-8), softmax(logits)


def occlusion(net, x_img, mean, std, patch=12, stride=4):
    """Drop in predicted-class probability when a grey patch hides each face region."""
    base = to_input(x_img[None].astype(np.float32), mean, std)
    p0 = softmax(net.forward(base))[0]; c = int(p0.argmax())
    pos = list(range(0, 48 - patch + 1, stride))
    batch = []
    for y0 in pos:
        for x0 in pos:
            im = x_img.astype(np.float32).copy(); im[y0:y0 + patch, x0:x0 + patch] = 128
            batch.append(im)
    pb = softmax(net.forward(to_input(np.stack(batch), mean, std)))[:, c]
    heat = np.zeros((48, 48)); cnt = np.zeros((48, 48)); k = 0
    for y0 in pos:
        for x0 in pos:
            heat[y0:y0 + patch, x0:x0 + patch] += p0[c] - pb[k]; cnt[y0:y0 + patch, x0:x0 + patch] += 1; k += 1
    return heat / np.maximum(cnt, 1), c, float(p0[c])


def latency(net, mean, std, n=200):
    x = to_input(np.random.randint(0, 255, (1, 48, 48)).astype(np.float32), mean, std)
    for _ in range(10):
        net.forward(x)
    t = time.perf_counter()
    for _ in range(n):
        net.forward(x)
    single = (time.perf_counter() - t) / n * 1000
    xb = to_input(np.random.randint(0, 255, (256, 48, 48)).astype(np.float32), mean, std)
    t = time.perf_counter(); net.forward(xb); batch = (time.perf_counter() - t) / 256 * 1000
    return {"ms_per_face_single": round(single, 2), "ms_per_face_batched": round(batch, 3),
            "faces_per_second_single": round(1000 / single, 1)}


def evaluate(name):
    d = np.load(f"{DATA}/clean.npz")
    mean, std = float(d["mean"]), float(d["std"])
    net = load_model(name)
    res = {"model": name}
    for tta in (False, True):
        P = predict(net, d["Xte"], mean, std, tta=tta)
        res["tta" if tta else "plain"] = full_report(d["yte"], P.argmax(1))
        if tta:
            np.save(f"{OUT}/{name}_test_probs.npy", P)
    Pv = predict(net, d["Xva"], mean, std, tta=True)
    res["val_tta"] = {k: v for k, v in full_report(d["yva"], Pv.argmax(1)).items() if k != "per_class"}
    res["latency_cpu_1core"] = latency(net, mean, std)
    json.dump(res, open(f"{OUT}/eval_{name}.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    import sys
    for n in sys.argv[1:]:
        r = evaluate(n)
        print(n, "plain", round(r["plain"]["accuracy"], 4), round(r["plain"]["macro_f1"], 4),
              "| TTA", round(r["tta"]["accuracy"], 4), round(r["tta"]["macro_f1"], 4), r["latency_cpu_1core"])
