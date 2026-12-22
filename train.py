"""
DeepFER training script (NumPy engine).

  python train.py scratch   -> CNN trained from random initialisation
  python train.py ssl       -> self-supervised rotation pre-training (pretext task, no labels)
  python train.py transfer  -> transfer learning: load the SSL backbone, train the new head with
                               the backbone frozen, then fine-tune the whole network at a lower LR

Training strategy: mini-batches of 64, AdamW, one-cycle LR (linear warm-up + cosine decay),
class-weighted cross-entropy with label smoothing, on-the-fly augmentation,
early stopping on validation macro-F1 with best-checkpoint restore.
"""
import json, os, sys, time
import numpy as np
from PIL import Image
from nn import (build_deepfer, ce_loss, softmax, AdamW, DT, GlobalAvgPool, Sequential)

CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
DATA = os.environ.get("FER_DATA", "fer_work")
OUT = os.environ.get("FER_OUT", "fer_work/runs")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- augmentation
def augment(batch, rng):
    """Random affine (rotation +-12deg, scale 0.9-1.1, shift +-4px), horizontal flip,
    brightness/contrast jitter and random erasing. batch: uint8 (N,48,48)."""
    out = np.empty(batch.shape, np.float32)
    for i, img in enumerate(batch):
        ang = np.deg2rad(rng.uniform(-12, 12)); s = rng.uniform(0.9, 1.1)
        tx, ty = rng.uniform(-4, 4, 2)
        flip = rng.random() < 0.5
        c, sn = np.cos(ang) / s, np.sin(ang) / s
        cx = cy = 23.5
        # inverse affine map for PIL: output (x,y) <- input (a x + b y + c, d x + e y + f)
        a, b, d, e = c, sn, -sn, c
        if flip:
            a, d = -a, -d
        cc = cx - a * cx - b * cy - tx
        ff = cy - d * cx - e * cy - ty
        im = Image.fromarray(img).transform((48, 48), Image.AFFINE, (a, b, cc, d, e, ff),
                                            resample=Image.BILINEAR, fillcolor=int(img.mean()))
        x = np.asarray(im, np.float32)
        x = (x - x.mean()) * rng.uniform(0.8, 1.2) + x.mean() + rng.uniform(-20, 20)
        if rng.random() < 0.25:                      # random erasing (occlusion robustness)
            h, w = rng.integers(8, 17, 2); y0, x0 = rng.integers(0, 48 - h), rng.integers(0, 48 - w)
            x[y0:y0 + h, x0:x0 + w] = rng.uniform(0, 255)
        out[i] = np.clip(x, 0, 255)
    return out


def to_input(xf, mean, std):
    return (((xf / 255.0) - mean) / std).astype(DT)[..., None]


# ---------------------------------------------------------------- helpers
def macro_metrics(y, p, k=7):
    cm = np.zeros((k, k), int)
    np.add.at(cm, (y, p), 1)
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(k), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(k), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    return {"acc": float(tp.sum() / cm.sum()), "macro_f1": float(f1.mean()),
            "macro_precision": float(prec.mean()), "macro_recall": float(rec.mean())}, cm


def predict(net, X, mean, std, bs=256, tta=False):
    net.set_train(False)
    probs = []
    for i in range(0, len(X), bs):
        xb = to_input(X[i:i + bs].astype(np.float32), mean, std)
        p = softmax(net.forward(xb))
        if tta:                                         # test-time augmentation: mirror image
            p = 0.5 * (p + softmax(net.forward(xb[:, :, ::-1, :].copy())))
        probs.append(p)
    return np.concatenate(probs)


def lr_at(step, total, peak, warm):
    if step < warm:
        return peak * (0.1 + 0.9 * step / warm)
    t = (step - warm) / max(1, total - warm)
    return 1e-5 + 0.5 * (peak - 1e-5) * (1 + np.cos(np.pi * t))


def split_at_gap(net):
    gi = next(i for i, l in enumerate(net.layers) if isinstance(l, GlobalAvgPool))
    return gi


# ---------------------------------------------------------------- training loop
def run(mode):
    d = np.load(f"{DATA}/clean.npz")
    Xtr, ytr, Xva, yva = d["Xtr"], d["ytr"], d["Xva"], d["yva"]
    mean, std = float(d["mean"]), float(d["std"])
    rng = np.random.default_rng(7)
    cfg = dict(scratch=dict(epochs=20, peak=3e-3, bs=64, patience=5, wd=0.02, smooth=0.1),
               ssl=dict(epochs=3, peak=3e-3, bs=64, wd=0.02),
               transfer=dict(head_epochs=1, epochs=12, peak=1.5e-3, head_peak=3e-3, bs=64,
                             patience=5, wd=0.02, smooth=0.1))[mode]
    n_out = 4 if mode == "ssl" else 7
    net = build_deepfer(n_out=n_out, seed=0 if mode != "transfer" else 1)
    # class weights: inverse-sqrt frequency, normalised to mean 1 (counteracts 'disgust' scarcity)
    cnt = np.bincount(ytr, minlength=7).astype(float)
    cw = (cnt.max() / cnt) ** 0.5; cw = (cw / (cw * cnt).sum() * cnt.sum()).astype(DT)
    hist = {"config": cfg, "class_weights": cw.tolist(), "epochs": []}
    gi = split_at_gap(net)

    if mode == "transfer":                           # load self-supervised backbone
        st = dict(np.load(f"{OUT}/ssl_weights.npz"))
        ssl_net = build_deepfer(n_out=4)
        ssl_net.load(st)
        for i in range(gi):                          # copy conv backbone only, new head
            for p_dst, p_src in zip(net.layers[i].params(), ssl_net.layers[i].params()):
                p_dst.w[...] = p_src.w
            if hasattr(ssl_net.layers[i], "rm"):
                net.layers[i].rm, net.layers[i].rv = ssl_net.layers[i].rm.copy(), ssl_net.layers[i].rv.copy()

    phases = []
    if mode == "transfer":
        phases.append(("head", cfg["head_epochs"], cfg["head_peak"]))
    phases.append(("full", cfg["epochs"], cfg["peak"]))

    best, best_state, bad, ep_global = -1, None, 0, 0
    nb = len(Xtr) // cfg["bs"]
    for phase, epochs, peak in phases:
        frozen = phase == "head"
        for i, l in enumerate(net.layers):
            for p in l.params():
                p.frozen = frozen and i < gi
        opt = AdamW(net.params(), lr=peak, wd=cfg["wd"])
        total, warm = epochs * nb, (nb if phase == "full" else nb // 4)
        step = 0
        for ep in range(epochs):
            t0 = time.time(); perm = rng.permutation(len(Xtr)); losses = []; correct = 0
            net.set_train(True)
            if frozen:
                for l in net.layers[:gi]:
                    l.train = False                  # frozen backbone: inference mode, no caches
            for b in range(nb):
                idx = perm[b * cfg["bs"]:(b + 1) * cfg["bs"]]
                xb = to_input(augment(Xtr[idx], rng), mean, std)
                if mode == "ssl":                    # pretext: predict rotation 0/90/180/270
                    yb = rng.integers(0, 4, len(idx))
                    xb = np.stack([np.rot90(x, k) for x, k in zip(xb, yb)]).copy()
                else:
                    yb = ytr[idx]
                opt.lr = lr_at(step, total, peak, warm); step += 1
                opt.zero_grad()
                if frozen:
                    h = xb
                    for l in net.layers[:gi]:
                        h = l.forward(h)
                    for l in net.layers[gi:]:
                        h = l.forward(h)
                    loss, dl = ce_loss(h, yb, n_out, cw, cfg.get("smooth", 0))
                    for l in reversed(net.layers[gi:]):
                        dl = l.backward(dl)
                    logits = h
                else:
                    logits = net.forward(xb)
                    loss, dl = ce_loss(logits, yb, n_out, None if mode == "ssl" else cw,
                                       cfg.get("smooth", 0))
                    net.backward(dl)
                opt.step()
                losses.append(loss); correct += int((logits.argmax(1) == yb).sum())
                if b % 100 == 0:
                    print(f"  [{mode}/{phase}] ep{ep + 1} batch {b}/{nb} loss {np.mean(losses[-100:]):.4f}", flush=True)
            rec = {"epoch": ep_global + 1, "phase": phase, "train_loss": float(np.mean(losses)),
                   "train_acc": correct / (nb * cfg["bs"]), "lr_end": float(opt.lr),
                   "seconds": round(time.time() - t0, 1)}
            if mode == "ssl":
                net.set_train(False)
                k = rng.integers(0, 4, len(Xva))
                xv = np.stack([np.rot90(to_input(x[None].astype(np.float32), mean, std)[0], kk)
                               for x, kk in zip(Xva, k)])
                pv = np.concatenate([net.forward(xv[i:i + 256]).argmax(1) for i in range(0, len(xv), 256)])
                rec["val_rot_acc"] = float((pv == k).mean())
                np.savez(f"{OUT}/ssl_weights.npz", **net.state())
            else:
                pv = predict(net, Xva, mean, std)
                vl, _ = ce_loss(np.log(pv + 1e-8), yva, 7)
                m, _ = macro_metrics(yva, pv.argmax(1))
                rec.update({"val_loss": vl, "val_acc": m["acc"], "val_macro_f1": m["macro_f1"]})
                if m["macro_f1"] > best:
                    best, bad = m["macro_f1"], 0
                    best_state = {k: v.copy() for k, v in net.state().items()}
                    np.savez(f"{OUT}/{mode}_weights.npz", **best_state)
                    rec["checkpoint"] = True
                else:
                    bad += 1
            hist["epochs"].append(rec); ep_global += 1
            print(json.dumps(rec), flush=True)
            json.dump(hist, open(f"{OUT}/{mode}_history.json", "w"), indent=1)
            if phase == "full" and mode != "ssl" and bad >= cfg["patience"]:
                print("early stopping", flush=True); hist["early_stopped_at"] = ep_global
                break
    json.dump(hist, open(f"{OUT}/{mode}_history.json", "w"), indent=1)


if __name__ == "__main__":
    run(sys.argv[1])
