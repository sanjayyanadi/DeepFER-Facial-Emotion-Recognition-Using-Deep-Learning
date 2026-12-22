"""
OPTIONAL - ImageNet transfer learning on a GPU (PyTorch / torchvision).

This script was NOT executed in the delivery environment (it had no GPU, no PyTorch and no
internet access to download ImageNet weights). It reproduces the same data hygiene and
evaluation protocol as the NumPy pipeline so results are directly comparable. Run it in
Colab / Azure ML / any CUDA machine:

    pip install torch torchvision scikit-learn
    python gpu_transfer_learning_pytorch.py --data clean.npz --epochs 30

Recipe: ResNet-18 pre-trained on ImageNet, grayscale replicated to 3 channels, 48 -> 96 px,
stage 1 = train new head with frozen backbone (3 epochs), stage 2 = fine-tune all layers with
discriminative learning rates, AdamW + OneCycle, label smoothing, class weights, mixed precision.
Expect it to outperform the CPU-trained NumPy model; verify on the same cleaned test split.
"""
import argparse
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms
from sklearn.metrics import classification_report, f1_score

CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']


def loaders(path, bs):
    d = np.load(path)
    def ds(X, y):
        return TensorDataset(torch.tensor(X[:, None], dtype=torch.uint8), torch.tensor(y, dtype=torch.long))
    return (DataLoader(ds(d["Xtr"], d["ytr"]), bs, shuffle=True, num_workers=2, drop_last=True),
            DataLoader(ds(d["Xva"], d["yva"]), 512), DataLoader(ds(d["Xte"], d["yte"]), 512), d["ytr"])


AUG = transforms.Compose([transforms.RandomResizedCrop(96, scale=(0.8, 1.0)), transforms.RandomHorizontalFlip(),
                          transforms.RandomRotation(12), transforms.ColorJitter(0.3, 0.3)])


def prep(x, train):
    x = x.float() / 255.0
    x = AUG(x) if train else F.interpolate(x, size=96, mode="bilinear", align_corners=False)
    x = x.repeat(1, 3, 1, 1)
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device)[None, :, None, None]
    return (x - mean) / std


@torch.no_grad()
def evaluate(model, dl, dev, tta=True):
    model.eval(); P, Y = [], []
    for x, y in dl:
        x = prep(x.to(dev), False)
        p = model(x).softmax(1)
        if tta:
            p = 0.5 * (p + model(torch.flip(x, dims=[3])).softmax(1))
        P.append(p.cpu()); Y.append(y)
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    return P.argmax(1), Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="clean.npz"); ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=128)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va, te, ytr = loaders(a.data, a.bs)
    cnt = np.bincount(ytr, minlength=7); cw = (cnt.max() / cnt) ** 0.5
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw / cw.mean(), dtype=torch.float, device=dev), label_smoothing=0.1)
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(512, 7))
    model.to(dev)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    best, best_state = -1, None
    # stage 1: frozen backbone, train head
    for p in model.parameters(): p.requires_grad = False
    for p in model.fc.parameters(): p.requires_grad = True
    stages = [(3, torch.optim.AdamW(model.fc.parameters(), 3e-3, weight_decay=1e-4)), (a.epochs, None)]
    for epochs, opt in stages:
        if opt is None:  # stage 2: unfreeze, discriminative learning rates
            for p in model.parameters(): p.requires_grad = True
            backbone = [p for n, p in model.named_parameters() if not n.startswith("fc")]
            opt = torch.optim.AdamW([{"params": backbone, "lr": 3e-4}, {"params": model.fc.parameters(), "lr": 1e-3}],
                                    weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups],
                                                    total_steps=epochs * len(tr))
        for ep in range(epochs):
            model.train()
            for x, y in tr:
                x, y = prep(x.to(dev), True), y.to(dev)
                with torch.autocast(device_type=dev, enabled=dev == "cuda"):
                    loss = crit(model(x), y)
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            p, y = evaluate(model, va, dev)
            f1 = f1_score(y, p, average="macro")
            print(f"epoch {ep + 1}: val acc {(p == y).mean():.4f} macro-F1 {f1:.4f}")
            if f1 > best:
                best, best_state = f1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    p, y = evaluate(model, te, dev)
    print(classification_report(y, p, target_names=CLASSES, digits=4))
    torch.save(model.state_dict(), "deepfer_resnet18_transfer.pt")


if __name__ == "__main__":
    main()
