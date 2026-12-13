"""Train the two digit models shown on the project page, and export them.

    python train/mnist.py --data data/mnist --out docs

The MLP is the 2023 college project, kept as it was (two hidden layers of
128, dropout 0.2, Adam, 10 epochs, no augmentation). The CNN is the fix for
everything its README listed as wrong with it: a convolutional model,
augmentation that looks like real handwriting, and a learning-rate schedule.

Both are judged on the MNIST test set and on a "messy" copy of it: the same
10,000 digits shifted, turned, resized and thickened, the way digits drawn
on a phone or with a mouse come out. That copy is fixed by a seed, so the
numbers on the page can be reproduced.
"""

import argparse
import gzip
import json
import math
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_x": "train-images-idx3-ubyte.gz",
    "train_y": "train-labels-idx1-ubyte.gz",
    "test_x": "t10k-images-idx3-ubyte.gz",
    "test_y": "t10k-labels-idx1-ubyte.gz",
}


def load(data: Path):
    data.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, name in FILES.items():
        path = data / name
        if not path.exists():
            print("downloading", name)
            urllib.request.urlretrieve(MIRROR + name, path)
        raw = gzip.open(path).read()
        if key.endswith("_x"):
            n, rows, cols = struct.unpack(">III", raw[4:16])
            out[key] = np.frombuffer(raw, np.uint8, offset=16).reshape(n, rows, cols)
        else:
            out[key] = np.frombuffer(raw, np.uint8, offset=8)
    return out


# The models -----------------------------------------------------------------


class MLP(nn.Module):
    """The 2023 model, layer for layer."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 128)
        self.out = nn.Linear(128, 10)
        self.drop = nn.Dropout(0.2)

    def forward(self, x):
        x = x.flatten(1)
        x = self.drop(F.relu(self.fc1(x)))
        x = self.drop(F.relu(self.fc2(x)))
        return self.out(x)


class CNN(nn.Module):
    """Small enough to run in a browser in a few milliseconds."""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.c3 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc = nn.Linear(64 * 7 * 7, 128)
        self.out = nn.Linear(128, 10)
        self.drop = nn.Dropout(0.3)

    def features(self, x):
        x = F.relu(self.c1(x))
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = F.max_pool2d(F.relu(self.c3(x)), 2)
        return F.relu(self.fc(x.flatten(1)))

    def forward(self, x):
        return self.out(self.drop(self.features(x)))


# Augmentation ---------------------------------------------------------------


def messy(x, gen, strength=1.0):
    """Shift, turn, resize and re-ink a batch of digits (N,1,28,28 in 0..1)."""
    n = x.shape[0]
    r = lambda lo, hi: torch.empty(n).uniform_(lo, hi, generator=gen)
    angle = r(-18, 18) * strength * math.pi / 180
    scale = 1 + r(-0.22, 0.12) * strength
    shear = r(-0.25, 0.25) * strength
    tx, ty = r(-0.22, 0.22) * strength, r(-0.22, 0.22) * strength
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([
        torch.stack([cos, -sin + shear, tx], 1),
        torch.stack([sin, cos, ty], 1),
    ], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
    # Thicker or thinner strokes, as pens and fingers differ.
    ink = torch.rand(n, generator=gen)
    thick = F.max_pool2d(x, 3, 1, 1)
    thin = -F.max_pool2d(-x, 3, 1, 1)
    w = lambda m: m.float().view(n, 1, 1, 1)
    x = x * w((ink >= 0.25) & (ink < 0.8)) + thick * w(ink >= 0.8) + thin * w(ink < 0.25)
    return x.clamp(0, 1)


# Training -------------------------------------------------------------------


def run(model, tx, ty, vx, vy, epochs, augment, schedule, gen, batch=128, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = epochs * math.ceil(len(tx) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps) if schedule else None
    history = []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(tx), generator=gen)
        total, seen, t0 = 0.0, 0, time.time()
        for i in range(0, len(tx), batch):
            idx = order[i:i + batch]
            xb, yb = tx[idx], ty[idx]
            if augment:
                xb = messy(xb, gen)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05 if augment else 0.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched:
                sched.step()
            total += loss.item() * len(idx)
            seen += len(idx)
        acc = accuracy(model, vx, vy)
        history.append({"epoch": epoch + 1, "loss": round(total / seen, 4), "val_acc": round(acc, 4)})
        print(f"  epoch {epoch + 1:2d}  loss {total / seen:.4f}  val {acc:.4f}  {time.time() - t0:.0f}s")
    return history


@torch.no_grad()
def predict(model, x, batch=1000):
    model.eval()
    return torch.cat([F.softmax(model(x[i:i + batch]), 1) for i in range(0, len(x), batch)])


def accuracy(model, x, y):
    return (predict(model, x).argmax(1) == y).float().mean().item()


def confusion(pred, y):
    m = np.zeros((10, 10), int)
    np.add.at(m, (y.numpy(), pred.numpy()), 1)
    return m


# Export ---------------------------------------------------------------------


def export(model, layers, path: Path):
    """Weights as little-endian float16, one after another, and their shapes."""
    blobs, spec, offset = [], [], 0
    sd = model.state_dict()
    for name in layers:
        w = sd[name].detach().cpu().numpy().astype("<f2")
        blobs.append(w.tobytes())
        spec.append({"name": name, "shape": list(w.shape), "offset": offset})
        offset += w.size
    path.with_suffix(".bin").write_bytes(b"".join(blobs))
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/mnist"))
    ap.add_argument("--out", type=Path, default=Path("docs"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    d = load(args.data)
    to_t = lambda a: torch.from_numpy(a.astype(np.float32) / 255).unsqueeze(1)
    x, y = to_t(d["train_x"]), torch.from_numpy(d["train_y"].astype(np.int64))
    tx, ty, vx, vy = x[:55000], y[:55000], x[55000:], y[55000:]
    test_x, test_y = to_t(d["test_x"]), torch.from_numpy(d["test_y"].astype(np.int64))
    messy_x = messy(test_x, torch.Generator().manual_seed(1234))

    results = {"models": {}}
    out = args.out
    (out / "model").mkdir(parents=True, exist_ok=True)

    plans = [
        ("mlp", MLP(), 10, False, False, ["fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias", "out.weight", "out.bias"]),
        ("cnn", CNN(), args.epochs, True, True, ["c1.weight", "c1.bias", "c2.weight", "c2.bias", "c3.weight", "c3.bias", "fc.weight", "fc.bias", "out.weight", "out.bias"]),
    ]
    for name, model, epochs, augment, schedule, layers in plans:
        print(name)
        t0 = time.time()
        hist = run(model, tx, ty, vx, vy, epochs, augment, schedule, gen)
        p_clean, p_messy = predict(model, test_x), predict(model, messy_x)
        pred = p_clean.argmax(1)
        cm = confusion(pred, test_y)
        prec = (cm.diagonal() / cm.sum(0).clip(1)).round(4).tolist()
        rec = (cm.diagonal() / cm.sum(1).clip(1)).round(4).tolist()
        results["models"][name] = {
            "params": sum(p.numel() for p in model.parameters()),
            "epochs": epochs,
            "train_seconds": round(time.time() - t0),
            "history": hist,
            "test_acc": round((pred == test_y).float().mean().item(), 4),
            "messy_acc": round((p_messy.argmax(1) == test_y).float().mean().item(), 4),
            "confusion": cm.tolist(),
            "precision": prec,
            "recall": rec,
            "layers": export(model, layers, out / "model" / name),
        }
        print(f"  test {results['models'][name]['test_acc']}  messy {results['models'][name]['messy_acc']}")
        if name == "cnn":
            cnn, cnn_pred, cnn_conf = model, pred, p_clean

    # The CNN's mistakes: the ones it was surest of first.
    wrong = (cnn_pred != test_y).nonzero().flatten()
    conf = cnn_conf[wrong].max(1).values
    wrong = wrong[conf.argsort(descending=True)][:48]
    results["mistakes"] = [
        {"i": int(i), "label": int(test_y[i]), "pred": int(cnn_pred[i]), "p": round(float(cnn_conf[i].max()), 3),
         "second": int(cnn_conf[i].argsort(descending=True)[1])} for i in wrong
    ]
    (out / "model" / "mistakes.bin").write_bytes(d["test_x"][wrong.numpy()].tobytes())

    # What the CNN has learnt, flattened to two dimensions: a PCA of its
    # 128-number description of 2,000 test digits.
    with torch.no_grad():
        cnn.eval()
        feats = cnn.features(test_x[:2000]).numpy()
    feats = feats - feats.mean(0)
    _, _, vt = np.linalg.svd(feats, full_matrices=False)
    xy = feats @ vt[:2].T
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    results["embedding"] = [[round(float(a), 4), round(float(b), 4), int(c)] for (a, b), c in zip(xy, test_y[:2000])]

    # A few of the messy test digits, to show what that set looks like.
    sample = (messy_x[:32, 0].numpy() * 255).round().astype(np.uint8)
    (out / "model" / "messy.bin").write_bytes(sample.tobytes())

    # A fixed input and the CNN's output for it, so the page's own maths can be checked.
    results["check"] = {"index": 0, "probs": [round(float(v), 5) for v in cnn_conf[0]]}
    (out / "model" / "results.json").write_text(json.dumps(results, separators=(",", ":")))
    print("wrote", out / "model")


if __name__ == "__main__":
    main()
