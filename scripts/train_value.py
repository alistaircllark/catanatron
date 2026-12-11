#!/usr/bin/env python
"""Train Warlord's learned value model on gen_value_data.py output.

    python scripts/train_value.py data/value_v1.npz --out catanatron/catanatron/players/data/warlord_value.json

Exports a small MLP (or linear model with --hidden 0) as JSON so the player can
run inference in pure Python (numpy/torch are not runtime dependencies).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "catanatron"))
from catanatron.players.warlord_features import FEATURE_NAMES  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--hidden", type=int, nargs="*", default=[64, 32])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--wd", type=float, default=1e-4)
    args = p.parse_args()

    Xs, ys = [], []
    for path in args.data:
        d = np.load(path)
        Xs.append(d["X"])
        ys.append(d["y"])
    X = np.concatenate(Xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.float32)
    assert X.shape[1] == len(FEATURE_NAMES), (X.shape, len(FEATURE_NAMES))

    # samples from one game are contiguous, so a tail split is ~game-disjoint
    n_val = int(len(X) * args.val_frac)
    Xtr, ytr, Xva, yva = X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]
    mean = Xtr.mean(0)
    std = Xtr.std(0) + 1e-6
    norm = lambda a: torch.tensor((a - mean) / std)  # noqa: E731

    layers, prev = [], X.shape[1]
    for h in args.hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers.append(nn.Linear(prev, 1))
    model = nn.Sequential(*layers)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=args.wd)
    lossf = nn.BCEWithLogitsLoss()

    xt, yt, xv, yv = norm(Xtr), torch.tensor(ytr), norm(Xva), torch.tensor(yva)
    best = (1e9, None)
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 1024):
            idx = perm[i:i + 1024]
            opt.zero_grad()
            loss = lossf(model(xt[idx]).squeeze(1), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(xv).squeeze(1)
            vloss = lossf(logits, yv).item()
            acc = ((logits > 0).float() == yv).float().mean().item()
        print(f"epoch {epoch:2d} val_loss {vloss:.4f} acc {acc:.3f}")
        if vloss < best[0]:
            best = (vloss, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    base = lossf(torch.full_like(yv, float(np.log(ytr.mean() / (1 - ytr.mean())))), yv).item()
    print(f"best val_loss {best[0]:.4f} (prior-only baseline {base:.4f})")

    linears = [m for m in model if isinstance(m, nn.Linear)]
    export = {
        "feature_names": FEATURE_NAMES,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "layers": [
            {"W": m.weight.detach().numpy().tolist(), "b": m.bias.detach().numpy().tolist()}
            for m in linears
        ],
        "val_loss": best[0],
        "num_samples": int(len(X)),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(export))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
