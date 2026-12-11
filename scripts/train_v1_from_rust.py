#!/usr/bin/env python
"""Train the v1 Warlord value MLP (64-32 hidden, BCE on game winner) on Rust-exported data.

Mirrors `scripts/train_value.py` architecture, normalization, optimizer, and JSON export schema
so `qbench-eval --evaluator mlp:<path.json>` can run the G0 validity check.

Usage:
    .venv/bin/python scripts/train_v1_from_rust.py data/v1_train.jsonl.gz --out models/v1_from_rust.json
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "catanatron"))
from catanatron.players.warlord_features import FEATURE_NAMES  # noqa: E402


def load_jsonl_gz(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    xs = []
    ys = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            xs.append(row["x"])
            ys.append(row["y"])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", nargs="+", help="Path(s) to v1_train.jsonl.gz exported by v1-gen-data")
    p.add_argument("--out", required=True, help="Output MLP JSON path")
    p.add_argument("--hidden", type=int, nargs="*", default=[64, 32])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    Xs, ys = [], []
    for raw_path in args.data:
        path = Path(raw_path)
        names_path = path.with_name("v1_feature_names.json")
        if names_path.exists():
            meta = json.loads(names_path.read_text())
            assert meta["feature_names"] == FEATURE_NAMES, (
                f"feature_names mismatch in {names_path}"
            )
        x_part, y_part = load_jsonl_gz(path)
        Xs.append(x_part)
        ys.append(y_part)

    X = np.concatenate(Xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(np.float32)
    assert X.shape[1] == len(FEATURE_NAMES), (X.shape, len(FEATURE_NAMES))
    print(f"loaded {len(X)} samples x {X.shape[1]} features (win_rate={y.mean():.4f})", flush=True)

    # Samples from one game are contiguous, so a tail split is game-disjoint (matches train_value.py).
    n_val = int(len(X) * args.val_frac)
    Xtr, ytr, Xva, yva = X[:-n_val], y[:-n_val], X[-n_val:], y[-n_val:]
    mean = Xtr.mean(axis=0)
    std = Xtr.std(axis=0) + 1e-6

    xt = torch.tensor((Xtr - mean) / std, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    xv = torch.tensor((Xva - mean) / std, dtype=torch.float32)
    yv = torch.tensor(yva, dtype=torch.float32)

    layers = []
    prev = X.shape[1]
    for h in args.hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers.append(nn.Linear(prev, 1))
    model = nn.Sequential(*layers)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    lossf = nn.BCEWithLogitsLoss()

    best = (1e9, None, 0.0)
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), args.batch_size):
            idx = perm[i : i + args.batch_size]
            opt.zero_grad()
            loss = lossf(model(xt[idx]).squeeze(1), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(xv).squeeze(1)
            vloss = lossf(logits, yv).item()
            acc = ((logits > 0).float() == yv).float().mean().item()
        print(f"epoch {epoch:2d} val_loss {vloss:.4f} acc {acc:.3f}", flush=True)
        if vloss < best[0]:
            best = (vloss, {k: v.clone() for k, v in model.state_dict().items()}, acc)

    model.load_state_dict(best[1])
    p_prior = float(np.clip(ytr.mean(), 1e-6, 1.0 - 1e-6))
    base = lossf(torch.full_like(yv, float(np.log(p_prior / (1.0 - p_prior)))), yv).item()
    print(f"best val_loss {best[0]:.4f} acc {best[2]:.3f} (prior-only baseline {base:.4f})")

    linears = [m for m in model if isinstance(m, nn.Linear)]
    export = {
        "feature_names": FEATURE_NAMES,
        "mean": mean.astype(np.float64).tolist(),
        "std": std.astype(np.float64).tolist(),
        "layers": [
            {
                "W": m.weight.detach().cpu().numpy().astype(np.float64).tolist(),
                "b": m.bias.detach().cpu().numpy().astype(np.float64).tolist(),
            }
            for m in linears
        ],
        "val_loss": best[0],
        "val_acc": best[2],
        "prior_loss": base,
        "num_samples": int(len(X)),
        "hidden": args.hidden,
        "seed": args.seed,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(export))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
