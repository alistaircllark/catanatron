#!/usr/bin/env python
"""Generate (features, won) samples for Warlord's learned value function.

Plays mixed-opponent 2p/4p games in parallel, samples positions, and labels
every player's view of each sampled position with whether that player won.

    python scripts/gen_value_data.py --games 4000 --out data/value_v1.npz
"""
import argparse
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "catanatron"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from arena import build_player, COLORS  # noqa: E402
from catanatron.game import Game, TURNS_LIMIT  # noqa: E402
from catanatron.players.warlord_features import extract_features  # noqa: E402

POOL = None  # set from args


def play_one(job):
    seed, pool, sample_prob = job
    rng = random.Random(seed)
    num_players = rng.choice([2, 4])
    specs = [rng.choice(pool) for _ in range(num_players)]
    players = [build_player(s, COLORS[i]) for i, s in enumerate(specs)]
    game = Game(players, seed=seed)
    snapshots = []
    while game.winning_color() is None and game.state.num_turns < TURNS_LIMIT:
        if not game.state.is_initial_build_phase and rng.random() < sample_prob:
            for c in game.state.colors:
                snapshots.append((c, extract_features(game, c)))
        game.play_tick()
    winner = game.winning_color()
    if winner is None:
        return [], [], specs, None
    X = [f for _, f in snapshots]
    y = [1.0 if c == winner else 0.0 for c, _ in snapshots]
    return X, y, specs, specs[COLORS.index(winner)]


def main():
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--seed-start", type=int, default=100_000)
    parser.add_argument("--sample-prob", type=float, default=0.05)
    parser.add_argument("--pool", nargs="+",
                        default=["WARLORD:0.02"] * 3 + ["F", "F", "W", "EI:0.02", "OVERLORD:0.02"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = parser.parse_args()

    jobs = [(args.seed_start + i, args.pool, args.sample_prob) for i in range(args.games)]
    X, y = [], []
    t0 = time.time()
    with mp.Pool(args.workers) as pool:
        for i, (xs, ys, _, _) in enumerate(pool.imap_unordered(play_one, jobs), 1):
            X.extend(xs)
            y.extend(ys)
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} games, {len(X)} samples, {time.time() - t0:.0f}s", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=np.array(X, dtype=np.float32), y=np.array(y, dtype=np.float32))
    print(f"saved {len(X)} samples to {args.out}")


if __name__ == "__main__":
    main()
