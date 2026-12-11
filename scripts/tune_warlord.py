#!/usr/bin/env python
"""Greedy one-weight-at-a-time tuner for Warlord's value function.

Each candidate (base weights with one weight scaled) plays 1v1 against the
current base on the same seat-swapped seeds. A candidate is accepted when it
wins more than --accept of the games; accepted changes become the new base.

    python scripts/tune_warlord.py --games 200 --budget 0.05 --log tune.jsonl
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "catanatron"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from arena import run_game  # noqa: E402
from catanatron.players.warlord import WARLORD_WEIGHTS  # noqa: E402

SEARCH = [
    ("discard_penalty", [-3e4, -1e5]),
    ("enemy_production", [-2e8, -0.5e8]),
    ("enemy_threat_slope", [0.6, 0.0]),
    ("production", [2e8, 0.5e8]),
    ("variety", [2 * WARLORD_WEIGHTS["variety"], 0.0]),
    ("reachable_production_1", [3e4, 3e3]),
    ("buildable_nodes", [1e4, 1e2]),
    ("city_progress", [1.2e5, 3e4]),
    ("settlement_progress", [8e4, 2e4]),
    ("road_progress", [2e4, 1e3]),
    ("dev_progress", [1e4, 0.0]),
    ("hand_devs", [6e4, 1.5e4]),
    ("army_size", [3e4, 3e3]),
    ("enemy_max_vps", [-6e13, 0.0]),
    ("longest_road", [1e4, 12]),
    ("hand_resources", [1e3, 0.0]),
]


def evaluate(cand, base, games, budget, seed_start, workers):
    os.environ["WT_A"] = json.dumps(cand)
    os.environ["WT_B"] = json.dumps(base)
    specs = [f"WTA:{budget}", f"WTB:{budget}"]
    jobs = []
    for i in range(games // 2):
        jobs.append((seed_start + i, specs, [0, 1]))
        jobs.append((seed_start + i, specs, [1, 0]))
    with mp.Pool(workers) as pool:
        results = pool.map(run_game, jobs)
    wins_a = sum(1 for r in results if r["winner"] == 0)
    decided = sum(1 for r in results if r["winner"] is not None)
    return wins_a / max(1, decided)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--budget", type=float, default=0.05)
    p.add_argument("--accept", type=float, default=0.56)
    p.add_argument("--seed-start", type=int, default=70_000)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--log", required=True)
    p.add_argument("--candidates", help="JSON list of override dicts to test vs base (no greedy search)")
    p.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = p.parse_args()

    base = {}
    seed = args.seed_start
    if args.candidates:
        for cand in json.loads(args.candidates):
            wr = evaluate(cand, base, args.games, args.budget, seed, args.workers)
            seed += args.games
            rec = {"cand": cand, "winrate": wr}
            print(json.dumps(rec), flush=True)
            with open(args.log, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return
    for rnd in range(args.rounds):
        for name, values in SEARCH:
            for v in values:
                cand = {**base, name: v}
                t0 = time.time()
                wr = evaluate(cand, base, args.games, args.budget, seed, args.workers)
                seed += args.games  # fresh seeds per test: avoids overfitting a seed set
                accepted = wr > args.accept
                if accepted:
                    base = cand
                rec = {"round": rnd, "param": name, "value": v, "winrate": wr,
                       "accepted": accepted, "base": base, "secs": round(time.time() - t0)}
                print(json.dumps(rec), flush=True)
                with open(args.log, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                if accepted:
                    break  # don't try the opposite direction once one is accepted
    print("FINAL", json.dumps(base))


if __name__ == "__main__":
    main()
