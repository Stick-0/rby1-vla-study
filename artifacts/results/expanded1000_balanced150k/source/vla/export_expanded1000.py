#!/usr/bin/env python3
"""Use the unchanged exporter/validator with the expanded collection receipt gate."""
from __future__ import annotations
from pathlib import Path
import export_strategy_episode as original
from expanded1000_io import read, validate_strategy, check_commit


def export_one(run, seed_directory):
    attempt = read(Path(seed_directory)/'attempt.json')
    validate_strategy(attempt['task'], attempt['strategy_report'])
    saved = original.check_commit
    try:
        original.check_commit = check_commit
        return original.export_one(run, seed_directory)
    finally:
        original.check_commit = saved


def main():
    import argparse
    import fcntl
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True); p.add_argument('--episode', type=Path, required=True)
    a = p.parse_args()
    with (a.episode/'.export.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        print(export_one(a.run.resolve(), a.episode.resolve()), flush=True)


if __name__ == '__main__': main()
