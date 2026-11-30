"""Execute a sequential batch of [experiment] TOML configs via JobQueue."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from tb_detection.approaches.a1_pooled.suite import build_a1_summary
from tb_detection.approaches.a2_loso.suite import build_a2_summary
from tb_detection.core.tracking.k8s_runner import run_config_batch_local


def main() -> None:
    parser = argparse.ArgumentParser(description="Run sequential TB batch.")
    parser.add_argument("configs", nargs="+", help="TOML paths or globs.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if metrics.json already exists.",
    )
    args = parser.parse_args()

    paths: list[Path] = []
    for token in args.configs:
        p = Path(token)
        if p.is_file():
            paths.append(p)
        else:
            paths.extend(sorted(Path().glob(token)))

    t0 = time.time()
    print(f"Starting sequential batch of {len(paths)} config(s)...")
    done = run_config_batch_local(paths, skip_completed=not args.force)
    build_a1_summary(Path("results"))
    build_a2_summary(Path("results"))
    print(f"Completed {len(done)} run(s) in {time.time() - t0:.1f}s: {done}")


if __name__ == "__main__":
    main()
