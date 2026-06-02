from __future__ import annotations

import argparse
import sys
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.simulation.build_case import build_case
from core.simulation.run_solver import run_solver


def run_pipeline(config_path: str) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text())

    case_dir = build_case(cfg)
    run_solver(cfg, case_dir)

    out_dir = Path(cfg["output"]["save_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CFD assimilation pipeline")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    out_dir = run_pipeline(args.config)
    print(f"Done. Results in: {out_dir}")


if __name__ == "__main__":
    main()
