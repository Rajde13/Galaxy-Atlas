"""Command line: ``python -m galaxy_atlas <command> ...`` (also installed as ``galaxy-atlas``).

Kaggle and Colab notebooks only ever call this, so every run is a reproducible command.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="galaxy-atlas")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ledger", help="GPU-hour budget of all planned runs")
    p.add_argument("config_dir", nargs="?", default="configs")

    p = sub.add_parser("show-config", help="print a config after inheritance and overrides")
    p.add_argument("config")
    p.add_argument("overrides", nargs="*", help="key.sub=value")

    p = sub.add_parser("prepare-galaxy10", help="download and resize Galaxy10 DECaLS")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("where", help="show the platform and data root in use")

    args = parser.parse_args(argv)

    if args.command == "ledger":
        from .compute import report

        print(report(Path(args.config_dir)))
    elif args.command == "show-config":
        from .config import load_config

        print(json.dumps(load_config(args.config, args.overrides), indent=2))
    elif args.command == "prepare-galaxy10":
        from .data.galaxy10 import prepare

        print(prepare(size=args.size, seed=args.seed))
    elif args.command == "where":
        from .paths import data_root, platform

        print(f"platform={platform()} data_root={data_root()}")


if __name__ == "__main__":
    main()
