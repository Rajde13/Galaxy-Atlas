"""Command line: ``python -m galaxy_atlas <command> ...`` (also installed as ``galaxy-atlas``).

Kaggle and Colab notebooks only ever call this, so every run is a reproducible command.
"""

from __future__ import annotations

import argparse
import json
import sys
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

    p = sub.add_parser("prepare-gz-decals", help="download GZ DECaLS, build catalogue and packs")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--no-memmap", action="store_true", help="packs only (for publishing)")

    p = sub.add_parser(
        "repack",
        help="copy attached data into the saved folder with GZ DECaLS as packs (for a dataset)",
    )
    p.add_argument("--size", type=int, default=128)

    p = sub.add_parser("add-leakage-flags", help="flag GZ galaxies that are Galaxy10 test galaxies")
    p.add_argument("--size", type=int, default=128)

    p = sub.add_parser("embed", help="embed a dataset with a frozen encoder")
    p.add_argument("--encoder", required=True)
    p.add_argument("--dataset", required=True, choices=["galaxy10", "gz_decals"])
    p.add_argument("--size", type=int, default=128, help="stored image size to read")
    p.add_argument("--batch-size", type=int, default=256)

    p = sub.add_parser("evaluate", help="run the fixed evaluation protocol on saved embeddings")
    p.add_argument("--encoder", required=True)
    p.add_argument("--dataset", required=True, choices=["galaxy10", "gz_decals"])
    p.add_argument("--size", type=int, default=128)

    p = sub.add_parser("train", help="train an SSL encoder from a config (every seed in it)")
    p.add_argument("config")
    p.add_argument("overrides", nargs="*", help="key.sub=value")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="short test run (200 steps), kept apart from the real run, no upload",
    )
    p.add_argument("--stop-after", type=int, default=None, help="stop after N steps")
    p.add_argument("--only-seed", type=int, default=None)

    p = sub.add_parser("report", help="write the results table from all saved results")
    p.add_argument("--out", default="docs/results.md")

    p = sub.add_parser("where", help="show the platform, folders, and where prepared data is")
    p.add_argument("--size", type=int, default=128)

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
    elif args.command == "prepare-gz-decals":
        from .data.gzdecals import prepare

        print(prepare(size=args.size, build_memmap=not args.no_memmap))
    elif args.command == "repack":
        import shutil
        import time

        from .data import galaxy10, gzdecals
        from .paths import data_root

        g10 = galaxy10.prepared_dir(args.size)
        dest = data_root() / g10.name
        if g10.resolve() != dest.resolve():
            t0 = time.time()
            shutil.copytree(g10, dest, dirs_exist_ok=True)
            mb = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file()) / 1e6
            secs = max(time.time() - t0, 1e-3)
            print(f"[galaxy10] copied {mb:.0f} MB in {secs:.0f}s ({mb / secs:.0f} MB/s) to {dest}")
        print(gzdecals.repack(args.size))
    elif args.command == "add-leakage-flags":
        from .data.gzdecals import add_leakage_flags

        print(f"{add_leakage_flags(args.size)} GZ galaxies are Galaxy10 test galaxies")
    elif args.command == "embed":
        from .embed.extract import build_encoder, embedding_dir, extract

        if args.dataset == "galaxy10":
            from .data.galaxy10 import Galaxy10 as DS
        else:
            from .data.gzdecals import GZDecals as DS
        enc = build_encoder(args.encoder)
        out = embedding_dir(args.encoder, args.dataset, args.size)
        extract(enc, DS(size=args.size), out, batch_size=args.batch_size)
        print(out)
    elif args.command == "evaluate":
        from .eval.evaluate import run

        print(run(args.encoder, args.dataset, args.size))
    elif args.command == "train":
        from .config import expand_seeds, load_config
        from .train import dist

        cfg = load_config(args.config, args.overrides)
        devices = int(cfg.get("train", {}).get("devices", 1))
        if dist.relaunch_with_torchrun(devices, argv if argv is not None else sys.argv[1:]):
            return  # the torchrun workers did the training
        from .train.ssl import train

        for run in expand_seeds(cfg):
            if args.only_seed is None or run["seed"] == args.only_seed:
                stop = args.stop_after or (200 if args.smoke else None)
                train(run, stop_after=stop, smoke=args.smoke)
    elif args.command == "report":
        from .eval.evaluate import results_dir
        from .eval.report import write

        print(write(results_dir(), args.out, Path(args.out).with_suffix(".csv")))
    elif args.command == "where":
        from .paths import where_report

        print(where_report(args.size))


if __name__ == "__main__":
    main()
