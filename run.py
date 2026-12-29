"""Command line entry point.

    python run.py inventory --dir ../data
    python run.py all --config configs/pilot_2010.yaml
    python run.py preprocess|train|evaluate|report --config <yaml>
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ra_stgnn.config import load_config  # noqa: E402


def manifest(directory: Path, out: Path):
    """Sizes and SHA-256 checksums of the raw files (blueprint section 5.3)."""
    entries = []
    for path in sorted(directory.rglob("*.nc")):
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
        entries.append({"file": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest()})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    print(f"Wrote {out} ({len(entries)} files)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["inventory", "manifest", "preprocess", "train", "evaluate",
                                            "report", "all"])
    parser.add_argument("--config")
    parser.add_argument("--dir", default=str(ROOT.parent / "data"))
    parser.add_argument("--models", nargs="*", help="override the model list")
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--split", default="test", choices=["val", "cal", "test"])
    parser.add_argument("--unlock-test", action="store_true")
    parser.add_argument("--resume", action="store_true", help="skip runs that already finished")
    args = parser.parse_args(argv)

    if args.command == "inventory":
        from ra_stgnn.preprocess import inventory
        print(inventory(args.dir))
        return
    if args.command == "manifest":
        manifest(Path(args.dir), ROOT / "data_manifests" / "manifest.json")
        return
    if not args.config:
        parser.error("--config is required")

    overrides = {}
    if args.models:
        overrides["models"] = args.models
    if args.seeds:
        overrides["train"] = {"seeds": args.seeds}
    cfg = load_config(args.config, overrides)

    from ra_stgnn.experiment import Experiment
    from ra_stgnn.preprocess import DataError, build
    from ra_stgnn.report import make_report

    try:
        if args.command in ("preprocess", "all"):
            build(cfg)
        if args.command == "preprocess":
            return
        exp = Experiment(cfg)
        Path(cfg["output_dir"], "config_used.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        if args.command in ("train", "all"):
            for name in cfg["models"]:
                for seed in exp.seeds(name):
                    if args.resume and exp.trained(name, seed):
                        continue
                    info = exp.fit(name, seed)
                    if "best_val_bss" in info:
                        print(f"trained {name} seed {seed}: val BSS {info['best_val_bss']:.3f} "
                              f"at epoch {info['best_epoch']} ({info['train_seconds']}s)")
                    elif "train_seconds" in info:
                        print(f"trained {name} seed {seed} ({info['train_seconds']}s)")
        if args.command in ("evaluate", "all"):
            exp.evaluate(args.split, unlock_test=args.unlock_test)
        if args.command in ("report", "all"):
            print("Report written to", make_report(exp, args.split))
    except (DataError, PermissionError) as err:
        sys.exit(f"ERROR: {err}")


if __name__ == "__main__":
    main()
