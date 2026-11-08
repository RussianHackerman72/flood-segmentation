"""Train and evaluate experiments x seeds. Safe to stop and re-run at any point.

    python scripts/run_grid.py --configs configs/experiments/e1_unet_s1.yaml --seeds 42
    python scripts/run_grid.py --configs configs/experiments/e1_*.yaml configs/experiments/e2_*.yaml --seeds 42 0 1
    python scripts/run_grid.py --configs ... --seeds ... --dry-run     # show what would run

For every (config, seed):
  - finished (done.flag)       -> skip training
  - interrupted (last.pt only) -> resume from the last completed epoch
  - not started                -> train from scratch
then evaluate best.pt on the valid and test splits if results.csv lacks those rows,
and delete last.pt of finished runs (unless --keep-last) to save disk/Drive space.
"""

import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluate import evaluate_run  # noqa: E402
from src.results import has_result  # noqa: E402
from src.train import parse_overrides, run_dir_for, train  # noqa: E402
from src.utils.config import deep_merge, load_config  # noqa: E402


def expand(patterns: list[str]) -> list[Path]:
    paths = []
    for p in patterns:
        matches = sorted(glob.glob(p))
        if not matches:
            raise FileNotFoundError(f"no config matches {p!r}")
        paths += [Path(m) for m in matches]
    return list(dict.fromkeys(paths))  # de-duplicate, keep order


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", required=True, help="config files or glob patterns")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 0, 1])
    parser.add_argument("--splits", nargs="+", default=["valid", "test"], help="splits to evaluate after training")
    parser.add_argument("--set", nargs="*", metavar="KEY=VALUE", default=[], help="overrides applied to every config")
    parser.add_argument("--keep-last", action="store_true",
                        help="keep last.pt after a run is finished (default: delete it; it holds optimizer state, ~3x best.pt)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    overrides = parse_overrides(args.set)
    jobs = []
    for path in expand(args.configs):
        base = load_config(path)
        base.setdefault("name", path.stem)
        for seed in args.seeds:
            jobs.append(deep_merge(base, {**overrides, "seed": seed}))

    for i, cfg in enumerate(jobs, 1):
        run_dir = run_dir_for(cfg)
        tier = Path(cfg["data"]["root"]).name
        if (run_dir / "done.flag").exists():
            status = "done"
        elif (run_dir / "last.pt").exists():
            status = "resume"
        else:
            status = "new"
        missing = [s for s in args.splits if not has_result(cfg["name"], cfg["seed"], tier, s)]
        print(f"[{i}/{len(jobs)}] {run_dir.name}: training {status}, evaluation missing for {missing or 'none'}", flush=True)
        if args.dry_run:
            continue

        if status != "done":
            train(cfg, resume=(status == "resume"))
            missing = list(args.splits)  # new best.pt -> (re)evaluate every split
        for split in missing:
            r = evaluate_run(run_dir, split)
            print(f"    {split:5s} IoU {r['iou']:.3f} F1 {r['f1']:.3f} (best.pt epoch {r['checkpoint_epoch']})", flush=True)
        if not args.keep_last and (run_dir / "done.flag").exists():
            (run_dir / "last.pt").unlink(missing_ok=True)  # finished runs only need best.pt


if __name__ == "__main__":
    main()
