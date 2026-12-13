"""Write per-chip CSVs for every finished experiment run (Phase 6). Inference only; fine on CPU.

    python scripts/evaluate_all.py                       # e1..e5, valid + test
    python scripts/evaluate_all.py --exps e3_unet_s1s2 --splits test --tta

Does not touch results.csv by default (those rows came from the GPU runs). Prints the
IoU it recomputes next to the results.csv value as a consistency check; small gaps
(~1e-3) are expected from GPU mixed precision vs CPU float32.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis import RUN_PATTERN  # noqa: E402
from src.evaluate import evaluate_run  # noqa: E402
from src.results import load_results  # noqa: E402
from src.utils.paths import resolve_path  # noqa: E402

DEFAULT_EXPS = ["e1_unet_s1", "e2_unet_s2", "e3_unet_s1s2", "e4_deeplab", "e5_segformer"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-root", default="outputs")
    p.add_argument("--exps", nargs="+", default=DEFAULT_EXPS)
    p.add_argument("--splits", nargs="+", default=["valid", "test"])
    p.add_argument("--tta", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--overwrite", action="store_true", help="redo runs that already have the per-chip CSV")
    p.add_argument("--record", action="store_true", help="also write the rows to results.csv")
    args = p.parse_args()

    out_root = resolve_path(args.out_root)
    results = load_results()
    runs = sorted(d for d in out_root.iterdir() if (m := RUN_PATTERN.match(d.name)) and m["exp"] in args.exps
                  and (d / "best.pt").exists())
    print(f"{len(runs)} runs x {args.splits}")
    for run in runs:
        for split in args.splits:
            csv = run / f"per_chip_{split}{'_tta' if args.tta else ''}.csv"
            if csv.exists() and not args.overwrite:
                print(f"skip  {run.name:<22} {split}")
                continue
            t0 = time.time()
            r = evaluate_run(run, split, results_path="outputs/results.csv" if args.record else None,
                             tta=args.tta, device=args.device)
            ref = results[(results.exp == r["exp"]) & (results.seed == r["seed"]) & (results.split == split)]
            ref_txt = f"results.csv {ref.iou.iloc[0]:.4f}" if len(ref) else "no results.csv row"
            flood = f" flood {r['iou_flood']:.4f}" if "iou_flood" in r else ""
            print(f"done  {run.name:<22} {split:5s} IoU {r['iou']:.4f}{flood} ({ref_txt}) {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
