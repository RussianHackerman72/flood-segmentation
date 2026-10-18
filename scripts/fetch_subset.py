"""
Download a subset of Sen1Floods11 (hand-labelled chips only).

No extra packages or Google Cloud SDK needed: it reads the public bucket over HTTPS.

Data tiers (see CODE_ROADMAP.md §2.4):
    python scripts/fetch_subset.py                                  # dev tier: 16 train, 4 valid, 4 test -> data/dev
    python scripts/fetch_subset.py --out data/work --train 100 --valid 30 --test 30
    python scripts/fetch_subset.py --out data/work --train 100 --valid 30 --test-from data/work/splits/flood_test_data.csv
    python scripts/fetch_subset.py --out data/full --train all --valid all --test all
    python scripts/fetch_subset.py --layers JRCWaterHand S1OtsuLabelHand   # extra layers
    python scripts/fetch_subset.py --bolivia all                            # held-out Bolivia chips

Each split is sampled with its own RNG, so changing --train never changes which
valid/test chips you get. A manifest.json records the arguments, chosen chips and size.
"""

import argparse
import csv
import io
import json
import random
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://storage.googleapis.com/sen1floods11/v1.1"
SPLIT_DIR = f"{BASE}/splits/flood_handlabeled"
DATA_DIR = f"{BASE}/data/flood_events/HandLabeled"

SPLIT_FILES = {
    "train": "flood_train_data.csv",
    "valid": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
    "bolivia": "flood_bolivia_data.csv",  # held-out region, only fetched with --bolivia
}

BASE_LAYERS = ["S1Hand", "LabelHand"]
EXTRA_LAYERS = ["JRCWaterHand", "S1OtsuLabelHand"]


class FetchError(Exception):
    pass


def fetch(url: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        raise FetchError(
            f"Could not download {url} (HTTP {e.code}).\n"
            "The bucket layout may differ from what this script expects. Check the real paths with:\n"
            "  gsutil ls gs://sen1floods11/v1.1/\n"
            "and update BASE / SPLIT_DIR / DATA_DIR at the top of this script."
        ) from e
    except urllib.error.URLError as e:
        raise FetchError(f"Network error while downloading {url}:\n  {e.reason}\nCheck your internet connection and try again.") from e


def chip_ids_from_split(csv_bytes: bytes) -> list[str]:
    """Each split CSV row starts with the S1 filename, e.g. 'Ghana_103272_S1Hand.tif'."""
    ids = []
    for row in csv.reader(io.StringIO(csv_bytes.decode("utf-8"))):
        if not row or not row[0].strip():
            continue
        name = row[0].strip()
        if "_S1Hand" not in name:
            continue  # skip a header row, if any
        ids.append(name.split("_S1Hand")[0])
    return ids


def count_arg(value: str) -> int | None:
    """'all' -> None (take the whole split), otherwise a non-negative int."""
    if value.lower() == "all":
        return None
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("count must be >= 0 or 'all'")
    return n


def choose(ids: list[str], count: int | None, seed: int, split: str) -> list[str]:
    """Deterministic per-split sample: the same seed and split always give the same order."""
    ids = sorted(set(ids))
    if count is None or count >= len(ids):
        return ids
    rng = random.Random(f"{seed}-{split}")
    return sorted(rng.sample(ids, count))


def download_file(url: str, dest: Path) -> None:
    """Write to a .part file first so an interrupted run never leaves a truncated .tif."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(fetch(url))
    tmp.replace(dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/dev", help="output folder (default: data/dev)")
    parser.add_argument("--train", type=count_arg, default=16, help="number of chips, or 'all'")
    parser.add_argument("--valid", type=count_arg, default=4, help="number of chips, or 'all'")
    parser.add_argument("--test", type=count_arg, default=4, help="number of chips, or 'all'")
    parser.add_argument("--bolivia", type=count_arg, default=0, help="held-out Bolivia chips (default 0)")
    parser.add_argument("--test-from", type=Path, default=None,
                        help="reuse the test chips listed in this split CSV instead of sampling")
    parser.add_argument("--no-s2", action="store_true", help="skip Sentinel-2 (the largest files)")
    parser.add_argument("--layers", nargs="*", default=[], choices=EXTRA_LAYERS, help="extra layers to download")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out)
    layers = BASE_LAYERS + ([] if args.no_s2 else ["S2Hand"]) + list(args.layers)
    for layer in layers:
        (out / layer).mkdir(parents=True, exist_ok=True)
    (out / "splits").mkdir(parents=True, exist_ok=True)

    counts = {"train": args.train, "valid": args.valid, "test": args.test, "bolivia": args.bolivia}
    chosen_by_split: dict[str, list[str]] = {}

    try:
        for split, csv_name in SPLIT_FILES.items():
            if counts[split] == 0:
                continue

            ids = chip_ids_from_split(fetch(f"{SPLIT_DIR}/{csv_name}"))
            if split == "test" and args.test_from is not None:
                fixed = chip_ids_from_split(args.test_from.read_bytes())
                missing = sorted(set(fixed) - set(ids))
                if missing:
                    sys.exit(f"--test-from lists chips that are not in the official test split: {missing[:5]}")
                chosen = sorted(fixed)
            else:
                chosen = choose(ids, counts[split], args.seed, split)
            chosen_by_split[split] = chosen
            print(f"{split}: {len(chosen)} of {len(ids)} chips")

            # Write a subset split CSV in the same format the full dataset uses
            with open(out / "splits" / csv_name, "w", newline="") as f:
                writer = csv.writer(f)
                for cid in chosen:
                    writer.writerow([f"{cid}_S1Hand.tif", f"{cid}_LabelHand.tif"])

            for cid in chosen:
                for layer in layers:
                    dest = out / layer / f"{cid}_{layer}.tif"
                    if dest.exists():
                        continue
                    download_file(f"{DATA_DIR}/{layer}/{cid}_{layer}.tif", dest)
                print(f"  ok  {cid}")
    except FetchError as e:
        sys.exit(f"\n{e}")

    total_mb = sum(p.stat().st_size for p in out.rglob("*.tif")) / 1e6
    manifest = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": BASE,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "layers": layers,
        "counts": {split: len(ids) for split, ids in chosen_by_split.items()},
        "chips": chosen_by_split,
        "total_mb": round(total_mb, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nDone. Saved to {out.resolve()} ({total_mb:.1f} MB)")


if __name__ == "__main__":
    main()
