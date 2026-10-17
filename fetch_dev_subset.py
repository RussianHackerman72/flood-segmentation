"""
Download a small development subset of Sen1Floods11 (hand-labelled chips only).

Use this for the early phases (EDA, data pipeline, tests, overfitting one batch)
on a laptop. Train on the full hand-labelled set later on Colab/Kaggle.

No extra packages or Google Cloud SDK needed: it reads the public bucket over HTTPS.

Usage:
    python fetch_dev_subset.py                      # 16 train, 4 valid, 4 test chips
    python fetch_dev_subset.py --train 8 --valid 2 --test 2 --no-s2
    python fetch_dev_subset.py --out data/dev
"""

import argparse
import csv
import io
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://storage.googleapis.com/sen1floods11/v1.1"
SPLIT_DIR = f"{BASE}/splits/flood_handlabeled"
DATA_DIR = f"{BASE}/data/flood_events/HandLabeled"

SPLIT_FILES = {
    "train": "flood_train_data.csv",
    "valid": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
}


def fetch(url: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            return resp.read()
    except urllib.error.HTTPError as e:
        sys.exit(
            f"\nCould not download {url} (HTTP {e.code}).\n"
            "The bucket layout may differ from what this script expects. Check the real paths with:\n"
            "  gsutil ls gs://sen1floods11/v1.1/\n"
            "and update BASE / SPLIT_DIR / DATA_DIR at the top of this script."
        )
    except urllib.error.URLError as e:
        sys.exit(f"\nNetwork error while downloading {url}:\n  {e.reason}\nCheck your internet connection and try again.")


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/dev", help="output folder (default: data/dev)")
    parser.add_argument("--train", type=int, default=16)
    parser.add_argument("--valid", type=int, default=4)
    parser.add_argument("--test", type=int, default=4)
    parser.add_argument("--no-s2", action="store_true", help="skip Sentinel-2 (the largest files)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = Path(args.out)
    layers = ["S1Hand", "LabelHand"] + ([] if args.no_s2 else ["S2Hand"])
    for layer in layers:
        (out / layer).mkdir(parents=True, exist_ok=True)
    (out / "splits").mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    counts = {"train": args.train, "valid": args.valid, "test": args.test}

    for split, csv_name in SPLIT_FILES.items():
        csv_bytes = fetch(f"{SPLIT_DIR}/{csv_name}")
        ids = chip_ids_from_split(csv_bytes)
        chosen = rng.sample(ids, min(counts[split], len(ids)))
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
                dest.write_bytes(fetch(f"{DATA_DIR}/{layer}/{cid}_{layer}.tif"))
            print(f"  ok  {cid}")

    total_mb = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"\nDone. Saved to {out.resolve()} ({total_mb:.1f} MB)")


if __name__ == "__main__":
    main()
