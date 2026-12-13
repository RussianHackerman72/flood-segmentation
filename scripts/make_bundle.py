"""Zip the project code (no data, outputs or venv) for uploading to Google Drive / Colab.

    python scripts/make_bundle.py            # -> outputs/colab/flood-seg-code.zip

Includes every file git tracks plus new files that .gitignore doesn't exclude, so it
matches what would be pushed to GitHub, plus data/processed/norm_stats_*.json (tiny,
needed to predict with a trained run). Re-run it after code changes and re-upload.
"""

import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def project_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO, capture_output=True, text=True, check=True,
    ).stdout
    return sorted(f for f in out.splitlines() if f and (REPO / f).is_file())


def main() -> None:
    dest = REPO / (sys.argv[1] if len(sys.argv) > 1 else "outputs/colab/flood-seg-code.zip")
    dest.parent.mkdir(parents=True, exist_ok=True)
    files = project_files()
    # data/ is gitignored, but prediction on Colab needs the small train-split normalization stats
    stats = sorted(p.relative_to(REPO).as_posix() for p in (REPO / "data" / "processed").glob("norm_stats_*.json"))
    files += [f for f in stats if f not in files]
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(REPO / f, f"flood-seg/{f}")
    print(f"Wrote {dest} ({len(files)} files, {dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
