"""Download DIV2K + SR benchmark HR sets into datasets/. Re-runnable: skips finished items.

Usage: python scripts/download_data.py
Manga109 is NOT downloaded: request it from https://manga109.github.io/manga109-project-website/en/
(academic terms, no redistribution) and put the 109 SR-benchmark images in datasets/benchmark/Manga109_HR.
"""
import shutil, tarfile, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "datasets"
DIV2K = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"
HF = "https://huggingface.co/datasets/eugenesiow/{0}/resolve/main/data/{0}_HR.tar.gz"

ITEMS = [  # (url, extract-into dir, folder that exists when done)
    (DIV2K + "DIV2K_train_HR.zip", "DIV2K", "DIV2K_train_HR"),
    (DIV2K + "DIV2K_valid_HR.zip", "DIV2K", "DIV2K_valid_HR"),
    (DIV2K + "DIV2K_train_LR_bicubic_X2.zip", "DIV2K", "DIV2K_train_LR_bicubic/X2"),
    (DIV2K + "DIV2K_train_LR_bicubic_X4.zip", "DIV2K", "DIV2K_train_LR_bicubic/X4"),
    (DIV2K + "DIV2K_valid_LR_bicubic_X2.zip", "DIV2K", "DIV2K_valid_LR_bicubic/X2"),
    (DIV2K + "DIV2K_valid_LR_bicubic_X4.zip", "DIV2K", "DIV2K_valid_LR_bicubic/X4"),
] + [(HF.format(n), "benchmark", f"{n}_HR") for n in ("Set5", "Set14", "BSD100", "Urban100")]
# Benchmark LR is NOT downloaded on purpose: proposal §3.2 generates it from HR with pinned MATLAB-style bicubic.

EXPECTED = {"DIV2K/DIV2K_train_HR": 800, "DIV2K/DIV2K_valid_HR": 100, "DIV2K/DIV2K_train_LR_bicubic/X2": 800,
            "DIV2K/DIV2K_train_LR_bicubic/X4": 800, "DIV2K/DIV2K_valid_LR_bicubic/X2": 100,
            "DIV2K/DIV2K_valid_LR_bicubic/X4": 100, "benchmark/Set5_HR": 5, "benchmark/Set14_HR": 14,
            "benchmark/BSD100_HR": 100, "benchmark/Urban100_HR": 100}


def fetch(url, dest_dir, done):
    dest_dir = ROOT / dest_dir
    if (dest_dir / done).is_dir():
        print("skip", url)
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / url.rsplit("/", 1)[1]
    print("get ", url, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "sr-dataset-fetch"})
    with urllib.request.urlopen(req) as r, open(archive, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest_dir)
    else:
        with tarfile.open(archive) as t:
            t.extractall(dest_dir, filter="data")
    archive.unlink()


if __name__ == "__main__":
    for item in ITEMS:
        fetch(*item)
    bad = {k: n for k, n in ((k, len(list((ROOT / k).glob("*.png")))) for k in EXPECTED) if n != EXPECTED[k]}
    print("counts OK" if not bad else f"COUNT MISMATCH (got): {bad}")
