"""Download the trained model (model/best.pt, 256 MB) from the GitHub release and verify its SHA-256.

The weights are too large for a git repository, so they are published as a release asset.
Usage:  python -m knee.download_model [--force]
        KNEE_MODEL_URL=<mirror url> python -m knee.download_model   # use another download location
"""
import argparse
import hashlib
import os
import sys
import urllib.request

from .config import ROOT

MODEL_URL = "https://github.com/assanalimarwa/KneeCT3D/releases/download/v1.0/best.pt"
MODEL_SHA256 = "a9fbde1b5415a387e5ca4a0b8493fcc62d7334ae502a4a490318f334d435f1a0"
DEST = ROOT / "model" / "best.pt"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "KneeCT3D-setup"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        total, done = int(resp.headers.get("Content-Length") or 0), 0
        while chunk := resp.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:6.0f} / {total / 1e6:.0f} MB  ({100 * done / total:3.0f}%)", end="", flush=True)
    print()
    return tmp


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="download again even if the file is already valid")
    args = ap.parse_args()

    if DEST.exists() and not args.force:
        if sha256(DEST) == MODEL_SHA256:
            print(f"Model OK: {DEST}")
            return 0
        print(f"Model file {DEST} is incomplete or damaged, downloading it again.")

    url = os.environ.get("KNEE_MODEL_URL", MODEL_URL)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading the model (256 MB) from {url}")
    try:
        tmp = download(url, DEST)
    except Exception as e:
        print(f"\n[ERROR] Download failed: {e}\n"
              f"Download best.pt manually from {MODEL_URL}\n"
              f"and put it at {DEST} (see README.md).", file=sys.stderr)
        return 1
    if sha256(tmp) != MODEL_SHA256:
        tmp.unlink(missing_ok=True)
        print("[ERROR] The downloaded file is damaged (SHA-256 mismatch). Run setup again.", file=sys.stderr)
        return 1
    tmp.replace(DEST)
    print(f"Model saved and verified: {DEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
