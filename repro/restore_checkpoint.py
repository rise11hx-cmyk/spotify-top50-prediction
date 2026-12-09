"""Restore the one optional binary omitted from the compact release."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
NAME = "tabicl-classifier-v2-20260212.ckpt"
TARGET = ROOT / "Bonus/foundation/models" / NAME
HASH = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
SIZE = 110368038
URL = "https://huggingface.co/jingang/TabICL/resolve/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/" + NAME


def verify(path):
    if path.stat().st_size != SIZE:
        raise ValueError(f"Checkpoint must have {SIZE} bytes")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != HASH:
            raise ValueError("Checkpoint SHA-256 differs from the original Bonus r1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-file", type=Path, help="Use a copy from the Full Research Edition.")
    args = parser.parse_args()
    if TARGET.exists():
        verify(TARGET)
    else:
        temp = tempfile.NamedTemporaryFile(dir=TARGET.parent, suffix=".part", delete=False)
        path = Path(temp.name)
        try:
            with temp:
                if args.local_file:
                    source = args.local_file.open("rb")
                else:
                    source = urlopen(Request(URL, headers={"User-Agent": "STAT4073-reproduction/1.0"}), timeout=90)
                with source:
                    shutil.copyfileobj(source, temp, 1024 * 1024)
            verify(path)
            path.replace(TARGET)
        finally:
            path.unlink(missing_ok=True)
    print(f"Verified official checkpoint ({SIZE} bytes, SHA-256 {HASH}).")


if __name__ == "__main__":
    main()
