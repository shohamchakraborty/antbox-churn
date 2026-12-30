"""Download the UCI file and check it is the exact version this project was built on."""
import hashlib
import urllib.request
from . import config as c


def main():
    c.RAW_ZIP.parent.mkdir(parents=True, exist_ok=True)
    if not c.RAW_ZIP.exists():
        print("Downloading", c.RAW_URL)
        urllib.request.urlretrieve(c.RAW_URL, c.RAW_ZIP)
    digest = hashlib.sha256(c.RAW_ZIP.read_bytes()).hexdigest()
    if digest != c.RAW_SHA256:
        raise SystemExit(f"Checksum mismatch: {digest}. Delete {c.RAW_ZIP} and retry.")
    print("Raw file verified")


if __name__ == "__main__":
    main()
