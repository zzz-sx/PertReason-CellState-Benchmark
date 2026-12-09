"""Verify or install licensed inputs needed to rebuild the published prompts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="Directory mirroring the local handoff inputs")
    parser.add_argument("--fetch-author", action="store_true")
    args = parser.parse_args()
    missing = []
    for row in json.loads((ROOT / "data/manifests/release_inputs.json").read_text(encoding="utf-8")):
        dest = ROOT / row["path"]
        if not dest.exists():
            origin = args.inputs / row["path"] if args.inputs else None
            if origin and origin.is_file():
                if sha(origin) != row["sha256"]:
                    raise SystemExit(f"Source digest mismatch: {row['path']}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(origin, dest)
            elif args.fetch_author and row.get("url"):
                with urlopen(row["url"], timeout=30) as stream:
                    payload = stream.read(row["size_bytes"] + 1)
                if hashlib.sha256(payload).hexdigest() != row["sha256"]:
                    raise SystemExit(f"Upstream digest mismatch: {row['path']}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(payload)
            else:
                missing.append(row["path"])
                continue
        if sha(dest) != row["sha256"]:
            raise SystemExit(f"Installed digest mismatch: {row['path']}")
        print("Verified", row["path"])
    if missing:
        raise SystemExit("Obtain the authorized handoff inputs: " + ", ".join(missing))


if __name__ == "__main__":
    main()
