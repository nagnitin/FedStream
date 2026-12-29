"""Validate the local run and package only the untracked Week 3 outputs."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from .common import ROOT
from .verify import main as verify

FILES = (
    "student1/week3/forecasts/lstm/test.npz",
    "student1/week3/forecasts/ridge/test.npz",
    "student1/week3/models/lstm.pt",
    "student1/week3/models/lstm_int8.pt",
    "student2/week3/chunks.csv",
    "student3/week3/full.json",
    "student3/week3/pilot.json",
    "student3/week3/random.json",
    "student3/week3/aware.json",
    "student4/week3/battery.csv",
    "student4/week3/idle.csv",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    target = parser.parse_args().destination.resolve()
    if target.is_relative_to(ROOT):
        parser.error("Choose a private destination outside the source tree.")
    missing = [name for name in FILES if not (ROOT / name).is_file()]
    if missing:
        parser.error("Run the Week 3 pipeline first. Missing " + ", ".join(missing))
    verify()
    digests = []
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as archive:
        for name in FILES:
            data = (ROOT / name).read_bytes()
            archive.writestr(name, data)
            digests.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
        archive.writestr("WEEK3_SHA256SUMS", "\n".join(digests) + "\n")
    with ZipFile(target) as archive:
        assert archive.testzip() is None
    print(f"Verified {len(FILES)} local outputs in {target.name}")


if __name__ == "__main__":
    main()
