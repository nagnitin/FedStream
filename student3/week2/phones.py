"""One logical client per original recording. Run from the repository root."""
import csv
import hashlib
import io
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / "student2/week1/Cleaned_Data-20261221T195238Z-1-001.zip"


def assignments():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != "8e2f103c8ad21eb4111c74c57bac13d2cb340d9aeb6eca25c3756fca7718d2ac":
        raise ValueError("Expected the verified Week 1 archive")
    groups = defaultdict(list)
    with ZipFile(ARCHIVE) as z:
        for name in z.namelist():
            if name.endswith(".csv"):
                groups[name.split("/")[-2]].append(name)
    splits = {}
    for names in groups.values():
        ranked = sorted(names, key=lambda s: hashlib.sha256(s.encode()).digest())
        n = max(1, round(len(names) * .15))
        for i, name in enumerate(ranked):
            splits[name] = "test" if i < n else "validation" if i < 2*n else "train"
    assert len(splits) == 135
    return {f"phone_{i:03}": (name, splits[name])
            for i, name in enumerate(sorted(splits), 1)}


def load_phone(phone_id):
    """Read only the selected member. Return all segments, even short ones."""
    name, split = assignments()[phone_id]
    segments = defaultdict(list)
    with ZipFile(ARCHIVE) as z, z.open(name) as raw:
        for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")):
            stamp = datetime.fromisoformat(row["Timestamp"])
            segment = segments[int(row["Segment_ID"])]
            value = float(row["Bandwidth_Mbps"])
            if not np.isfinite(value) or value < 0:
                raise ValueError(name)
            if segment and stamp - segment[-1][0] != timedelta(seconds=1):
                raise ValueError("Non-contiguous segment in " + name)
            segment.append((stamp, value))
    return segments


def windows(segments):
    for segment, rows in segments.items():
        for i in range(len(rows)-14):
            yield segment, rows[i+9][0], [v for _, v in rows[i:i+15]]


def partition(destination):
    """Optional physical split into a new directory, one CSV per phone."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    with ZipFile(ARCHIVE) as z:
        for phone, (name, split) in assignments().items():
            folder = destination / split / phone
            folder.mkdir(parents=True)
            (folder / Path(name).name).write_bytes(z.read(name))


if __name__ == "__main__":
    import sys
    with (HERE / "clients.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["phone","trace","split","segments","samples","windows"])
        for phone, (name, split) in assignments().items():
            parts = load_phone(phone)
            out.writerow([phone, name, split, len(parts), sum(map(len, parts.values())),
                          sum(1 for _ in windows(parts))])
    if len(sys.argv) == 2:
        partition(sys.argv[1])
