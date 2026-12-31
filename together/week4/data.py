"""Chronological per-recording windows. Origins are one-based sample numbers."""

from pathlib import Path
import numpy as np
from student3.week2.phones import assignments, load_phone

ROOT = Path(__file__).resolve().parents[2]
PREFIX = 60


def records(split):
    for phone, (_, group) in assignments().items():
        if group != split:
            continue
        offset = 0
        parts = []
        for segment, rows in load_phone(phone).items():
            if len(rows) >= 15:
                w = np.lib.stride_tricks.sliding_window_view(
                    np.array([v for _, v in rows]), 15
                )
                parts.append(
                    (
                        segment,
                        offset + np.arange(10, 10 + len(w)),
                        [t.isoformat() for t, _ in rows[9:-5]],
                        w,
                    )
                )
            offset += len(rows)
        yield phone, dict(
            segment=np.concatenate([np.full(len(w), s) for s, _, _, w in parts]),
            origin=np.concatenate([o for _, o, _, _ in parts]),
            stamp=np.concatenate([t for _, _, t, _ in parts]),
            data=np.concatenate([w for _, _, _, w in parts]),
        )
