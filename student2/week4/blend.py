"""Causal rolling errors. Reset histories whenever a trace gap is encountered."""

import numpy as np


def blend(raw, rec, k, tau):
    out = raw.copy()
    for seg in np.unique(rec["segment"]):
        mask = rec["segment"] == seg
        forecasts = raw[mask]
        observed = rec["data"][mask, 9]
        # At origin t, only forecasts issued at or before t-h have matured.
        for h in range(1, 6):
            errors = abs(forecasts[:-h, h - 1] - observed[h:])
            n = len(errors)
            if not n:
                continue
            ends = np.arange(1, n + 1)
            starts = np.maximum(0, ends - k)

            def sums(v):
                prefix = np.r_[0, np.cumsum(v)]
                return prefix[ends] - prefix[starts]

            relative = sums(errors) / np.maximum(
                sums(observed[h:]), 1e-6 * (ends - starts)
            )
            w = np.exp(-relative / tau)
            col = out[mask, h - 1]
            col[h:] = w * forecasts[h:, h - 1] + (1 - w) * observed[h:]
            out[mask, h - 1] = col
    return out
