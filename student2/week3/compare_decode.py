"""Compare measured queue waits with the corresponding simulated chunks."""

from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def main():
    data = pd.read_csv(HERE / "decode_log.csv")
    source = pd.read_csv(HERE / "playback_inputs.csv")
    keys = ["phone", "mode", "chunk", "kbps"]
    merged = data.merge(source, on=keys, validate="one_to_one")
    assert len(merged) == len(data) == 480
    np.testing.assert_allclose(merged.simulated_rebuf_s, merged.rebuf_s)
    rows = []
    prior = pd.read_csv(HERE / "stalls.csv").set_index(["phone", "mode"])
    for (phone, mode), group in data.groupby(["phone", "mode"]):
        assert group.chunk.tolist() == list(range(1, 49))
        assert (group.play_s >= 3.99).all() and (group.bytes > 0).all()
        rates = group.kbps.to_numpy() / 1000
        wait = group.stall_s.sum()
        start = group.startup_s.sum()
        quality = rates.sum() - abs(np.diff(rates)).sum()
        base = prior.loc[(phone, mode)]
        np.testing.assert_allclose(
            quality - 4.3 * group.simulated_rebuf_s.sum(), base.qoe
        )
        rows.append(
            dict(
                phone=phone,
                mode=mode,
                startup_s=start,
                wait_s=wait,
                empty_events=(group.stall_s > 0).sum(),
                proxy_qoe=quality - 4.3 * (start + wait),
                sim_startup_s=base.startup_s,
                sim_stall_s=base.stall_s,
                sim_qoe=base.qoe,
            )
        )
    result = pd.DataFrame(rows)
    assert result.groupby("phone")["mode"].nunique().eq(2).all()
    result.to_csv(HERE / "decode_summary.csv", index=False)
    print(result.round(3).to_string(index=False))
    print(result.groupby("mode").sum(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
