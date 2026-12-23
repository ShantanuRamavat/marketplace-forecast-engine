"""Figures for the hourly forecast, drawn from the tables in reports/.

    python -m mfe.forecast.figures [backtest|holdout]
"""
from __future__ import annotations

import sys

import pandas as pd

from mfe.config import REPORTS
from mfe.plotting import INK2, SERIES, plt, save


def main(tag: str = "backtest") -> None:
    h = pd.read_csv(REPORTS / f"forecast_{tag}_h.csv")
    b = pd.read_csv(REPORTS / f"forecast_{tag}_size_bucket.csv")
    b = b.set_index("size_bucket").loc[
        [x for x in ("tiny(<1/h)", "small(1-10/h)", "medium(10-50/h)", "large(50+/h)")
         if x in set(b.size_bucket)]].reset_index()
    sp = pd.read_csv(REPORTS / f"forecast_{tag}_special.csv")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4))
    a1.plot(h.h, 100 * h.naive_wape, color=SERIES[1], label="Same hour last week")
    a1.plot(h.h, 100 * h.cal_wape, color=SERIES[0], label="LightGBM")
    a1.set(ylim=(0, None), xlabel="Hours ahead", ylabel="WAPE, %", xticks=[1, 6, 12, 18, 24])
    a1.set_title("Forecast error by horizon")
    a1.legend(loc="lower right")

    rows = [(r.size_bucket.replace("(", "\n("), r.raw_coverage80, r.cal_coverage80)
            for r in b.itertuples()]
    rows += [("ordinary\ndays" if r.special == 0 else "holidays", r.raw_coverage80, r.cal_coverage80)
             for r in sp.itertuples()]
    x = range(len(rows))
    a2.axhline(80, color=INK2, lw=1, ls="--")
    a2.plot(x, [100 * r[1] for r in rows], "o", ms=8, color=SERIES[1], label="Uncalibrated")
    a2.plot(x, [100 * r[2] for r in rows], "o", ms=8, color=SERIES[0], label="Conformal")
    a2.set_xticks(list(x), [r[0] for r in rows], fontsize=8)
    a2.set(ylabel="Actuals inside the 80% interval, %", ylim=(40, 100))
    a2.set_title("Interval coverage by zone size and day type")
    a2.legend(loc="lower right", ncols=2)
    save(fig, f"forecast_{tag}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
