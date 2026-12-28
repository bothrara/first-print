"""Seasonal adjustment with calendar effects, checked against the numbers the statistics offices publish."""
from __future__ import annotations

import json
import subprocess
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from statsmodels.tsa.seasonal import STL

PAIRS = {"Payroll employment": ("PAYNSA", "PAYEMS"), "Retail sales": ("RSAFSNA", "RSAFS"), "Retail sales, building supplies": ("MRTSSM444USN", "MRTSSM444USS"), "Housing starts": ("HOUSTNSA", "HOUST"),
         "Consumer prices": ("CPIAUCNS", "CPIAUCSL"), "New orders, durable goods": ("UMDMNO", "DGORDER"), "Unemployment rate": ("UNRATENSA", "UNRATE")}


def fred(i: str) -> pd.Series:
    f = Path(f"data/raw/fred_{i}.csv")
    if not f.exists():
        f.write_text(subprocess.run(["curl", "-sSLf", "--retry", "3", f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={i}"], check=True, capture_output=True, text=True).stdout)
    d = pd.read_csv(StringIO(f.read_text()), na_values=".")
    return pd.Series(d.iloc[:, 1].to_numpy(float), pd.DatetimeIndex(d.iloc[:, 0]), name=i).dropna()


def easter(y: int) -> pd.Timestamp:
    a, b, c = y % 19, y // 100, y % 100
    h = (19 * a + b - b // 4 - (b - (b + 8) // 25 + 1) // 3 + 15) % 30
    e = (32 + 2 * (b % 4) + 2 * (c // 4) - h - c % 4) % 7
    m = (a + 11 * h + 22 * e) // 451
    return pd.Timestamp(y, (h + e - 7 * m + 114) // 31, (h + e - 7 * m + 114) % 31 + 1)


def calendar(idx: pd.DatetimeIndex) -> pd.DataFrame:
    """What is different about this month's calendar: how often each weekday occurs, leap February, Easter, and holidays that fall on a working day."""
    out = {}
    hol = USFederalHolidayCalendar().holidays(idx[0], idx[-1] + pd.offsets.MonthEnd(1))
    for t in idx:
        days = pd.date_range(t, t + pd.offsets.MonthEnd(1))
        n = np.bincount(days.day_of_week, minlength=7)
        e = easter(t.year)
        before = pd.date_range(e - pd.Timedelta(days=8), e - pd.Timedelta(days=1))
        out[t] = [*(n[:6] - n[6]), (len(days) - 28.25) * (t.month == 2), np.mean(before.month == t.month), int(((hol >= days[0]) & (hol <= days[-1])).sum())]
    d = pd.DataFrame(out, index=["mon", "tue", "wed", "thu", "fri", "sat", "leap", "easter", "holidays"]).T.astype(float)
    return d - d.groupby(d.index.month).transform("mean")     # the part that repeats every year belongs to the season


def adjust(x: pd.Series, with_calendar=True, logs=True) -> pd.Series:
    y = np.log(x) if logs else x.copy()
    effect = pd.Series(0.0, y.index)
    if with_calendar:
        c = calendar(y.index)
        rest = STL(y, period=12, seasonal=13, robust=True).fit().resid
        # Month to month changes, large ones held back, so that a crisis does not decide what a Saturday is worth.
        d, dc = rest.diff().dropna(), c.diff().dropna()
        w = np.minimum(1, 2 * d.abs().median() * 1.4826 / d.abs().clip(lower=1e-12))
        b = np.linalg.lstsq(dc.to_numpy() * w.to_numpy()[:, None], (d * w).to_numpy(), rcond=None)[0]
        se = np.sqrt(np.diag(np.linalg.pinv((dc.T * w) @ dc)) * ((d - dc @ b) * w).var())
        keep = np.abs(b) > 2 * se
        effect = (c.loc[:, keep] * b[keep]).sum(axis=1)
    s = STL(y - effect, period=12, seasonal=13, robust=True).fit().seasonal
    z = y - effect - s
    return np.exp(z) if logs else z


def check() -> dict:
    out = {}
    for name, (raw, official) in PAIRS.items():
        x, o = fred(raw), fred(official)
        k = x.index.intersection(o.index)
        k = k[k >= "1992-01-01"]
        k = pd.date_range(k[0], k[-1], freq="MS")
        x, o = x.reindex(k).interpolate(), o.reindex(k).interpolate()
        logs = "rate" not in name
        g = (lambda s: 100 * np.log(s).diff().dropna()) if logs else (lambda s: s.diff().dropna())
        err = lambda s: round(float(np.median(np.abs(g(s) - g(o)))), 3)
        out[name] = dict(official_typical_move=round(float(np.median(np.abs(g(o)))), 3), not_adjusted=err(x), season_only=err(adjust(x, False, logs)), with_calendar=err(adjust(x, True, logs)), correlation=round(float(np.corrcoef(g(adjust(x, True, logs)), g(o))[0, 1]), 3))
    return out


if __name__ == "__main__":
    r = check()
    Path("results/seasonal.json").write_text(json.dumps(r, indent=1))
    print(pd.DataFrame(r).T.to_string())
