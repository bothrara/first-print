"""What does it cost to test a forecast on today's data? The same model, run on three versions of history:

today     today's numbers, every month available on its last day
lag       today's numbers, but only months that had been published
known     exactly the table that was known then
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .store import Store

TARGETS = {"INDPRO": "Industrial production", "PAYEMS": "Payroll employment", "CUMFNS": "Capacity use", "UNRATE": "Unemployment rate"}
H = 3                                                         # months ahead


def codes() -> dict[str, int]:
    d = pd.read_csv(next(Path("data/raw/app").glob("*updated_appendix.csv")), encoding="latin-1")
    return {str(f).strip().replace("&", "and").replace(" ", "_").replace(":", ""): int(t) for f, t in zip(d.fred, d.tcode)}


def stationary(t: pd.DataFrame, code: dict[str, int]) -> pd.DataFrame:
    """The published transform of every series: difference, growth, or change of growth."""
    out = {}
    for s in t.columns.intersection(list(code)):
        x, c = t[s], code[s]
        if c >= 4:
            x = np.log(x.where(x > 0))
        out[s] = x if c in (1, 4) else x.diff() if c in (2, 5) else x.diff().diff() if c in (3, 6) else t[s].pct_change(fill_method=None).diff()
    return pd.DataFrame(out)


def ahead(x: pd.Series, name: str) -> pd.Series:
    """Change over the next H months, in percent or in points for rates."""
    return (x.shift(-H) - x) if name in ("UNRATE", "CUMFNS") else 100 * np.log(x.shift(-H) / x)


def predict(z: pd.DataFrame, level: pd.Series, name: str, end: str, ridge=300.0) -> float | None:
    """Ridge regression on the newest value of every series. Old rows are built with the same delays as the newest row."""
    z = z.loc[:end]
    seen = z.notna().iloc[::-1].to_numpy().argmax(axis=0)     # months since the last value
    keep = (seen <= 4) & (z.notna().mean().to_numpy() > .6)
    x = np.column_stack([z.iloc[:, j].shift(seen[j]).to_numpy() for j in np.flatnonzero(keep)])
    y = ahead(level.reindex(z.index), name).to_numpy()
    past = (np.arange(len(z)) < len(z) - 1) & ~np.isnan(y) & (np.isnan(x).mean(axis=1) < .2)
    if past.sum() < 200:
        return None
    mid = np.nanmedian(x[past], axis=0)
    size = 1.4826 * np.nanmedian(np.abs(x[past] - mid), axis=0) + 1e-12
    x = np.nan_to_num(np.clip((x - mid) / size, -5, 5))
    a, b = x[past], y[past]
    w = np.linalg.solve(a.T @ a + ridge * np.eye(a.shape[1]), a.T @ (b - b.mean()))
    return float(b.mean() + x[-1] @ w)


def run(first="2003-01", last="2026-06") -> pd.DataFrame:
    s = Store()
    names = [v for (v,) in s.db.execute("select vintage from vintages order by 1").fetchall()]
    today = s.as_of(names[-1])
    code = codes()
    z_today = stationary(today, code)
    rows = []
    for v in names:
        if not first <= v <= last:
            continue
        then = s.as_of(v)
        z_then = stationary(then, code)
        shown = z_then.notna().reindex(index=z_today.index, columns=z_today.columns, fill_value=False)
        for n, label in TARGETS.items():
            known_target = today[n].where(then[n].reindex(today.index).notna())
            truth = ahead(today[n], n).get(v)
            rows.append(dict(vintage=v, target=label, truth=truth, today=predict(z_today, today[n].loc[:v], n, v), lag=predict(z_today.where(shown), known_target, n, v), known=predict(z_then, then[n], n, v),
                             mean=float(ahead(known_target, n).loc[:v].mean())))
    return pd.DataFrame(rows)


def spread(g: pd.DataFrame, draws=4000, block=12) -> list[float]:
    """90% range for how many points 'today' overstates, from resampling whole years, because errors of neighboring months are alike."""
    r, n = np.random.default_rng(0), len(g)
    e = {k: ((g[k] - g.truth) ** 2).to_numpy() for k in ("today", "known", "mean")}
    i = (r.integers(0, n, (draws, n // block + 1))[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n] % n
    d = 100 * (e["known"][i].mean(1) - e["today"][i].mean(1)) / e["mean"][i].mean(1)
    return [round(float(x), 1) for x in np.quantile(d, [.05, .95])]


def summary(r: pd.DataFrame) -> dict:
    out = {}
    calm = ~r.vintage.between("2019-12", "2020-12")
    for part, m in (("all months", r.truth.notna()), ("without 2020", calm & r.truth.notna())):
        for t, g in r[m].groupby("target"):
            e = {k: float(np.sqrt(((g[k] - g.truth) ** 2).mean())) for k in ("today", "lag", "known", "mean")}
            gain = {k: round(100 * (1 - (e[k] / e["mean"]) ** 2), 1) for k in ("today", "lag", "known")}
            out.setdefault(part, {})[t] = dict(months=len(g), explained_percent=gain, overstated=round(gain["today"] - gain["known"], 1), range=spread(g))
    return out


if __name__ == "__main__":
    r = run()
    r.round(4).to_csv("results/lookahead.csv", index=False)
    o = summary(r)
    Path("results/lookahead.json").write_text(json.dumps(o, indent=1))
    print(json.dumps(o, indent=1))
