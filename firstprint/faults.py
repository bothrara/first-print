"""Puts one known mistake into a real vintage and looks if the checks see it. The mistakes are the kind a data vendor makes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .checks import compare, spikes, stale
from .store import Store


def last(x):
    return x.dropna().index[-1]


def decimal(x, r, other):
    x[last(x)] *= r.choice([10, .1])


def swapped(x, r, other):
    x[last(x)] = other.dropna().iloc[-1]


def unit(x, r, other):
    x *= r.choice([1000, .001, 100])


def frozen(x, r, other):
    x[last(x)] = x.dropna().iloc[-2]


def hole(x, r, other):
    k = x.dropna().index
    x[k[-r.integers(5, 60)]] = np.nan


def cut(x, r, other):
    x[x.index < x.dropna().index[r.integers(12, 200)]] = np.nan


def unadjusted(x, r, other):
    """The raw version was delivered instead of the adjusted one: a typical seasonal pattern of 5% appears."""
    m = r.normal(0, .05, 12)
    x *= np.exp((m - m.mean())[pd.PeriodIndex(x.index, freq="M").month - 1])


FAULTS = {"Decimal point moved in the newest value": decimal, "Newest value from another series": swapped, "Unit changed for the whole series": unit, "Newest value not updated": frozen, "One month missing inside": hole, "Early history cut off": cut,
          "Seasonal adjustment missing": unadjusted}


def test(n=150, seed=4, since="2015-02", until="2027") -> dict:
    s, r = Store(), np.random.default_rng(seed)
    names = [v for (v,) in s.db.execute("select vintage from vintages where vintage between ? and ? order by 1", [since, until]).fetchall()]
    picks = sorted(r.choice(len(names) - 1, 30, replace=False))
    hit, tried, quiet = {k: 0 for k in FAULTS}, {k: 0 for k in FAULTS}, 0
    clean = 0
    for p in picks:
        a, b = s.as_of(names[p]), s.as_of(names[p + 1])
        ok = [c for c in a.columns.intersection(b.columns) if (b[c].dropna() > 0).all() and b[c].notna().sum() > 200 and b[c].last_valid_index() > a[c].last_valid_index()]
        for c in r.choice(ok, 5 * len(FAULTS), replace=False) if len(ok) >= 5 * len(FAULTS) else ok:
            k = list(FAULTS)[sum(tried.values()) % len(FAULTS)]
            look = lambda new: {x for x, _ in compare(a[c], new) + spikes(a[c], new) + stale(new, a[c])}
            before = look(b[c])
            clean, quiet = clean + 1, quiet + (not before)
            bad = b[c].copy()
            FAULTS[k](bad, r, b[r.choice([o for o in ok if o != c])])
            tried[k] += 1
            hit[k] += bool(look(bad) - before)
    return dict(found={k: f"{hit[k]} of {tried[k]}" for k in FAULTS}, clean_series_checked=clean, clean_and_quiet=quiet)


if __name__ == "__main__":
    o = test()
    Path("results/faults.json").write_text(json.dumps(o, indent=1))
    print(json.dumps(o, indent=1))
