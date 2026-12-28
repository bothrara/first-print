"""Looks at each new vintage and says what kind of change happened to each series. Normal revisions stay quiet.

The limits were set on the vintages up to December 2014 and then left alone.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def growth(x: np.ndarray, logs: bool) -> np.ndarray:
    return np.diff(np.log(x)) if logs else np.diff(x)


def seasonality(x: pd.Series, years=12) -> float:
    """Share of the month to month movement that the calendar month explains, corrected for chance. Near 0 for adjusted data."""
    x = x.dropna().iloc[-12 * years - 1:]
    if len(x) < 60:
        return 0.0
    g = pd.Series(growth(x.to_numpy(), bool((x > 0).all())), index=x.index[1:].str[5:])
    g = g.clip(*g.quantile([.02, .98]))
    r2 = 1 - ((g - g.groupby(level=0).transform("mean")) ** 2).sum() / ((g - g.mean()) ** 2).sum()
    n = len(g)
    return max(0.0, 1 - (1 - r2) * (n - 1) / (n - 12))


def compare(old: pd.Series, new: pd.Series) -> list[tuple[str, str]]:
    """What happened between two versions of one series."""
    out = []
    a, b = old.dropna(), new.dropna()
    if a.empty or b.empty:
        return out
    if b.index[-1] < a.index[-1]:
        out.append(("end lost", f"ended {a.index[-1]}, now {b.index[-1]}"))
    both = a.index.intersection(b.index)
    lost, more = int((a.index < b.index[0]).sum()), int((b.index < a.index[0]).sum())
    holes = len(a.index[(a.index > b.index[0]) & (a.index < b.index[-1])].difference(b.index))
    if lost > 1:
        out.append(("history lost", f"{lost} early months gone, starts {b.index[0]}"))
    if more > 1:
        out.append(("history gained", f"{more} early months new, starts {b.index[0]}"))
    if holes:
        out.append(("gap", f"{holes} months missing inside"))
    x, y = a[both].to_numpy(), b[both].to_numpy()
    if len(both) < 36:                                        # after a loss of history only a few months are left to compare
        if len(both) >= 6 and (x > 0).all() and (y > 0).all():
            r = np.log(y / x)
            if abs(np.median(r)) > .012 and np.ptp(r) < .2 * abs(np.median(r)):
                out.append(("level", f"all values times {np.exp(np.median(r)):.4g}"))
        return out
    moved = np.abs(y - x) > 1e-6 * np.maximum(np.abs(x), 1e-9)
    if not moved.any():
        return out
    logs = bool((x > 0).all() and (y > 0).all())
    gx, gy = growth(x, logs), growth(y, logs)
    size = np.median(np.abs(gx - np.median(gx))) * 1.4826 or np.std(gx) or 1e-9
    if logs:
        ratio = np.log(y / x)
        level, wobble = np.median(ratio), np.median(np.abs(ratio - np.median(ratio)))
        # The whole history moves by one factor while growth stays the same: a new base year or unit, not news about the economy.
        clear = abs(level) > .012 and (abs(level) > 3 * wobble or abs(level) > .3)
        small = abs(level) > .002 and wobble < .02 * abs(level)   # a tiny shift counts only if it is the same shift nearly everywhere
        if (clear or small) and np.mean(np.sign(ratio) == np.sign(level)) > .75 and np.median(np.abs(gx - gy)) < .5 * size:
            out.append(("level", f"all values times {np.exp(level):.4g}"))
            y = y / np.exp(level)
    s0, s1 = seasonality(a), seasonality(b)
    if abs(s1 - s0) > .25:
        out.append(("seasonality", f"calendar month explains {s0:.0%} before, {s1:.0%} now"))
    # Old history is rewritten: months that had been stable for years get different growth rates.
    settled = np.arange(len(gx)) < len(gx) - 60
    if settled.sum() > 24 and not any(k == "seasonality" for k, _ in out):
        d = np.abs(gx - gy)[settled]
        if np.quantile(d, .8) > .35 * size and np.corrcoef(gx[settled], gy[settled])[0, 1] < .93:
            out.append(("definition", f"growth of settled history changed, correlation {np.corrcoef(gx[settled], gy[settled])[0, 1]:.2f}"))
    return out


def spikes(old: pd.Series, new: pd.Series) -> list[tuple[str, str]]:
    """A single month that jumps away and comes back at once, or a revision far outside the usual, points to a typing or unit error."""
    b = new.dropna()
    if len(b) < 60:
        return []
    out = []
    x = b.to_numpy()
    logs = bool((x > 0).all())
    g = growth(x, logs)
    # Calm decades must not make a wild year look like an error, so the usual step is the larger of all time and the last three years.
    size = max(np.median(np.abs(g - np.median(g))) * 1.4826, np.median(np.abs(g[-37:-1] - np.median(g[-37:-1]))) * 1.4826) or np.std(g) or 1e-9
    a = old.reindex(b.index).to_numpy()
    for i in range(max(1, len(x) - 24), len(x)):             # only the last two years, older months were checked when they were new
        up, back = g[i - 1] / size, (g[i] / size if i < len(g) else None)
        changed = np.isnan(a[i]) or abs(a[i] - x[i]) > 1e-6 * max(abs(x[i]), 1e-9)
        if changed and abs(up) > 12 and (back is None or (abs(back) > 12 and np.sign(back) != np.sign(up))) and (not logs or abs(g[i - 1]) > .25) and abs(x[i] - x[i - 1]) > 6 * np.median(np.abs(np.diff(x[-121:]))):
            out.append(("spike", f"{b.index[i]} moved {up:.0f} times the usual step"))
    return out


def stale(b: pd.Series, a: pd.Series, limit=.01) -> list[tuple[str, str]]:
    """The newest value repeats the one before to the last digit, although this series almost never does that."""
    x = b.dropna().to_numpy()
    if len(x) < 60 or len(b.dropna()) <= len(a.dropna()) or x[-1] != x[-2]:
        return []
    ties = np.mean(np.diff(x[:-1])[-240:] == 0)
    return [("repeated", f"newest value equals the month before, which happened in {ties:.1%} of earlier months")] if ties <= limit else []


def match(gone: dict[str, pd.Series], came: dict[str, pd.Series]) -> list[tuple[str, str, str]]:
    """A series that leaves in the same vintage in which a very similar one arrives was replaced, not dropped."""
    out = []
    for s, x in gone.items():
        best = None
        for t, y in came.items():
            d = pd.concat([x, y], axis=1).dropna().to_numpy()
            if len(d) < 36 or (d <= 0).any():
                continue
            c = np.corrcoef(growth(d[:, 0], True), growth(d[:, 1], True))[0, 1]
            if c > .6 and (best is None or c > best[0]):
                best = (c, t)
        if best:
            out.append((s, best[1], f"by {best[1]}, growth correlation {best[0]:.2f}"))
    return out


def vintage(old: pd.DataFrame, new: pd.DataFrame) -> list[tuple[str, str, str]]:
    """All findings for one new vintage: series, kind, detail."""
    old, new = old.dropna(axis=1, how="all"), new.dropna(axis=1, how="all")
    gone, came = set(old) - set(new), set(new) - set(old)
    out, used = [], set()
    for s, t, why in match({s: old[s] for s in gone}, {t: new[t] for t in came}):
        out.append((s, "replaced", why))
        used |= {s, t}
    out += [(s, "removed", "") for s in sorted(gone - used)] + [(s, "added", "") for s in sorted(came - used)]
    for s in sorted(set(old) & set(new)):
        out += [(s, k, d) for k, d in compare(old[s], new[s]) + spikes(old[s], new[s]) + stale(new[s], old[s])]
    return out


def run(tables) -> pd.DataFrame:
    """tables: pairs of vintage and table, in order."""
    out, prev = [], None
    for v, t in tables:
        if prev is not None:
            out += [(v, *f) for f in vintage(prev, t)]
        prev = t
    return pd.DataFrame(out, columns=["vintage", "series", "kind", "detail"])


def score(found: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    key = set(zip(found.vintage, found.series, found.kind))
    return truth.assign(found=[(r.vintage, r.series, r.kind) in key for r in truth.itertuples()], other=[", ".join(found[(found.vintage == r.vintage) & (found.series == r.series)].kind) for r in truth.itertuples()])


if __name__ == "__main__":
    from .store import files, read
    f = run((v, read(p)) for v, p in files().items())
    f.to_csv("results/findings.csv", index=False)
    t = score(f, pd.read_csv("docs/documented_changes.csv"))
    t.to_csv("results/documented_check.csv", index=False)
    for name, part, ff in (("to 2014", t[t.vintage < "2015"], f[f.vintage < "2015"]), ("from 2015", t[t.vintage >= "2015"], f[f.vintage >= "2015"])):
        print(name, "found", part.found.sum(), "of", len(part), "| findings", ff.kind.value_counts().to_dict())
        print(part[~part.found].to_string())
