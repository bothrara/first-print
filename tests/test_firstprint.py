import numpy as np
import pandas as pd
import pytest

from firstprint import checks, seasonal, store
from firstprint.lookahead import predict, stationary


def months(n, start="1990-01"):
    return pd.period_range(start, periods=n, freq="M").strftime("%Y-%m")


def walk(n, seed=0, start="1990-01"):
    r = np.random.default_rng(seed)
    return pd.Series(100 * np.exp(np.cumsum(r.normal(.002, .01, n))), months(n, start))


def make(tmp_path, tables):
    t = store.intervals(tables)
    s = store.Store(tmp_path / "x.duckdb", read_only=False)
    s.db.execute("create table facts as select * from t")
    v = pd.DataFrame(dict(vintage=[v for v, _ in tables]))
    s.db.execute("create table vintages as select * from v")
    return s


def test_every_vintage_comes_back_exactly(tmp_path):
    r = np.random.default_rng(0)
    tables, x = [], pd.DataFrame(dict(a=walk(80), b=walk(80, 1)))
    for k in range(12):                                       # new months, revisions, holes, a series that leaves and returns
        x = x.reindex(months(80 + k))
        x.iloc[-1] = r.normal(100, 1, 2)
        x.iloc[r.integers(0, 80, 5), 0] += r.normal(0, 1, 5)
        x.iloc[r.integers(0, 80), 1] = np.nan
        tables.append((f"2000-{k + 1:02d}", x[["a"]].copy() if k in (4, 5) else x.copy()))
    s = make(tmp_path, tables)
    for v, t in tables:
        pd.testing.assert_frame_equal(s.as_of(v).sort_index(), t.dropna(how="all"), check_names=False, check_freq=False, check_index_type=False)


def test_first_print_and_history(tmp_path):
    t = [("2000-01", pd.DataFrame(dict(a=[1.0]), ["1999-12"])), ("2000-02", pd.DataFrame(dict(a=[1.5, 2.0]), ["1999-12", "2000-01"])), ("2000-03", pd.DataFrame(dict(a=[1.7, 2.0]), ["1999-12", "2000-01"]))]
    s = make(tmp_path, t)
    assert s.first("a").to_dict() == {"1999-12": 1.0, "2000-01": 2.0}
    assert s.first("a", 1).to_dict() == {"1999-12": 1.5, "2000-01": 2.0}
    assert s.history("a", "1999-12").value.tolist() == [1.0, 1.5, 1.7]


def kinds(a, b):
    return {k for k, _ in checks.compare(a, b)}


def test_normal_news_is_quiet_and_changes_are_named():
    a = walk(300)
    b = walk(301)
    b.iloc[-14:-1] *= 1 + np.random.default_rng(1).normal(0, .002, 13)
    assert kinds(a, b) == set()
    assert kinds(a, a * 1.12) == {"level"}
    assert kinds(a, a * 1000) == {"level"}
    assert kinds(a, a.iloc[40:]) == {"history lost"}
    assert kinds(a, a.drop(a.index[200])) == {"gap"}
    assert kinds(a, a.iloc[:-1]) == {"end lost"}
    season = np.tile(np.random.default_rng(2).normal(0, .05, 12), 25)
    assert "seasonality" in kinds(a, a * np.exp(season))
    assert "definition" in kinds(a, walk(300, 5))


def test_a_replaced_series_is_not_called_dropped():
    a, b = walk(300), walk(300, 3)
    old, new = pd.DataFrame(dict(x=a, y=b)), pd.DataFrame(dict(z=a * 2.5, y=b))
    assert [(s, k) for s, k, _ in checks.vintage(old, new)] == [("x", "replaced")]


def test_spike_and_repeat():
    a, b = walk(300), walk(301)
    b.iloc[-1] *= 10
    assert checks.spikes(a, b)
    b.iloc[-1] = b.iloc[-2]
    assert checks.stale(b, a) and not checks.stale(walk(301), a)


def test_easter():
    assert [str(seasonal.easter(y).date()) for y in (1999, 2008, 2024, 2026)] == ["1999-04-04", "2008-03-23", "2024-03-31", "2026-04-05"]


def test_calendar_effects_are_found():
    i = pd.date_range("1995-01-01", "2020-12-01", freq="MS")
    c = seasonal.calendar(i)
    r = np.random.default_rng(0)
    truth = pd.Series(np.exp(np.cumsum(r.normal(.002, .004, len(i)))), i)
    raw = truth * np.exp(np.tile(r.normal(0, .05, 12), 26) + .01 * c.sat + .02 * c.easter)
    e = lambda x: (np.log(x).diff() - np.log(truth).diff()).abs().median()
    assert e(seasonal.adjust(raw)) < .5 * e(seasonal.adjust(raw, False)) < .5 * e(raw)


def test_a_forecast_does_not_use_later_months():
    n = 420
    t = pd.DataFrame({f"s{k}": walk(n, k) for k in range(6)})
    z = stationary(t, {c: 5 for c in t})
    v = t.index[400]
    seen = t.s0.where(t.index <= v)
    changed = z.copy()
    changed.loc[changed.index > v] = 99.0
    assert predict(z, seen, "INDPRO", v) == pytest.approx(predict(changed, seen, "INDPRO", v))
