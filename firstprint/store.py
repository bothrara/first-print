"""Every number together with the time it was known. A value is stored once, from the vintage that brought it until the vintage that changed or dropped it."""
from __future__ import annotations

import re
import subprocess
import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

BASE = "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/"
RAW = Path("data/raw")
NEVER = "9999-12"


def download() -> None:
    """One file a month: every version of the data since August 1999."""
    RAW.mkdir(parents=True, exist_ok=True)

    def get(url, to):
        subprocess.run(["curl", "-sSLf", "--retry", "3", "-o", to, BASE + url], check=True)
    for z, d in (("historical_fred-md.zip", "h1"), ("historical-vintages-of-fred-md-2015-01-to-2025-12.zip", "h2"), ("fred-md_appendix0324.zip", "app")):
        if not (RAW / d).exists():
            get(z, RAW / z)
            with zipfile.ZipFile(RAW / z) as f:
                for i in f.infolist():
                    if not i.is_dir():
                        (RAW / d).mkdir(exist_ok=True)
                        (RAW / d / Path(i.filename).name).write_bytes(f.read(i))
            (RAW / z).unlink()
    for m in range(1, 12):
        if not (RAW / f"2026-{m:02d}.csv").exists():
            get(f"monthly/2026-{'rev-' if m == 8 else ''}{m:02d}-md.csv", RAW / f"2026-{m:02d}.csv")


def files() -> dict[str, Path]:
    out = {}
    for f in sorted(RAW.rglob("*.csv")):
        m = re.search(r"(\d{4})[-m](\d{2})\.csv$", f.name)
        if m:
            out[f"{m[1]}-{m[2]}"] = f
    return dict(sorted(out.items()))


def read(path) -> pd.DataFrame:
    """One vintage as months by series. The second line of newer files holds transform codes, not data."""
    d = pd.read_csv(path, skipinitialspace=True, low_memory=False)
    d = d.rename(columns={d.columns[0]: "month"})
    d = d[d.month.astype(str).str.match(r"\d+/\d+/\d+")]
    d["month"] = pd.to_datetime(d.month, format="%m/%d/%Y").dt.strftime("%Y-%m")
    d.columns = [c.strip().replace("&", "and").replace(" ", "_").replace(":", "") for c in d.columns]
    return d.set_index("month").apply(pd.to_numeric, errors="coerce")


def same(a, b):
    """Equal up to the way numbers are written in the files."""
    return (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= 1e-9 * np.maximum(np.abs(a), np.abs(b)))


def intervals(vintages) -> pd.DataFrame:
    """vintages: pairs of name and table, in order. Returns series, month, value, known_from, known_to."""
    now, since, out = {}, {}, []

    def close(s, idx, vals, start, mask, v):
        k = np.flatnonzero(mask & ~np.isnan(vals))
        if len(k):
            out.append(pd.DataFrame(dict(series=s, month=idx[k], value=vals[k], known_from=start[k], known_to=v)))
    for v, t in vintages:
        for s in set(now) | set(t.columns):
            new = t[s] if s in t.columns else pd.Series(dtype=float)
            old = now.get(s, pd.Series(dtype=float))
            idx = old.index.union(new.index)
            a, b = old.reindex(idx).to_numpy(float), new.reindex(idx).to_numpy(float)
            start = since[s].reindex(idx).to_numpy(object) if s in since else np.full(len(idx), None, object)
            changed = ~same(a, b)
            close(s, idx.to_numpy(), a, start, changed, v)
            now[s], since[s] = pd.Series(np.where(changed, b, a), idx), pd.Series(np.where(changed, v, start), idx)
    for s in now:
        close(s, now[s].index.to_numpy(), now[s].to_numpy(), since[s].to_numpy(object), np.ones(len(now[s]), bool), NEVER)
    return pd.concat(out, ignore_index=True)


class Store:
    def __init__(self, path="data/firstprint.duckdb", read_only=True):
        self.db = duckdb.connect(str(path), read_only=read_only)

    def as_of(self, vintage: str, series=None) -> pd.DataFrame:
        """The table exactly as it was known in that month."""
        pick = "and series in (select unnest(?))" if series else ""
        d = self.db.execute(f"select month, series, value from facts where known_from <= ? and known_to > ? {pick}", [vintage, vintage] + ([list(series)] if series else [])).df()
        return d.pivot(index="month", columns="series", values="value")

    def history(self, series: str, month: str) -> pd.DataFrame:
        """Every value one number ever had."""
        return self.db.execute("select value, known_from, known_to from facts where series = ? and month = ? order by known_from", [series, month]).df()

    def first(self, series: str, wait: int = 0) -> pd.Series:
        """The first published value of each month, or the value known some vintages later. This is what a trader saw."""
        q = """with f as (select month, min(known_from) k from facts where series = ? group by 1), v as (select vintage, row_number() over (order by vintage) n from vintages)
               select f.month, x.value from f join v a on a.vintage = f.k join v b on b.n = a.n + ? join facts x on x.series = ? and x.month = f.month and x.known_from <= b.vintage and x.known_to > b.vintage order by 1"""
        return self.db.execute(q, [series, wait, series]).df().set_index("month").value


def build(path="data/firstprint.duckdb") -> dict:
    fs = files()
    t = intervals((v, read(f)) for v, f in fs.items())
    Path(path).unlink(missing_ok=True)
    db = duckdb.connect(path)
    db.execute("create table facts as select * from t order by series, month, known_from")
    v = pd.DataFrame(dict(vintage=list(fs)))
    db.execute("create table vintages as select * from v")
    n = sum(int(read(f).notna().sum().sum()) for f in list(fs.values()))
    db.close()
    return dict(vintages=len(fs), series=int(t.series.nunique()), stored=len(t), if_copied=n, megabytes=round(Path(path).stat().st_size / 1e6, 1))


if __name__ == "__main__":
    download()
    print(build())
