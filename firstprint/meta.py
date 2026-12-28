"""A catalog of every series. What can be measured is measured: how late it is published and how much it is revised."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .checks import seasonality
from .lookahead import codes
from .store import RAW, Store

GROUPS = {1: "output and income", 2: "labor market", 3: "housing", 4: "consumption, orders, inventories", 5: "money and credit", 6: "interest and exchange rates", 7: "prices", 8: "stock market"}
CODES = {1: "level", 2: "difference", 3: "second difference", 4: "log", 5: "growth", 6: "change of growth", 7: "change of percent change"}


def catalog(s: Store, since="2010-01") -> pd.DataFrame:
    a = pd.read_csv(next((RAW / "app").glob("*updated_appendix.csv")), encoding="latin-1")
    a.index = [str(f).strip().replace("&", "and").replace(" ", "_").replace(":", "") for f in a.fred]
    code, today = codes(), s.as_of("2026-11")
    delay = s.db.execute("""with last as (select v.vintage, f.series, max(f.month) m from vintages v join facts f on f.known_from <= v.vintage and f.known_to > v.vintage where v.vintage >= ? group by all)
        select series, median(date_diff('month', (m || '-01')::date, (vintage || '-01')::date)) d, max(date_diff('month', (m || '-01')::date, (vintage || '-01')::date)) worst from last group by 1""", [since]).df().set_index("series")
    span = s.db.execute("select series, min(known_from) first_vintage, max(case when known_to = '9999-12' then '' else known_to end) last_change, count(*) versions, count(distinct month) n_months from facts group by 1").df().set_index("series")
    rows = []
    for x in sorted(span.index):
        rev = {}
        if x in today and x in code:
            for k in (1, 12):
                f, l = s.first(x), s.first(x, k)
                j = pd.concat([f, l], axis=1).dropna()
                j = j[j.index >= since]
                pos = (j > 0).all().all() and code[x] >= 4
                move = (lambda v: np.log(v).diff()) if pos else (lambda v: v.diff())
                usual = move(today[x].dropna()).abs().median()
                gap = (np.log(j.iloc[:, 1] / j.iloc[:, 0]) if pos else j.iloc[:, 1] - j.iloc[:, 0]).abs()
                rev[k] = round(float(gap.median() / usual), 2) if len(j) > 24 and usual else None
        rows.append(dict(series=x, description=a.description.get(x, ""), group=GROUPS.get(a.group.get(x), ""), transform=CODES.get(code.get(x), ""), in_use=x in today, first_vintage=span.first_vintage[x], months=span.n_months[x],
                         delay_months=delay.d.get(x), longest_delay=delay.worst.get(x), revised_after_1=rev.get(1), revised_after_12=rev.get(12), values_per_month=round(span.versions[x] / span.n_months[x], 1),
                         season_left=round(seasonality(today[x]), 2) if x in today else None))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    c = catalog(Store())
    c.to_csv("docs/catalog.csv", index=False)
    print(len(c), c.in_use.sum())
    print(c[c.in_use].sort_values("revised_after_12", ascending=False).head(12).to_string())
    print(c[c.in_use & (c.season_left > .15)].to_string())
