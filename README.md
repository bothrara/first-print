# first-print

Economic numbers get revised. A forecast tested on today's numbers uses information nobody had at the time, and a number that changes for the wrong reason looks the same as one that
changes for a good one. This project keeps **every version of 144 US macro and market series**, answers "what was known in that month?", and checks each new monthly file for mistakes.

Data: [FRED-MD](https://www.stlouisfed.org/research/economists/mccracken/fred-databases) of the Federal Reserve Bank of St. Louis, every monthly file from August 1999 to November 2026 (328 files). All of it is real.

```python
s = Store()
s.as_of("2008-09")               # the whole table exactly as it was in September 2008
s.history("PAYEMS", "2008-09")   # every value this one number ever had
s.first("INDPRO")                # first published values, never revised
```

## What came out

**1. Small and exact.** 26.5 million values become 788,566 rows, because a value is stored once with the months from which and until which it was known. 7.6 MB instead of 328 files.

**2. The checks find the Fed's own list of changes.** The Fed documents changes and mistakes in this data. I copied that list by hand ([118 entries](docs/documented_changes.csv)), set all limits
on the files up to December 2014, and then ran the later years:

| | Flagged | Right kind of change named |
|---|---|---|
| Up to 2014 (used to set the limits) | 94 of 97 | 85 |
| **From 2015 (not used)** | **21 of 21** | **20** |

The one wrong name: jobless claims in January 2015 were multiplied by 1,000 and the check only reported "seasonality". There are 293 more findings that are not on the Fed's list. Some are real events:
in June 2003 the employment series moved to a new industry classification, and in October 2024 three order series lost up to 33 years of history and had it back a month later. Others are false alarms as mistakes, such as the
jumps of spring 2020, which really happened. A person has to look at each one.

**3. Mistakes I put in myself.** 150 of each kind, in real files from 2015 on:

| Mistake | Found |
|---|---|
| One month missing | 150 |
| Early history cut off | 150 |
| Unit of the whole series changed | 149 |
| Decimal point moved in the newest value | 146 |
| Raw series delivered instead of the seasonally adjusted one | 145 |
| Newest value comes from another series | 130 |
| Newest value not updated | 101 |

1,047 of 1,050 series without a mistake stayed quiet. "Not updated" is the weak spot: many series really do repeat a value. My first rule found 8 of 150, so I set a new one on the files from 2004 to 2014.

**4. Testing on today's data can flatter a forecast.** The same simple model (ridge regression, three months ahead, 2003 to 2026), once with today's numbers and once with what was known then. Share of the variance explained, without 2020:

| | Today's data | Known then | Difference (90% range) |
|---|---|---|---|
| Unemployment rate | 29.9% | 18.3% | **11.6 points (1.6 to 18.9)** |
| Payroll employment | 46.4% | 39.5% | 6.9 (-17.2 to 16.3) |
| Industrial production | 18.9% | 16.6% | 2.3 (-22.7 to 10.6) |
| Capacity use | 5.9% | 7.7% | -1.8 (-20.6 to 7.6) |

Only unemployment is a clear result. With 2020 included, the model that uses what was known then beats the plain average for none of the four.

**5. Seasonal adjustment needs a calendar.** My own adjustment (STL plus effects for trading days, Easter, leap years and holidays) against the official series. Median error of the monthly change, in percent:

| | Not adjusted | Season only | With calendar |
|---|---|---|---|
| Retail sales | 3.43 | 1.19 | **0.31** |
| Building supplies | 6.65 | 3.10 | **0.71** |
| Durable goods orders | 7.37 | 1.77 | **1.26** |
| Housing starts | 4.87 | 2.26 | **1.91** |
| Payroll employment | 0.43 | 0.04 | 0.04 |
| Consumer prices | 0.14 | 0.07 | 0.08 |

It helps where shops and factories have working days, and does nothing for payrolls and prices.

## The parts

* `store.py`: download, versions as intervals in DuckDB, point-in-time queries
* `checks.py`: compares each file with the one before: level and unit changes, lost history, gaps, seasonality, changed definitions, replaced series, spikes, repeated values
* `faults.py`: puts known mistakes into real files and counts what is found
* `seasonal.py`: seasonal and calendar adjustment, compared with the official series
* `lookahead.py`: one forecast on three versions of history
* `meta.py`: the [catalog](docs/catalog.csv): for each series what it is, its transform, how late it arrives and how much it is usually revised after 1 and 12 months

## Run it

```bash
pip install -e ".[dev]"
pytest -q                    # needs no data
python -m firstprint.store   # downloads about 300 MB and builds the database
python -m firstprint.checks
python -m firstprint.faults
python -m firstprint.seasonal
python -m firstprint.lookahead
python -m firstprint.meta
```

## Limits

* One file a month: the store knows in which month a number was known, not on which day or at what time.
* Seasonal adjustment uses all years at once, so it is not point in time.
* The forecast is a plain model for measuring the difference between two versions of history. It is not a trading signal.
