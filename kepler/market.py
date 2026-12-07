"""Kepler's markets: price histories, read from your CSV or made up, and the 16 things Kepler reads about a
market on each day.

    read(path)              a price history from a CSV: Prices (dates, close, and open/high/low/volume if there)
    made_up(days, seed)     a made-up market that changes its mood now and then (calm, rising, choppy,
                            falling, crashing), so a base Kepler learns what each looks like
    features(p)             the 16 numbers for every day: (days, 16), using only that day and before it

Everything a day's numbers say is about that day's close and earlier, never later: a decision made at the
close of day t can only use what was known then.
"""
import csv
import datetime as dt
import math

import numpy as np

FEATURES = 16
WARM = 200                # days of history before the first decision (the 200-day average needs them)
NAMES = [
    'today\'s move',                         # 0  the last day's return, in days of normal movement
    'the last week',                         # 1  5-day return, in weeks of normal movement
    'the last month',                        # 2  20-day return
    'the last quarter',                      # 3  60-day return
    'the year before last month',            # 4  from 200 days ago to 20 days ago (momentum)
    'against the 20-day average',            # 5  how far the price is above (+) or below (-) its average
    'against the 50-day average',            # 6
    'against the 200-day average',           # 7
    'how wild it is',                        # 8  volatility now (a year's worth, on a log scale)
    'wilder than usual',                     # 9  20-day volatility against 100-day
    'below its high',                        # 10 how far below its highest close of the last 200 days
    'RSI',                                   # 11 14-day relative strength, -1 (all down days) to +1 (all up)
    'where in its month\'s range',           # 12 -1 at the month's low, +1 at its high
    'trading volume',                        # 13 today's volume against the month's average (0 without volume)
    'the day\'s range',                      # 14 high minus low, in days of normal movement (0 without them)
    'always 1',                              # 15
]


class Prices:
    def __init__(self, dates, close, open_=None, high=None, low=None, volume=None, name=''):
        self.dates = list(dates)
        self.close = np.asarray(close, np.float64)
        self.open = None if open_ is None else np.asarray(open_, np.float64)
        self.high = None if high is None else np.asarray(high, np.float64)
        self.low = None if low is None else np.asarray(low, np.float64)
        self.volume = None if volume is None else np.asarray(volume, np.float64)
        self.name = name

    def __len__(self):
        return len(self.close)

    def part(self, a, b):
        """Days a to b (b not included), with WARM days of history before a, when there are."""
        s = max(0, a - WARM)
        cut = lambda v: None if v is None else v[s:b]                                      # noqa: E731
        return Prices(self.dates[s:b], self.close[s:b], cut(self.open), cut(self.high), cut(self.low),
                      cut(self.volume), self.name), a - s


# ── reading a CSV ────────────────────────────────────────────────────────────────────────────────────────
DATE = ('date', 'day', 'time', 'timestamp', 'datetime')
CLOSE = ('adj close', 'adj_close', 'adjclose', 'adjusted close', 'close', 'price', 'last', 'c')


def _num(s):
    s = str(s).strip().replace('$', '').replace(',', '').replace('£', '').replace('€', '')
    if not s or s.lower() in ('null', 'nan', 'none', '-'):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _date(s):
    s = str(s).strip()
    for f in ('%Y-%m-%d', '%Y/%m/%d', '%m/%d/%Y', '%d/%m/%Y', '%Y-%m-%d %H:%M:%S', '%Y-%m-%dT%H:%M:%S', '%Y%m%d'):
        try:
            return dt.datetime.strptime(s[:19], f).date()
        except ValueError:
            pass
    if s.isdigit() and len(s) >= 10:                     # a Unix timestamp (seconds or milliseconds)
        n = int(s)
        return dt.datetime.utcfromtimestamp(n / 1000 if n > 10 ** 11 else n).date()
    return None


def read(path, name=None):
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise ValueError('%s has no rows' % path)
    head = [h.strip().lower() for h in rows[0]]

    def col(options):
        for o in options:
            if o in head:
                return head.index(o)
        return None
    di, ci = col(DATE), col(CLOSE)
    if di is None or ci is None:
        raise ValueError('%s needs a date column and a close (or price) column; it has: %s'
                         % (path, ', '.join(rows[0])))
    extra = {k: col((k,)) for k in ('open', 'high', 'low', 'volume', 'close')}
    days = []
    for r in rows[1:]:
        if len(r) <= max(di, ci):
            continue
        d, c = _date(r[di]), _num(r[ci])
        if d is None or c is None or c <= 0:
            continue
        days.append((d, c, {k: _num(r[i]) if i is not None and i < len(r) else None for k, i in extra.items()}))
    days.sort(key=lambda x: x[0])
    clean = []
    for d in days:                                       # one row a day: the last one given
        if clean and clean[-1][0] == d[0]:
            clean[-1] = d
        else:
            clean.append(d)
    if len(clean) < WARM + 60:
        raise ValueError('%s has %d days of prices: Kepler needs at least %d (about a year and a quarter)'
                         % (path, len(clean), WARM + 60))
    out = {}
    for k in ('open', 'high', 'low', 'volume', 'close'):
        v = [x[2][k] for x in clean]
        out[k] = None if any(a is None for a in v) else np.array(v)
    if extra['close'] is not None and extra['close'] != ci and out['close'] is not None:
        # the close used is an adjusted one (for splits and dividends): open, high and low go with the
        # unadjusted close, so they're scaled the same way, day by day
        factor = np.array([x[1] for x in clean]) / out['close']
        for k in ('open', 'high', 'low'):
            if out[k] is not None:
                out[k] = out[k] * factor
    return Prices([x[0] for x in clean], [x[1] for x in clean], out['open'], out['high'], out['low'], out['volume'],
                  name or path.rsplit('/', 1)[-1].rsplit('.', 1)[0])


def write(p, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['date', 'open', 'high', 'low', 'close', 'volume'])
        for i in range(len(p)):
            w.writerow([p.dates[i].isoformat(), '%.2f' % p.open[i], '%.2f' % p.high[i], '%.2f' % p.low[i],
                        '%.2f' % p.close[i], int(p.volume[i])])


# ── made-up markets ──────────────────────────────────────────────────────────────────────────────────────
#            drift a year, volatility a year, how many days it tends to last, pull back to a level (choppy)
MOODS = {
    'calm':     (0.08, 0.12, 250, 0.0),
    'rising':   (0.30, 0.16, 120, 0.0),
    'choppy':   (0.00, 0.20, 90, 0.04),
    'falling':  (-0.30, 0.30, 80, 0.0),
    'crashing': (-1.80, 0.65, 15, 0.0),
}
NEXT = {'calm': {'rising': 3, 'choppy': 3, 'falling': 2, 'crashing': 0.5},
        'rising': {'calm': 3, 'choppy': 2, 'falling': 1, 'crashing': 0.5},
        'choppy': {'calm': 2, 'rising': 2, 'falling': 2, 'crashing': 0.5},
        'falling': {'calm': 1, 'choppy': 2, 'crashing': 1, 'rising': 1},
        'crashing': {'falling': 2, 'choppy': 1, 'rising': 1}}


def made_up(days=1000, seed=0, start=dt.date(2020, 1, 2), name='made-up'):
    """A made-up daily price history: moods that last a while, volatility that clusters, and fat tails."""
    r = np.random.default_rng(seed)
    mood = r.choice(list(MOODS), p=[0.4, 0.2, 0.2, 0.15, 0.05])
    price, level, heat = 100.0, math.log(100.0), 1.0
    close, high, low, opn, vol, moods = [], [], [], [], [], []
    for _ in range(days):
        drift, sigma, last, pull = MOODS[mood]
        if r.random() < 1.0 / last:
            nxt = NEXT[mood]
            mood = r.choice(list(nxt), p=np.array(list(nxt.values())) / sum(nxt.values()))
            level = math.log(price)
        heat = 0.94 * heat + 0.06 * abs(r.standard_t(5)) / 0.95                       # volatility clusters
        s = sigma / math.sqrt(252) * max(0.4, heat)
        ret = drift / 252 + s * r.standard_t(5) / math.sqrt(5 / 3) - pull * (math.log(price) - level)
        o = price * math.exp(s * 0.3 * r.standard_normal())
        price = price * math.exp(ret)
        hi = max(o, price) * math.exp(abs(r.standard_normal()) * s * 0.5)
        lo = min(o, price) * math.exp(-abs(r.standard_normal()) * s * 0.5)
        close.append(price), high.append(hi), low.append(lo), opn.append(o), moods.append(mood)
        vol.append(1e6 * math.exp(0.3 * r.standard_normal()) * (1 + 20 * abs(ret)))
    dates, d = [], start
    while len(dates) < days:                        # weekdays
        if d.weekday() < 5:
            dates.append(d)
        d += dt.timedelta(days=1)
    p = Prices(dates, close, opn, high, low, vol, name)
    p.moods = moods
    return p


# ── the 16 numbers ───────────────────────────────────────────────────────────────────────────────────────
def _mean(x, n):
    """Average of the last n values, for every day (fewer at the start)."""
    c = np.cumsum(np.concatenate([[0.0], x]))
    i = np.arange(1, len(x) + 1)
    lo = np.maximum(0, i - n)
    return (c[i] - c[lo]) / (i - lo)


def _back(x, n):
    """x, n days before (the first value, before the start)."""
    out = np.empty_like(x)
    out[n:] = x[:-n] if n else x
    out[:n] = x[0]
    return out


def _rolling_max(x, n):
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = x[max(0, i - n + 1):i + 1].max()
    return out


def _rolling_min(x, n):
    return -_rolling_max(-x, n)


def features(p):
    c = p.close
    lc = np.log(c)
    r = np.diff(lc, prepend=lc[0])
    v20 = np.sqrt(_mean(r * r, 20)) + 1e-6
    v100 = np.sqrt(_mean(r * r, 100)) + 1e-6
    T = len(c)
    f = np.zeros((T, FEATURES))
    f[:, 0] = r / v20
    for k, n in ((1, 5), (2, 20), (3, 60)):
        f[:, k] = (lc - _back(lc, n)) / (v20 * math.sqrt(n))
    f[:, 4] = (_back(lc, 20) - _back(lc, 200)) / (v20 * math.sqrt(180))
    for k, n in ((5, 20), (6, 50), (7, 200)):
        f[:, k] = (lc - np.log(_mean(c, n))) / (v20 * math.sqrt(n / 2))
    f[:, 8] = np.log(v20 * math.sqrt(252) / 0.2)
    f[:, 9] = np.log(v20 / v100)
    f[:, 10] = (lc - np.log(_rolling_max(c, 200))) / (v20 * math.sqrt(60))
    up, down = _mean(np.maximum(r, 0), 14), _mean(np.maximum(-r, 0), 14)
    f[:, 11] = (up - down) / (up + down + 1e-12)
    hi, lo = _rolling_max(c, 20), _rolling_min(c, 20)
    f[:, 12] = np.where(hi > lo, 2 * (c - lo) / (hi - lo + 1e-12) - 1, 0)
    if p.volume is not None:
        f[:, 13] = np.log((p.volume + 1) / (_mean(p.volume, 20) + 1))
    if p.high is not None and p.low is not None:
        f[:, 14] = np.log(np.maximum(p.high, c) / np.minimum(p.low, c)) / v20 - 1.5
    f[:, 15] = 1.0
    return np.clip(np.nan_to_num(f), -4, 4).astype(np.float32)
