"""Kepler as a trader. Every day at the close it reads the market's 16 numbers (market.py) and chooses how much
to hold until the next close: nothing, half, or all in. With shorting allowed it can also bet half or all on
a fall.

    16 numbers -> 32 (ReLU) -> joined with the 16 again -> a score for each choice

It starts out as "buy and hold" (the all-in score starts high), so it only learns to step aside when that
pays. It doesn't flip back and forth either: it changes what it holds only when the new choice's score beats
the one it holds by HOLD.

    Trader           the network (on Hyperion: two multiplies for any number of days at once)
    decide(...)      what it holds on every day
    backtest(...)    what that would have made, after trading costs: Result
    score(...)       how good a run was: growth a year, less a little for the worst drop (steady beats wild)
    ES               learning by trying small changes, keeping what works (forward passes only)
"""
import json

import numpy as np

from .market import FEATURES

LONG = (0.0, 0.5, 1.0)
SHORT = (-1.0, -0.5, 0.0, 0.5, 1.0)
HIDDEN = 32
HOLD = 0.1
YEAR = 252
COST = 0.0005           # each trade costs 0.05% of what's traded (spread and fees)
DROP = 0.15             # how much the worst drop counts against growth, in score()


class Trader:
    def __init__(self, choices=LONG, hidden=HIDDEN, seed=0):
        r = np.random.default_rng(seed)
        self.choices = tuple(float(c) for c in choices)
        k = len(self.choices)
        self.w1 = r.normal(0, np.sqrt(2.0 / FEATURES), (FEATURES, hidden)).astype(np.float32)
        w2 = np.zeros((hidden + FEATURES, k), np.float32)
        w2[:hidden] = r.normal(0, 0.05, (hidden, k))
        w2[hidden + FEATURES - 1, self.choices.index(1.0)] = 0.4       # to start with: mostly all in
        self.w2 = w2

    @property
    def cash(self):
        return self.choices.index(0.0)

    def flat(self):
        return np.concatenate([self.w1.ravel(), self.w2.ravel()]).astype(np.float64)

    def weights(self, flat):
        n = self.w1.size
        return flat[:n].reshape(self.w1.shape).astype(np.float32), flat[n:].reshape(self.w2.shape).astype(np.float32)

    def set_flat(self, flat):
        self.w1, self.w2 = self.weights(flat)
        return self

    def scores(self, eng, f, weights=None):
        """f (days, 16) or (markets, days, 16) -> a score for each choice, on each day."""
        w1, w2 = weights or (self.w1, self.w2)
        f = np.asarray(f, np.float32)
        flat = f.reshape(-1, FEATURES)
        h = np.maximum(eng.mm(flat, w1), 0)
        return eng.mm(np.concatenate([h, flat], 1), w2).reshape(f.shape[:-1] + (len(self.choices),))

    def save(self, path, extra=None):
        np.savez(path, w1=self.w1, w2=self.w2, choices=np.array(self.choices), __extra__=json.dumps(extra or {}))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        t = cls(tuple(z['choices']), hidden=z['w1'].shape[1])
        t.w1, t.w2 = z['w1'].astype(np.float32), z['w2'].astype(np.float32)
        return t, json.loads(str(z['__extra__']))


def soft(s, choices, temp=0.5):
    """For learning: what it would hold if it spread itself over the choices by how much it likes each
    (smooth, so small changes to the weights always change the result a little)."""
    e = np.exp((s - s.max(-1, keepdims=True)) / temp)
    return (e / e.sum(-1, keepdims=True)) @ np.asarray(choices)


def decide(s, start, hold=HOLD):
    """s: scores (days, choices) or (markets, days, choices); start: the choice held before the first day.
    Returns the choice held after each day's close (indexes)."""
    one = s.ndim == 2
    s = s[None] if one else s
    b, t, _ = s.shape
    cur = np.broadcast_to(np.asarray(start), (b,)).astype(int).copy()
    rows = np.arange(b)
    out = np.empty((b, t), int)
    for d in range(t):
        best = s[:, d].argmax(1)
        cur = np.where(s[rows, d, best] - s[rows, d, cur] > hold, best, cur)
        out[:, d] = cur
    return out[0] if one else out


class Result:
    def __init__(self, held, daily, start_held=0.0):
        self.held = held                       # what it held after each close
        self.daily = daily                     # the return of each next day, after costs
        self.equity = np.cumprod(1 + daily)
        self.start_held = start_held

    @property
    def days(self):
        return len(self.daily)

    @property
    def total(self):
        return float(self.equity[-1] - 1) if self.days else 0.0

    @property
    def yearly(self):
        return float(self.equity[-1] ** (YEAR / self.days) - 1) if self.days else 0.0

    @property
    def worst_drop(self):
        if not self.days:
            return 0.0
        e = np.concatenate([[1.0], self.equity])
        return float((1 - e / np.maximum.accumulate(e)).max())

    @property
    def sharpe(self):
        sd = self.daily.std()
        return float(self.daily.mean() / sd * np.sqrt(YEAR)) if sd > 0 else 0.0

    @property
    def trades(self):
        h = np.concatenate([[self.start_held], self.held])
        return int((np.diff(h) != 0).sum())

    @property
    def in_market(self):
        return float(np.abs(self.held).mean()) if self.days else 0.0

    def summary(self):
        return {'days': self.days, 'total': self.total, 'yearly': self.yearly, 'worst_drop': self.worst_drop,
                'sharpe': self.sharpe, 'trades': self.trades, 'in_market': self.in_market}


def returns(close):
    """Each day's return to the next close: (days - 1)."""
    return close[..., 1:] / close[..., :-1] - 1


def backtest(close, held, cost=COST, start_held=0.0):
    """close: the closes of the days decided on, plus the next one (days + 1). held: what was held after each
    of those closes (fractions, like 0.5). Works on a stack of markets too."""
    held = np.asarray(held, np.float64)
    r = returns(np.asarray(close, np.float64))
    before = np.concatenate([np.full(held.shape[:-1] + (1,), start_held), held[..., :-1]], -1)
    daily = held * r - cost * np.abs(held - before)
    daily = np.maximum(daily, -0.999)          # (a short can't lose more than everything in a day, here)
    return daily


def score(daily):
    """Growth a year (log) less DROP times the worst drop; for a stack of markets, one score each."""
    daily = np.asarray(daily)
    growth = np.log1p(daily).mean(-1) * YEAR
    eq = np.cumprod(1 + daily, -1)
    eq = np.concatenate([np.ones(eq.shape[:-1] + (1,)), eq], -1)
    drop = (1 - eq / np.maximum.accumulate(eq, -1)).max(-1)
    return growth - DROP * drop


def run(trader, eng, f, close, cost=COST, start=None, weights=None):
    """Trade f's days (decide at each close, hold to the next): Result. close has one more day than f."""
    s = trader.scores(eng, f, weights)
    start = trader.cash if start is None else start
    idx = decide(s, start)
    held = np.array(trader.choices)[idx]
    return Result(held, backtest(close, held, cost, trader.choices[start]), trader.choices[start])


def hold_all(close, cost=COST):
    """Buying on the first day and holding: what Kepler has to beat."""
    held = np.ones(np.asarray(close).shape[-1] - 1)
    return Result(held, backtest(close, held, cost, 0.0), 0.0)


def ranks(x):
    x = np.asarray(x, np.float64)
    r = np.empty(len(x))
    r[np.argsort(x, kind='stable')] = np.arange(len(x))
    return r / max(1, len(x) - 1) - 0.5


class ES:
    """Evolution strategies: each generation, pairs of small random changes (one each way) are tried, and the
    weights move towards the changes that scored better (by rank), with Adam's step sizes."""

    def __init__(self, theta, pairs=12, sigma=0.04, lr=0.01, seed=0):
        self.theta = np.asarray(theta, np.float64).copy()
        self.pairs, self.sigma, self.lr = pairs, sigma, lr
        self.rng = np.random.default_rng(seed)
        self.m = np.zeros_like(self.theta)
        self.v = np.zeros_like(self.theta)
        self.t = 0

    def generation(self, score_all):
        """score_all(list of weight vectors) -> their scores. Returns the mean score of the tries."""
        eps = self.rng.standard_normal((self.pairs, self.theta.size))
        tries = [self.theta + s * self.sigma * e for e in eps for s in (1, -1)]
        got = np.asarray(score_all(tries), np.float64)
        r = ranks(got).reshape(self.pairs, 2)
        grad = ((r[:, 0] - r[:, 1])[:, None] * eps).sum(0) / (self.pairs * self.sigma)
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad * grad
        self.theta += self.lr * (self.m / (1 - 0.9 ** self.t)) / (np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8)
        return float(got.mean())

    def state(self):
        return {'theta': self.theta, 'm': self.m, 'v': self.v, 't': self.t}

    def load_state(self, z):
        self.theta, self.m, self.v, self.t = z['theta'].copy(), z['m'].copy(), z['v'].copy(), int(z['t'])
