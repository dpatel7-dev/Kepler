"""Kepler-Nyx's add-on: several markets from one account (a person's few funds, or a company's treasury).

Kepler's trader decides on each market, as it always does (in, half in, out; or short too). The account then
shares the money between the markets by how calm each one has been lately (risk parity: a market that swings
twice as much gets half the money), so no single wild one runs the account, and it rebalances only when the
shares drift. Costs are counted on every change.

    from kepler.portfolio import run
    r = run(trader, eng, [prices_a, prices_b, prices_c])    # Prices from market.read or market.made_up
    r['account'].summary(), r['shares'], r['each']
"""
import numpy as np

from . import market
from .trader import COST, Result, decide, returns

LOOK = 60              # days of swings the shares are worked out from
DRIFT = 0.05           # rebalance when a share is this far from its aim


def align(markets):
    """The days every market traded on, and each market's closes on those days (oldest first)."""
    common = set(markets[0].dates)
    for p in markets[1:]:
        common &= set(p.dates)
    days = sorted(common)
    if len(days) < market.WARM + 60:
        raise ValueError('The markets only share %d days: Kepler needs at least %d (%d to warm up).' % (len(days), market.WARM + 60, market.WARM))
    out = []
    for p in markets:
        at = {d: i for i, d in enumerate(p.dates)}
        idx = [at[d] for d in days]
        pick = lambda v: None if v is None else np.asarray(v)[idx]   # noqa: E731
        q = market.Prices(days, pick(p.close), pick(p.open), pick(p.high), pick(p.low), pick(p.volume), p.name)
        out.append(q)
    return days, out


def shares(close, look=LOOK):
    """Each market's share of the money, every day: the inverse of how much it has swung over `look` days."""
    r = returns(close)                                       # (markets, days)
    vol = np.zeros_like(r)
    for t in range(r.shape[1]):
        lo = max(0, t - look + 1)
        vol[:, t] = r[:, lo:t + 1].std(1) + 1e-4
    inv = 1.0 / vol
    return inv / inv.sum(0, keepdims=True)


def run(trader, eng, markets, cost=COST, warm=market.WARM):
    """Trade every market at once from one account. Returns {'account': Result, 'each': [Result-like summaries],
    'shares': (markets, days) the money's split, 'held': (markets, days) what each market held}."""
    days, ms = align(markets)
    feats = [market.features(p) for p in ms]
    close = np.stack([p.close[warm:] for p in ms])           # (markets, days + 1)
    held = np.stack([np.asarray(trader.choices, float)[decide(trader.scores(eng, f[warm:-1]), trader.cash)] for f in feats])
    aim = shares(close)[:, :held.shape[1]]
    w = np.empty_like(aim)
    w[:, 0] = aim[:, 0]
    for t in range(1, aim.shape[1]):                          # rebalance only when a share has drifted
        w[:, t] = aim[:, t] if np.abs(w[:, t - 1] - aim[:, t]).max() > DRIFT else w[:, t - 1]
    pos = w * held                                            # each market's slice of the account
    r = returns(close)[:, :pos.shape[1]]
    before = np.concatenate([np.zeros((pos.shape[0], 1)), pos[:, :-1]], 1)
    daily = (pos * r).sum(0) - cost * np.abs(pos - before).sum(0)
    acct = Result(pos.sum(0), np.maximum(daily, -0.999), 0.0)
    each = []
    for k, p in enumerate(ms):
        one = held[k] * r[k] - cost * np.abs(held[k] - np.concatenate([[0.0], held[k, :-1]]))
        each.append(dict(Result(held[k], one, 0.0).summary(), name=p.name, share_now=float(w[k, -1]), holds_now=float(held[k, -1])))
    hold = Result(np.ones(r.shape[1]), (r / r.shape[0]).sum(0), 0.0)     # the same money split evenly, bought and held
    return {'account': acct, 'each': each, 'shares': w, 'held': held, 'days': days[warm + 1:], 'even_hold': hold}
