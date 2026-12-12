"""Kepler the quant: a trading model you train on one market of your own (its daily prices), on Hyperion.

    python3 trade.py base                                  learn the base: thousands of made-up markets (minutes)
    python3 trade.py learn examples/prices.csv             specialise on your market (add --backend board: the Arty)
    python3 trade.py test examples/prices.csv              how it did on the days it never learned from
    python3 trade.py today examples/prices.csv             what it would hold after the last close, and why
    python3 trade.py paper examples/prices.csv             a pretend-money account that follows it, day by day

Your CSV needs a date column and a close (or price, or adj close) column, one row a day; open, high, low and
volume are used if they're there. Most sites that give price history give exactly this.

This is not financial advice, and it trades pretend money only. A model that did well on past prices can do
badly on future ones: that's why `test` only counts days it never learned from, and why `paper` exists.
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

import numpy as np

import hyperion_engine
from kepler import market
from kepler.trader import COST, ES, LONG, SHORT, Trader, backtest, decide, hold_all, run, score, soft

RUNS = os.path.join('runs', 'kepler')
LENGTH = 500                # days of each made-up market that are traded on (about two years)


def base_path(short):
    return os.path.join(RUNS, 'trader-base-short.npz' if short else 'trader-base.npz')


def model_path(name):
    return os.path.join(RUNS, 'trader-%s.npz' % name)


def pct(x):
    x = round(100 * x, 1)
    return '%+.1f%%' % (x if x else 0.0)


# ── the base: made-up markets ────────────────────────────────────────────────────────────────────────────
def pool(count, seed):
    """count made-up markets, as (features of the days traded, closes of those days and the next one)."""
    fs, cs = [], []
    for i in range(count):
        p = market.made_up(market.WARM + LENGTH + 1, seed=seed * 100003 + i)
        f = market.features(p)
        fs.append(f[market.WARM:market.WARM + LENGTH])
        cs.append(p.close[market.WARM:market.WARM + LENGTH + 1])
    return np.stack(fs), np.stack(cs)


def evaluate(trader, eng, f, c, weights=None, cost=COST):
    """(Kepler's mean score, buy-and-hold's, Kepler's results, buy-and-hold's) over a stack of markets."""
    s = trader.scores(eng, f, weights)
    held = np.array(trader.choices)[decide(s, trader.cash)]
    mine = backtest(c, held, cost)
    hold = backtest(c, np.ones_like(held), cost)
    return float(score(mine).mean()), float(score(hold).mean()), mine, hold


def learning_score(t, eng, f, c, theta, start=None, stay=0.0):
    """What learning goes by: the smooth version of trading (see trader.soft), less a pull back to start."""
    held = soft(t.scores(eng, f, t.weights(theta)), t.choices)
    out = float(score(backtest(c, held)).mean())
    if start is not None:
        out -= stay * float(np.mean((theta - start) ** 2))
    return out


def show(name, daily):
    eq = np.cumprod(1 + daily, -1)
    yearly = np.mean(eq[..., -1] ** (252 / daily.shape[-1]) - 1)
    e = np.concatenate([np.ones(eq.shape[:-1] + (1,)), eq], -1)
    drop = np.mean((1 - e / np.maximum.accumulate(e, -1)).max(-1))
    return '%s %s a year, worst drop %s' % (name, pct(yearly), '%.0f%%' % (100 * drop))


def cmd_base(a, eng):
    os.makedirs(RUNS, exist_ok=True)
    choices = SHORT if a.short else LONG
    path = base_path(a.short)
    last = path.replace('.npz', '-last.npz')
    print('Making %d made-up markets to learn from, and 48 to check on...' % a.pool)
    pf, pc = pool(a.pool, seed=1)
    cf, cc = pool(48, seed=2)
    t = Trader(choices, seed=a.seed)
    es = ES(t.flat(), pairs=a.pairs, sigma=0.04, lr=0.01, seed=a.seed)
    best = -1e9
    if a.resume and os.path.exists(last):
        z = np.load(last)
        es.load_state(z)
        best = float(z['best'])
        print('Carrying on from generation %d.' % es.t)
    rng = np.random.default_rng(a.seed + es.t)
    _, hold_check, _, hold_d = evaluate(t, eng, cf, cc)
    print('Checking markets, buying and holding: %s' % show('', hold_d).strip())
    t0, first = time.time(), es.t
    end = first + a.generations
    for g in range(first, end):
        pick = rng.choice(a.pool, a.markets, replace=False)
        f, c = pf[pick], pc[pick]
        es.generation(lambda tries: [learning_score(t, eng, f, c, th) for th in tries])
        t.set_flat(es.theta)
        if (g + 1) % 10 == 0 or g == end - 1:
            mine, _, d, _ = evaluate(t, eng, cf, cc)
            mark = ''
            if mine > best:
                best = mine
                t.save(path, {'kind': 'base', 'generation': g + 1, 'check_score': mine, 'hold_score': hold_check})
                mark = '  (best so far: saved)'
            print('generation %4d  score %+.3f (buy and hold %+.3f)  %s  %.0f s%s'
                  % (g + 1, mine, hold_check, show('', d).strip(), time.time() - t0, mark))
            np.savez(last, best=best, **es.state())
    print('The base is in %s. Next: python3 trade.py learn YOUR-PRICES.csv' % path)
    print(eng.report())


# ── specialising on your market ──────────────────────────────────────────────────────────────────────────
def splits(n):
    """Of n days that can be traded: the first 60% to learn from, the next 20% to choose the best, the last 20%
    to test on, once."""
    a, b = int(n * 0.6), int(n * 0.8)
    return (0, a), (a, b), (b, n)


def tradable(p):
    """Features and closes for the days Kepler can decide on (from WARM, up to the day before the last)."""
    f = market.features(p)
    return f[market.WARM:-1], p.close[market.WARM:], p.dates[market.WARM:]


def cmd_learn(a, eng):
    p = market.read(a.prices)
    name = a.name or p.name
    base = a.base or base_path(a.short)
    if not os.path.exists(base):
        raise SystemExit('There is no base Kepler trader yet (%s). Make one first: python3 trade.py base%s'
                         % (base, ' --short' if a.short else ''))
    t, _ = Trader.load(base)
    start = t.flat()
    f, c, dates = tradable(p)
    n = len(f)
    (l0, l1), (k0, k1), (s0, s1) = splits(n)
    print('%s: %d days. Learning from %s to %s, choosing on %s to %s, testing on %s to %s (never learned from).'
          % (name, len(p), dates[l0], dates[l1 - 1], dates[k0], dates[k1 - 1], dates[s0], dates[s1 - 1]))
    if n < 500:
        print('(That\'s not many days: with under two years to learn from, what it learns is mostly luck.)')
    width = min(250, l1 - l0)
    windows = a.windows or (4 if a.backend == 'board' else 16)
    es = ES(start, pairs=a.pairs, sigma=0.03, lr=0.005, seed=a.seed)
    rng = np.random.default_rng(a.seed)

    def check(weights=None):
        r = run(t, eng, f[k0:k1], c[k0:k1 + 1], weights=weights)
        return float(score(r.daily)), r

    best_score, best = check()
    best_theta, best_g = start.copy(), 0
    hold = hold_all(c[k0:k1 + 1])
    print('On the choosing days, the base: %s; buying and holding: %s'
          % (show('', best.daily).strip(), show('', hold.daily).strip()))
    t0 = time.time()
    for g in range(1, a.generations + 1):
        at = rng.integers(l0, l1 - width + 1, windows)
        wf = np.stack([f[i:i + width] for i in at])
        wc = np.stack([c[i:i + width + 1] for i in at])

        es.generation(lambda tries: [learning_score(t, eng, wf, wc, th, start, a.stay) for th in tries])
        if g % 5 == 0 or g == a.generations:
            sc, r = check(t.weights(es.theta))
            mark = ''
            if sc > best_score:
                best_score, best, best_theta, best_g = sc, r, es.theta.copy(), g
                mark = '  (best so far)'
            print('generation %4d  choosing days: %s  %.0f s%s' % (g, show('', r.daily).strip(), time.time() - t0, mark))
    t.set_flat(best_theta)
    test = run(t, eng, f[s0:s1], c[s0:s1 + 1])
    hold_test = hold_all(c[s0:s1 + 1])
    extra = {'name': name, 'prices': os.path.abspath(a.prices), 'base': base, 'generation': best_g,
             'test_from': str(dates[s0]), 'test_to': str(dates[s1 - 1]), 'learned_to': str(dates[l1 - 1]),
             'test': test.summary(), 'hold_test': hold_test.summary(), 'cost': COST}
    os.makedirs(RUNS, exist_ok=True)
    t.save(model_path(name), extra)
    print()
    table(test, hold_test, 'The test: %s to %s, days it never learned from' % (dates[s0], dates[s1 - 1]))
    verdict(test, hold_test)
    print('\nSaved: %s' % model_path(name))
    print(eng.report())


def table(mine, hold, title):
    print(title)
    rows = [('', 'Kepler', 'buy and hold'),
            ('total', pct(mine.total), pct(hold.total)),
            ('a year', pct(mine.yearly), pct(hold.yearly)),
            ('worst drop', '-%.1f%%' % (100 * mine.worst_drop), '-%.1f%%' % (100 * hold.worst_drop)),
            ('Sharpe', '%.2f' % mine.sharpe, '%.2f' % hold.sharpe),
            ('trades', str(mine.trades), str(hold.trades)),
            ('in the market', '%.0f%%' % (100 * mine.in_market), '100%')]
    for r in rows:
        print('  %-14s %12s %14s' % r)


def verdict(mine, hold):
    better = score(mine.daily) - score(hold.daily)
    if better > 0.02:
        print('On those days it did better than buying and holding (more growth for the drops it took). That\'s '
              'encouraging, not proof: paper-trade it for a few months before trusting it with anything.')
    elif better > -0.02:
        print('On those days it did about as well as buying and holding: it hasn\'t found anything that beats it.')
    else:
        print('On those days it did WORSE than buying and holding. Don\'t use it on this market: what it learned '
              'didn\'t carry over to new days.')


def load_for(prices, a):
    p = market.read(prices)
    path = a.model or model_path(a.name or p.name)
    if not os.path.exists(path):
        raise SystemExit('There is no Kepler trader for %s yet (%s). Make one: python3 trade.py learn %s'
                         % (p.name, path, prices))
    t, extra = Trader.load(path)
    return p, t, extra


def cmd_test(a, eng):
    p, t, extra = load_for(a.prices, a)
    f, c, dates = tradable(p)
    if os.path.abspath(a.prices) == extra.get('prices'):
        s0 = next((i for i, d in enumerate(dates) if str(d) >= extra['test_from']), 0)
        title = 'Only the days it never learned from: %s to %s' % (dates[s0], dates[-2])
    else:
        s0 = 0
        title = 'A market it never learned from (%s): %s to %s' % (p.name, dates[0], dates[-2])
    mine = run(t, eng, f[s0:], c[s0:])
    hold = hold_all(c[s0:])
    table(mine, hold, title)
    verdict(mine, hold)
    out = os.path.join(RUNS, '%s-test.csv' % p.name)
    os.makedirs(RUNS, exist_ok=True)              # (a trader from elsewhere, e.g. --model a downloaded one: no runs/ yet)
    with open(out, 'w') as fh:
        fh.write('date,close,held,kepler,buy_and_hold\n')
        for i in range(mine.days):
            fh.write('%s,%.4f,%g,%.4f,%.4f\n' % (dates[s0 + i + 1], c[s0 + i + 1], mine.held[i],
                                                 100 * mine.equity[i], 100 * hold.equity[i]))
    print('Day by day (what $100 became): %s. Ask Kepler about it: python3 ask.py --csv %s "..."' % (out, out))


# ── today ────────────────────────────────────────────────────────────────────────────────────────────────
def path_of(t, eng, f):
    """What it held after each day's close, from the first day it could decide on."""
    return decide(t.scores(eng, f), t.cash)


def why(t, eng, row, chose):
    """Which of today's numbers pushed hardest for what it chose, over the next best: [(name, value, push)]."""
    s = t.scores(eng, row[None])[0]
    others = [i for i in range(len(s)) if i != chose]
    runner = max(others, key=lambda i: s[i])
    margin = s[chose] - s[runner]
    tries = np.repeat(row[None], market.FEATURES - 1, 0)
    for k in range(market.FEATURES - 1):
        tries[k, k] = 0.0
    st = t.scores(eng, tries)
    push = margin - (st[:, chose] - st[:, runner])
    order = np.argsort(-push)
    return [(market.NAMES[k], float(row[k]), float(push[k])) for k in order[:3] if push[k] > 0], runner


def words(choice):
    return {1.0: 'ALL IN', 0.5: 'HALF IN', 0.0: 'OUT (in cash)', -0.5: 'HALF SHORT', -1.0: 'ALL SHORT'}[choice]


def cmd_today(a, eng):
    p, t, extra = load_for(a.prices, a)
    f = market.features(p)[market.WARM:]
    idx = path_of(t, eng, f)
    now = idx[-1]
    since = len(idx) - 1
    while since > 0 and idx[since - 1] == now:
        since -= 1
    held_since = p.dates[market.WARM + since]
    reasons, runner = why(t, eng, f[-1], now)
    out = {'market': p.name, 'date': str(p.dates[-1]), 'close': float(p.close[-1]), 'hold': t.choices[now],
           'held_since': str(held_since), 'instead_of': t.choices[runner],
           'why': [{'number': n, 'value': round(v, 2), 'push': round(x, 3)} for n, v, x in reasons]}
    if a.json:
        print(json.dumps(out))
        return
    print('%s, after the close on %s (%.2f): Kepler would be %s.' % (p.name, p.dates[-1], p.close[-1], words(t.choices[now])))
    print('  It has been %s since %s.' % (words(t.choices[now]).split(' (')[0].lower(), held_since))
    if reasons:
        print('  What pushed it that way, more than towards %s:' % words(t.choices[runner]).lower())
        for n, v, x in reasons:
            print('    %-28s %+.2f' % (n, v))
    print('(Not financial advice. Its test, on days it never learned from: Kepler %s, buying and holding %s.)'
          % (pct(extra.get('test', {}).get('total', 0)), pct(extra.get('hold_test', {}).get('total', 0))))


# ── several markets, one account (Kepler-Nyx's add-on) ───────────────────────────────────────────────
def cmd_portfolio(a, eng):
    from kepler.portfolio import run as run_portfolio
    ms = [market.read(p) for p in a.prices]
    path = a.model or os.path.join(RUNS, 'trader-base%s.npz' % ('-short' if a.short else ''))
    if not os.path.exists(path):
        raise SystemExit('There\'s no trader yet: python3 trade.py base (or put trader-base.npz from RunPod in %s).' % RUNS)
    t = Trader.load(path)[0]
    r = run_portfolio(t, eng, ms)
    acct, even = r['account'].summary(), r['even_hold'].summary()
    if a.json:
        print(json.dumps({'account': acct, 'even_hold': even, 'each': r['each'], 'date': str(r['days'][-1]) if r['days'] else None}))
        return
    print('%d markets, one account, %d days (%s to %s), with %s:' % (len(ms), acct['days'], r['days'][0], r['days'][-1], os.path.basename(path)))
    print('  Kepler                              %s' % show('', r['account'].daily).strip())
    print('  the same, evenly, bought and held:  %s' % show('', r['even_hold'].daily).strip())
    print('  Now (after the last close):')
    for e in r['each']:
        print('    %-24s %3.0f%% of the account, holding %s' % (e['name'][:24], 100 * e['share_now'], words(e['holds_now']).lower()))
    print('(Not financial advice. The share of each market follows how calm it has been; Kepler decides in or out.)')


# ── a pretend-money account ──────────────────────────────────────────────────────────────────────────────
CENT = Decimal('0.01')


def money(x):
    return Decimal(x).quantize(CENT, ROUND_HALF_UP)


def cmd_paper(a, eng):
    p, t, extra = load_for(a.prices, a)
    path = a.account or os.path.join(RUNS, 'paper-%s.json' % p.name)
    f = market.features(p)[market.WARM:]
    idx = path_of(t, eng, f)
    choice = {str(p.dates[market.WARM + i]): t.choices[k] for i, k in enumerate(idx)}
    prices = {str(d): Decimal(repr(float(c))).quantize(Decimal('0.0001')) for d, c in zip(p.dates, p.close)}
    if os.path.exists(path):
        with open(path) as fh:
            acc = json.load(fh)
    else:
        first = str(p.dates[-1])
        acc = {'market': p.name, 'started': first, 'start_cash': str(money(a.cash)), 'cash': str(money(a.cash)),
               'shares': '0', 'last': None, 'start_price': str(prices[first]), 'trades': []}
        print('A new pretend account for %s, with $%s, starting at the close on %s.' % (p.name, acc['cash'], first))
    todo = [d for d in sorted(choice) if acc['last'] is None and d == str(p.dates[-1]) or acc['last'] and d > acc['last']]
    if not todo:
        print('Nothing new: the last day in %s (%s) is already traded. Add the next day\'s prices to it, then run '
              'this again.' % (a.prices, p.dates[-1]))
    step = Decimal('0.0001') if a.fractional else Decimal('1')
    for d in todo:
        price, want = prices[d], Decimal(str(choice[d]))
        cash, shares = Decimal(acc['cash']), Decimal(acc['shares'])
        worth = cash + shares * price
        target = (worth * want / price).quantize(step, ROUND_DOWN) if want >= 0 else -(worth * -want / price).quantize(step, ROUND_DOWN)
        change = target - shares
        if change != 0:
            fee = money(abs(change) * price * Decimal(str(COST)))
            if change > 0 and change * price + fee > cash:
                change = ((cash - fee) / price).quantize(step, ROUND_DOWN)
                fee = money(abs(change) * price * Decimal(str(COST)))
            if change != 0:
                cash = money(cash - change * price - fee)
                shares += change
                acc['trades'].append({'date': d, 'price': str(price), 'shares': str(change), 'fee': str(fee),
                                      'hold': choice[d]})
                print('%s: %s %s shares at $%s (fee $%s): now %s.' % (d, 'bought' if change > 0 else 'sold', abs(change),
                                                                     money(price), fee, words(choice[d]).lower()))
        acc['cash'], acc['shares'], acc['last'] = str(cash), str(shares), d
    with open(path, 'w') as fh:
        json.dump(acc, fh, indent=1)
    price = prices[acc['last']] if acc['last'] else prices[str(p.dates[-1])]
    worth = money(Decimal(acc['cash']) + Decimal(acc['shares']) * price)
    start = Decimal(acc['start_cash'])
    hold = price / Decimal(acc['start_price']) - 1
    print('The account (%s): $%s in cash and %s shares, worth $%s: %s since %s (buying and holding: %s).'
          % (path, acc['cash'], acc['shares'], worth, pct(float(worth / start - 1)), acc['started'], pct(float(hold))))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = hyperion_engine.add_args(sub.add_parser('base', help='learn the base on made-up markets'))
    b.add_argument('--generations', type=int, default=300)
    b.add_argument('--pool', type=int, default=240, help='made-up markets to learn from')
    b.add_argument('--markets', type=int, default=24, help='markets each try trades, each generation')
    b.add_argument('--pairs', type=int, default=12)
    b.add_argument('--short', action='store_true', help='allow betting on falls too')
    b.add_argument('--resume', action='store_true')
    b.add_argument('--seed', type=int, default=0)
    s = hyperion_engine.add_args(sub.add_parser('learn', help='specialise on your market'))
    s.add_argument('prices')
    s.add_argument('--generations', type=int, default=150)
    s.add_argument('--windows', type=int, help='stretches of your market each try trades (16; 4 on the board)')
    s.add_argument('--pairs', type=int, default=8)
    s.add_argument('--stay', type=float, default=2.0, help='how strongly it stays near the base (less: it changes more)')
    s.add_argument('--short', action='store_true', help='start from the base that can bet on falls')
    s.add_argument('--base', help='which base (default runs/kepler/trader-base.npz)')
    s.add_argument('--name', help='what to call it (default: the CSV\'s name)')
    s.add_argument('--seed', type=int, default=0)
    for name, about in (('test', 'how it did on days it never learned from (or on another market)'),
                        ('today', 'what it would hold after the last close, and why'),
                        ('paper', 'a pretend-money account that follows it')):
        x = hyperion_engine.add_args(sub.add_parser(name, help=about))
        x.add_argument('prices')
        x.add_argument('--model', help='which trained Kepler (default: the one for this CSV\'s name)')
        x.add_argument('--name')
        if name == 'today':
            x.add_argument('--json', action='store_true', help='print it as JSON (for another program, like Sentinel)')
        if name == 'paper':
            x.add_argument('--cash', default='10000', help='what the account starts with (default $10000)')
            x.add_argument('--account', help='the account file (default runs/kepler/paper-NAME.json)')
            x.add_argument('--fractional', action='store_true', help='allow parts of shares')
    pf = hyperion_engine.add_args(sub.add_parser('portfolio', help='several markets from one account (a share each, by how calm it is)'))
    pf.add_argument('prices', nargs='+', help='two or more price CSVs')
    pf.add_argument('--model', help='which trader (default: the base)')
    pf.add_argument('--short', action='store_true', help='the base that can bet on falls too')
    pf.add_argument('--json', action='store_true')
    a = ap.parse_args(argv)
    eng = hyperion_engine.from_args(a, seed=getattr(a, 'seed', 0))
    try:
        {'base': cmd_base, 'learn': cmd_learn, 'test': cmd_test, 'today': cmd_today, 'paper': cmd_paper,
         'portfolio': cmd_portfolio}[a.cmd](a, eng)
    except ValueError as e:
        raise SystemExit(str(e))
    finally:
        eng.close()


if __name__ == '__main__':
    sys.exit(main())
