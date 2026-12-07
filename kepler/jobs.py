"""Kepler's real-life jobs: money, tables of data, and a company's books. Made up fresh every time, each
with the program that answers it (run by kepler.calc, so the answer is exact).

    money       budgets, splitting a bill and the tip, discounts and tax, interest, pay, savings goals
    tables      a table's columns (sales, spending, stock): totals, averages, the biggest, by group, by month
    company     a company's books (revenue and costs by team, by month): profit, margin, growth, burn, runway

Kepler only ever reads a table's name and its columns, never its rows: the program does the reading, so a
table of ten rows and one of ten million are the same to it. Column and value names change from example to
example, so it learns to read any table's own words, not these ones.
"""
import random

import numpy as np

from .calc import Table, run

JOBS = ('money', 'tables', 'company')


def _m(r, lo, hi, cents=True):
    v = r.uniform(lo, hi)
    return ('%.2f' % v) if cents and r.random() < 0.5 else str(int(v))


def money(r):
    k = r.randrange(10)
    if k == 0:
        b, xs = _m(r, 800, 4000, False), [_m(r, 50, 600) for _ in range(r.randint(2, 4))]
        names = r.sample(['rent', 'food', 'transport', 'phone', 'gym', 'fun', 'savings', 'internet'], len(xs))
        parts = ', '.join('%s $%s' % (n, x) for n, x in zip(names, xs))
        return 'My budget is $%s a month. I spend %s. How much is left?' % (b, parts), '%s - %s' % (b, ' - '.join(xs))
    if k == 1:
        x, p, n = _m(r, 20, 400), r.choice([10, 15, 18, 20, 22]), r.randint(2, 8)
        return 'Dinner was $%s, plus a %d%% tip, split between %d people. How much does each pay?' % (x, p, n), 'round(%s * (1 + %d/100) / %d, 2)' % (x, p, n)
    if k == 2:
        x, d, t = _m(r, 10, 900), r.choice([10, 15, 20, 25, 30, 40, 50]), r.choice(['6.625', '7', '8.25', '6', '5', '4.5'])
        return 'A $%s item is %d%% off, then there\'s %s%% sales tax. What do I pay?' % (x, d, t), 'round(%s * (1 - %d/100) * (1 + %s/100), 2)' % (x, d, t)
    if k == 3:
        p, rate, y = _m(r, 100, 20000, False), r.choice(['2', '3.5', '4', '4.5', '5']), r.randint(1, 10)
        if r.random() < 0.5:
            return 'I put $%s in savings at %s%% a year, simple interest. How much after %d years?' % (p, rate, y), 'round(%s * (1 + %s/100 * %d), 2)' % (p, rate, y)
        return 'I put $%s in at %s%% a year, compounded monthly. How much after %d years?' % (p, rate, y), 'round(%s * (1 + %s/100/12) ^ (12 * %d), 2)' % (p, rate, y)
    if k == 4:
        h, w, t = _m(r, 12, 60), r.randint(10, 45), r.choice([10, 12, 15, 18, 20, 22])
        return 'I earn $%s an hour for %d hours a week, and %d%% goes to tax. What do I take home a week?' % (h, w, t), 'round(%s * %d * (1 - %d/100), 2)' % (h, w, t)
    if k == 5:
        g, s, m = _m(r, 500, 20000, False), _m(r, 0, 400, False), _m(r, 25, 600, False)
        return 'I want to save $%s. I have $%s and put away $%s a month. How many months will it take?' % (g, s, m), 'ceil((%s - %s) / %s)' % (g, s, m)
    if k == 6:
        n1, x1, n2, x2 = r.randint(2, 12), _m(r, 2, 30), r.randint(13, 48), _m(r, 20, 90)
        return 'A pack of %d costs $%s and a pack of %d costs $%s. How much cheaper per item is the cheaper one?' % (n1, x1, n2, x2), 'round(abs(%s/%d - %s/%d), 2)' % (x1, n1, x2, n2)
    if k == 7:
        a, b = _m(r, 5, 900), _m(r, 5, 900)
        return 'The price went from $%s to $%s. By what percent did it change?' % (a, b), 'round((%s - %s) / %s * 100, 1)' % (b, a, a)
    if k == 8:
        x, rate, cur = _m(r, 10, 5000), r.choice(['0.92', '0.79', '149.5', '1.36', '83.2']), r.choice(['euros', 'pounds', 'yen', 'dollars (CAD)', 'rupees'])
        return 'How much is $%s in %s, at 1 dollar = %s?' % (x, cur, rate), 'round(%s * %s, 2)' % (x, rate)
    xs = [_m(r, 3, 120) for _ in range(r.randint(2, 6))]
    who = r.randint(2, 5)
    return 'A receipt has %s. Split evenly between %d, what does each owe?' % (', '.join('$' + x for x in xs), who), 'round((%s) / %d, 2)' % (' + '.join(xs), who)


# ── tables ──────────────────────────────────────────────────────────────────────────────────────────

WORDS = {
    'amount': ['amount', 'total', 'value', 'sales', 'revenue', 'spend'],
    'region': ['region', 'area', 'zone', 'territory', 'store', 'city'],
    'product': ['product', 'item', 'sku', 'model'],
    'units': ['units', 'qty', 'quantity', 'count'],
    'dept': ['dept', 'team', 'department', 'division'],
    'category': ['category', 'type', 'kind'],
}
VALUES = {
    'region': ['north', 'south', 'east', 'west', 'central', 'online', 'boston', 'denver', 'austin', 'newark'],
    'product': ['widget', 'gadget', 'gizmo', 'sprocket', 'lamp', 'chair', 'desk', 'mug', 'cable', 'charger'],
    'dept': ['sales', 'engineering', 'marketing', 'support', 'ops', 'finance', 'design', 'legal'],
    'category': ['travel', 'software', 'hardware', 'meals', 'rent', 'ads', 'training', 'shipping'],
}


def _dates(r, n, year=None):
    y = year or r.choice([2025, 2026])
    return ['%d-%02d-%02d' % (y if r.random() < 0.8 else y - 1, r.randint(1, 12), r.randint(1, 28)) for _ in range(n)]


def make_table(r, kind=None, rows=60):
    """A made-up table, with its own column names: (Table, name, {role: column name}, {role: its values})."""
    kind = kind or r.choice(['sales', 'spending'])
    if kind == 'sales':
        roles = ['region', 'product', 'units', 'amount']
        name = r.choice(['sales', 'orders', 'invoices'])
    else:
        roles = ['dept', 'category', 'amount']
        name = r.choice(['expenses', 'spending', 'purchases'])
    names = {role: r.choice(WORDS[role]) for role in roles}
    if len(set(names.values())) < len(names):
        names = {role: WORDS[role][0] for role in roles}
    vals = {role: r.sample(VALUES[role], r.randint(3, 6)) for role in roles if role in VALUES}
    cols = {'date': _dates(r, rows)}
    for role in roles:
        if role in VALUES:
            cols[names[role]] = [r.choice(vals[role]) for _ in range(rows)]
        elif role == 'units':
            cols[names[role]] = [r.randint(1, 40) for _ in range(rows)]
        else:
            cols[names[role]] = [round(r.uniform(5, 2000), 2) for _ in range(rows)]
    return Table(cols), name, names, vals


def tables(r, rows=60):
    t, name, n, vals = make_table(r, rows=rows)
    amt = n['amount']
    group = r.choice([k for k in vals])
    g, val = n[group], r.choice(vals[group])
    months = sorted(set(t.cols['month'].tolist()))
    mo = r.choice(months)
    k = r.randrange(11)
    q, p = {
        0: ('What is the total %s?' % amt, 'sum(%s)' % amt),
        1: ('What is the total %s for %s %s?' % (amt, g, val), 'sum(%s | %s=%s)' % (amt, g, val)),
        2: ('What is the average %s for %s %s?' % (amt, g, val), 'round(mean(%s | %s=%s), 2)' % (amt, g, val)),
        3: ('How many rows have %s over %d?' % (amt, 500), 'count(%s | %s>500)' % (amt, amt)),
        4: ('Total %s by %s?' % (amt, g), 'sum(%s) by %s' % (amt, g)),
        5: ('Which %s has the most %s?' % (g, amt), 'sum(%s) by %s top 1' % (amt, g)),
        6: ('Top 3 %s by %s?' % (g, amt), 'sum(%s) by %s top 3' % (amt, g)),
        7: ('%s per month?' % amt.capitalize(), 'sum(%s) per month' % amt),
        8: ('What share of the %s was %s %s, in percent?' % (amt, g, val), 'round(sum(%s | %s=%s) / sum(%s) * 100, 1)' % (amt, g, val, amt)),
        9: ('What was the biggest single %s?' % amt, 'max(%s)' % amt),
        10: ('Total %s in %s for %s %s?' % (amt, mo, g, val), 'sum(%s | %s=%s, month=%s)' % (amt, g, val, mo)),
    }[k]
    return t.schema(name), q, p, t


def company(r, rows=240):
    """A company's books: date, team, revenue or cost, amount."""
    year = r.choice([2025, 2026])
    dept, kind, amt = r.choice(WORDS['dept']), r.choice(['type', 'kind', 'line']), r.choice(['amount', 'usd', 'value'])
    teams = r.sample(VALUES['dept'], r.randint(3, 6))
    cols = {'date': _dates(r, rows, year), dept: [r.choice(teams) for _ in range(rows)],
            kind: [r.choice(['revenue', 'revenue', 'cost']) for _ in range(rows)], amt: [round(r.uniform(100, 50000), 2) for _ in range(rows)]}
    t = Table(cols)
    name = r.choice(['ledger', 'books', 'transactions', 'finance'])
    y = str(year)
    m1, m2 = '%d-%02d' % (year, r.randint(1, 11)), None
    m2 = '%d-%02d' % (year, int(m1[5:]) + 1)
    team = r.choice(teams)
    rev = 'sum(%s | %s=revenue, year=%s)' % (amt, kind, y)
    cost = 'sum(%s | %s=cost, year=%s)' % (amt, kind, y)
    k = r.randrange(9)
    if k == 0:
        return t.schema(name), 'What was the profit in %s?' % y, '%s - %s' % (rev, cost), t
    if k == 1:
        return t.schema(name), 'What was the profit margin in %s, in percent?' % y, 'round((%s - %s) / %s * 100, 1)' % (rev, cost, rev), t
    if k == 2:
        a = 'sum(%s | %s=revenue, month=%s)' % (amt, kind, m1)
        b = 'sum(%s | %s=revenue, month=%s)' % (amt, kind, m2)
        return t.schema(name), 'By what percent did revenue grow from %s to %s?' % (m1, m2), 'round((%s - %s) / %s * 100, 1)' % (b, a, a), t
    if k == 3:
        return t.schema(name), 'What is the average monthly cost in %s?' % y, 'round(%s / 12, 2)' % cost, t
    if k == 4:
        cash = r.randint(50, 900) * 1000
        return t.schema(name), 'We have $%d in the bank. At %s\'s average monthly cost, how many months of runway is that?' % (cash, y), 'round(%d / (%s / 12), 1)' % (cash, cost), t
    if k == 5:
        return t.schema(name), 'Revenue by %s in %s?' % (dept, y), 'sum(%s | %s=revenue, year=%s) by %s' % (amt, kind, y, dept), t
    if k == 6:
        return t.schema(name), 'Which %s cost the most in %s?' % (dept, y), 'sum(%s | %s=cost, year=%s) by %s top 1' % (amt, kind, y, dept), t
    if k == 7:
        return t.schema(name), 'Monthly revenue for %s?' % team, 'sum(%s | %s=revenue, %s=%s) per month' % (amt, kind, dept, team), t
    return t.schema(name), 'How much did %s spend in %s?' % (team, m1), 'sum(%s | %s=cost, %s=%s, month=%s)' % (amt, kind, dept, team, m1), t


def example(r, job=None):
    """One job: (context, question, program, table or None)."""
    job = job or r.choice(JOBS)
    if job == 'money':
        q, p = money(r)
        return '', q, p, None
    if job == 'tables':
        return tables(r)
    return company(r)


def answer(example_):
    return run(example_[2], example_[3])


def rng(seed):
    return random.Random(seed)


def numbers(seed):
    return np.random.default_rng(seed)
