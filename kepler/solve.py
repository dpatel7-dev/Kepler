"""Asking Kepler, and teaching it your own data on Hyperion.

solve(): Kepler writes a program for the question, checks it can be read and run, and runs it (exactly). If
its first program doesn't work, it tries again, a few times; if none works, it says so instead of guessing.

specialize(): your own table's columns and values are words Kepler hasn't seen. From your table, this makes
practice questions with their programs (the same kinds as its training), and trains a small add-on on top of
Kepler, on Hyperion: Kepler itself doesn't change, and your data never leaves your desk.
"""
import random

import numpy as np

from . import calc, tasks
from .model import AdamW, adapt, new_adapter, softmax


def solve(model, eng, question, table=None, name='table', tries=4, seed=0):
    """{'program', 'answer' (in words, or None), 'why' (if not), 'tries'}."""
    ctx = table.schema(name) if table is not None else ''
    text = tasks.prompt(ctx, question)
    rng = np.random.default_rng(seed)
    last, why = '', 'no program'
    for i in range(tries):
        prog = model.answer(eng, [text], most=160, temp=0 if i == 0 else 0.6, rng=rng)[0].strip()
        last = prog
        why = calc.check(prog)
        if why:
            continue
        try:
            return {'program': prog, 'answer': calc.show(calc.run(prog, table)), 'why': None, 'tries': i + 1}
        except calc.CalcError as e:
            why = str(e)
    return {'program': last, 'answer': None, 'why': 'I couldn\'t write a program that works (%s).' % why, 'tries': tries}


def examples_for(table, name, n, seed=0):
    """Practice questions for one table of yours: [(context, question, program)], all of which run on it."""
    r = random.Random(seed)
    nums = [c for c, a in table.cols.items() if a.dtype != object]
    words = [c for c, a in table.cols.items() if a.dtype == object and c not in ('date',) and 1 < len(set(a.tolist())) <= 50]
    if not nums:
        raise ValueError('Kepler needs at least one column of numbers in the table')
    months = sorted(set(table.cols['month'].tolist())) if 'month' in table.cols else []
    out, ctx = [], table.schema(name)
    while len(out) < n:
        amt = r.choice(nums)
        g = r.choice(words) if words else None
        val = r.choice(sorted(set(table.cols[g].tolist()))) if g else None
        k = r.randrange(11 if g else 4)
        q, p = [
            ('What is the total %s?' % amt, 'sum(%s)' % amt),
            ('What is the average %s?' % amt, 'round(mean(%s), 2)' % amt),
            ('What was the biggest %s?' % amt, 'max(%s)' % amt),
            ('%s per month?' % amt.capitalize(), 'sum(%s) per month' % amt) if months else ('How many rows are there?', 'count(%s)' % amt),
            ('What is the total %s for %s %s?' % (amt, g, val), 'sum(%s | %s=%s)' % (amt, g, val)),
            ('What is the average %s for %s %s?' % (amt, g, val), 'round(mean(%s | %s=%s), 2)' % (amt, g, val)),
            ('Total %s by %s?' % (amt, g), 'sum(%s) by %s' % (amt, g)),
            ('Which %s has the most %s?' % (g, amt), 'sum(%s) by %s top 1' % (amt, g)),
            ('Top 3 %s by %s?' % (g, amt), 'sum(%s) by %s top 3' % (amt, g)),
            ('What share of the %s was %s %s, in percent?' % (amt, g, val), 'round(sum(%s | %s=%s) / sum(%s) * 100, 1)' % (amt, g, val, amt)),
            ('How many rows are %s %s?' % (g, val), 'count(%s | %s=%s)' % (amt, g, val)),
        ][k]
        try:
            calc.run(p, table)
        except calc.CalcError:
            continue
        out.append((ctx, q, p))
    return out


def specialize(model, eng, table, name, n=400, steps=300, rank=16, lr=3e-3, batch=64, seed=0, log=None, feat_eng=None):
    """Learn an add-on for this table, with every multiply on eng (Hyperion). Returns (add-on, losses).

    The model's own work is done once, up front: the hidden state and the scores at every letter of every
    program. Then only the add-on trains (two small matrices), which is what makes it quick on the Arty.
    feat_eng: what does that up-front work (Hyperion's exact maths on the computer is the same numbers, and far
    quicker than sending a whole Kepler's worth of multiplies down the USB link)."""
    feat_eng = feat_eng or eng
    ex = examples_for(table, name, n, seed)
    ctx_len = model.cfg['ctx']
    feats, base, want = [], [], []
    for i in range(0, len(ex), 16):
        rows = [tasks.encode(tasks.line(tasks.prompt(c, q), p))[:ctx_len + 1] for c, q, p in ex[i:i + 16]]
        T = max(len(r) for r in rows) - 1
        ids = np.zeros((len(rows), T), dtype=np.int64)
        for j, r in enumerate(rows):
            ids[j, :len(r) - 1] = r[:-1]
        h, logits = model.features(feat_eng, ids)
        for j, r in enumerate(rows):
            start = r.index(tasks.SEP) if tasks.SEP in r else len(r) - 1
            for t in range(start, len(r) - 1):         # only where the next letter is part of the program
                feats.append(h[j, t])
                base.append(logits[j, t])
                want.append(r[t + 1])
    H, Z, Y = np.array(feats, np.float32), np.array(base, np.float32), np.array(want)
    ad = new_adapter(H.shape[1], Z.shape[1], rank, seed)
    opt = AdamW(ad, lr=lr, wd=0.0)
    g = np.random.default_rng(seed)
    losses = []
    for step in range(steps):
        pick = g.integers(0, len(H), min(batch, len(H)))
        h, z, y = H[pick], Z[pick], Y[pick]
        out, pre, mid = adapt(eng, ad, h, keep=True)
        p = softmax(z + out)
        losses.append(float(-np.log(p[np.arange(len(y)), y] + 1e-9).mean()))
        d = p
        d[np.arange(len(y)), y] -= 1
        d /= len(y)
        gB = eng.mm(mid.T, d, grad=True)
        dmid = eng.mm(d, ad['B'].T, grad=True) * (pre > 0)
        gA = eng.mm(h.T, dmid, grad=True)
        opt.step(ad, {'A': gA, 'B': gB})
        if log and (step + 1) % 50 == 0:
            log('step %d  loss %.3f' % (step + 1, float(np.mean(losses[-50:]))))
    return ad, losses
