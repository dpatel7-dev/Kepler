"""Kepler's real-life jobs: the calculator is exact, every made-up job's program runs, and a specialization
learned on Hyperion's maths sits on top of a model without changing it."""
import os
import sys
import tempfile
import unittest
from decimal import Decimal

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hyperion_engine as he  # noqa: E402
from kepler import calc, jobs, tasks  # noqa: E402
from kepler.model import Kepler, new_adapter  # noqa: E402
from kepler.solve import solve, specialize, examples_for  # noqa: E402


class Calculator(unittest.TestCase):
    def test_any_garbage_is_a_calc_error(self):
        import random
        r = random.Random(0)
        letters = 'sumoundmeancountby top per|()=<>,.0123456789 amountregion+-*/^'
        t = calc.Table({'amount': [1.0, 2.0], 'region': ['a', 'b']})
        for _ in range(3000):
            text = ''.join(r.choice(letters) for _ in range(r.randint(1, 40)))
            try:
                calc.run(text, t)
            except calc.CalcError:
                pass
            self.assertTrue(calc.check(text) is None or isinstance(calc.check(text), str))

    def test_money_is_exact(self):
        self.assertEqual(calc.run('0.1 + 0.2'), Decimal('0.3'))
        self.assertEqual(calc.show(calc.run('round(84.50 * (1 + 18/100) / 3, 2)')), '33.24')
        self.assertEqual(calc.show(calc.run('ceil((5000 - 1200) / 350)')), '11')
        self.assertEqual(calc.show(calc.run('round(1000 * (1 + 5/100/12) ^ (12 * 3), 2)')), '1161.47')

    def test_tables(self):
        t = calc.Table({'date': ['2026-01-05', '2026-01-20', '2026-02-03', '2026-02-11'], 'Region': ['West', 'east', 'west', 'north'],
                        'amount': ['100.5', '200', '300', '50']})
        self.assertEqual(t.schema('sales'), 'sales: date, region, amount')
        self.assertEqual(calc.run('sum(amount)', t), Decimal('650.5'))
        self.assertEqual(calc.run('mean(amount | region=west)', t), Decimal('200.25'))
        self.assertEqual(calc.run('count(amount | amount>90, month=2026-01)', t), 2)
        self.assertEqual(calc.run('sum(amount) by region top 2', t), [('west', Decimal('400.5')), ('east', Decimal('200'))])
        self.assertEqual(calc.run('sum(amount) per month', t), [('2026-01', Decimal('300.5')), ('2026-02', Decimal('350'))])
        self.assertEqual(calc.run('sum(amount | region!=west)', t), Decimal('250'))
        for bad in ('sum(amount | region=west', 'sum(cost)', 'mean(region)', 'nope(3)', '1/0', 'sum(amount) by'):
            with self.assertRaises(calc.CalcError):
                calc.run(bad, t)

    def test_a_million_rows(self):
        n = 1_000_000
        g = np.random.default_rng(0)
        t = calc.Table({'dept': np.array(['a', 'b', 'c'], dtype=object)[g.integers(0, 3, n)], 'amount': g.random(n)})
        got = calc.run('sum(amount) by dept', t)
        self.assertEqual(len(got), 3)
        self.assertAlmostEqual(float(sum(v for _, v in got)), float(t.cols['amount'].sum()), places=3)


class Jobs(unittest.TestCase):
    def test_every_job_runs(self):
        r = jobs.rng(3)
        for _ in range(600):
            ctx, q, p, t = jobs.example(r)
            self.assertIsNone(calc.check(p), p)
            calc.run(p, t)
            text = tasks.line(tasks.prompt(ctx, q), p)
            self.assertEqual(tasks.decode(tasks.encode(text)), tasks.prompt(ctx, q) + p)
            if t is None:
                self.assertEqual(ctx, '')
            else:
                self.assertTrue(ctx.split(':')[1].strip())

    def test_jobs_for_your_own_table(self):
        g = np.random.default_rng(1)
        t = calc.Table({'date': ['2026-%02d-10' % (i % 12 + 1) for i in range(50)], 'store': list('ab' * 25), 'item': list('xyz' * 16 + 'xy'),
                        'price': g.random(50) * 100})
        for ctx, q, p in examples_for(t, 'shop', 40, seed=2):
            self.assertTrue(ctx.startswith('shop: date, store, item, price'))
            calc.run(p, t)
            self.assertIn('price', p)


class Solving(unittest.TestCase):
    def test_solve_says_when_it_cant(self):
        eng = he.Engine('numpy')
        m = Kepler({'ctx': 64, 'dim': 32, 'heads': 2, 'layers': 1, 'ff': 64, 'vocab': len(tasks.CHARS)}, seed=0)
        out = solve(m, eng, 'What is 2 + 2?', tries=2)
        self.assertIn('program', out)
        if out['answer'] is None:
            self.assertTrue(out['why'])

    def test_specializing_on_hyperion_leaves_the_model_alone(self):
        eng = he.Engine('numpy', seed=0)
        m = Kepler({'ctx': 96, 'dim': 32, 'heads': 2, 'layers': 1, 'ff': 64, 'vocab': len(tasks.CHARS)}, seed=1)
        t = calc.Table({'date': ['2026-0%d-01' % (i % 9 + 1) for i in range(30)], 'team': list('pq' * 15), 'cost': np.arange(30) * 3.0})
        before = {k: v.copy() for k, v in m.p.items()}
        ad, losses = specialize(m, eng, t, 'books', n=24, steps=60, rank=8, seed=0)
        self.assertLess(np.mean(losses[-10:]), np.mean(losses[:10]))
        for k in before:
            self.assertTrue(np.array_equal(before[k], m.p[k]))
        self.assertEqual(ad['A'].shape, (32, 8))
        with tempfile.TemporaryDirectory() as d:
            np.savez(os.path.join(d, 'a.npz'), **ad)
            z = np.load(os.path.join(d, 'a.npz'))
            self.assertTrue(np.array_equal(z['B'], ad['B']))

    def test_an_int8_export_runs_on_hyperion(self):
        m = Kepler({'ctx': 24, 'dim': 32, 'heads': 2, 'layers': 1, 'ff': 64, 'vocab': len(tasks.CHARS)}, seed=2)
        with tempfile.TemporaryDirectory() as d:
            out = {'__cfg__': __import__('json').dumps(m.cfg)}
            for k, w in m.p.items():
                if w.ndim == 2 and k not in ('tok', 'pos'):
                    s = np.maximum(np.abs(w).max(0), 1e-8) / 127
                    out[k], out[k + '.s'] = np.clip(np.rint(w / s), -127, 127).astype(np.int8), s.astype(np.float32)
                else:
                    out[k] = w
            np.savez(os.path.join(d, 'k.npz'), **out)
            m2, _ = Kepler.load(os.path.join(d, 'k.npz'))
        self.assertIn('head', m2.q)
        ids = np.array([tasks.encode('sales: a, b\nwhat?')[:20]])
        a, b = m.forward(he.Engine('float'), ids), m2.forward(he.Engine('numpy'), ids)
        self.assertLess(np.abs(a - b).max(), 0.1 * np.abs(a).max())
        self.assertFalse(new_adapter(32, 99)['B'].any())   # a new add-on changes nothing until it's learned


if __name__ == '__main__':
    unittest.main()
