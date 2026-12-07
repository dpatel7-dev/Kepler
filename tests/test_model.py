"""Kepler's maths: its gradients are right (checked by nudging each weight), and it learns, on Hyperion's maths."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hyperion_engine as he  # noqa: E402
from kepler import tasks  # noqa: E402
from kepler.model import AdamW, Kepler  # noqa: E402

TINY = {'ctx': 14, 'dim': 16, 'heads': 2, 'layers': 2, 'ff': 32}


class Problems(unittest.TestCase):
    def test_every_kind_is_right(self):
        rng = tasks.rng(0)
        for _ in range(300):
            for level in (1, 2, 3):
                q, a = tasks.problem(rng, level)
                ids = tasks.encode(tasks.line(q, a))
                self.assertEqual(tasks.decode(ids), q + a)
                self.assertEqual((ids.index(tasks.SEP), ids[-1]), (len(q), tasks.END))
                if '+' in q and ',' not in q:
                    x, y = q.split('+')
                    self.assertEqual(int(a), int(x) + int(y))
                if q.startswith('sort '):
                    self.assertEqual(a.split(), sorted(q[5:].split(), key=int))
                if q.startswith('mean '):
                    xs = list(map(int, q[5:].split()))
                    self.assertEqual(int(a) * len(xs), sum(xs))
                if ', x' in q and '+' in q:
                    lhs, rhs = q[:-3].split('=')
                    self.assertEqual(int(a) + int(lhs[2:]), int(rhs))

    def test_the_answer_is_what_is_learned(self):
        x, y, m = tasks.batch(tasks.rng(1), 4, 24, 1)
        for i in range(4):
            learned = [int(t) for t, k in zip(y[i], m[i]) if k]
            self.assertEqual(learned[-1], tasks.END)
            self.assertTrue(tasks.decode(x[i]).endswith(tasks.decode(learned)))


class Gradients(unittest.TestCase):
    def test_backprop_matches_nudging(self):
        eng = he.Engine('float')
        m = Kepler(TINY, seed=3)
        m.p = {k: v.astype(np.float64) for k, v in m.p.items()}
        x, y, mask = tasks.batch(tasks.rng(0), 3, TINY['ctx'], 1)
        _, g = m.loss(eng, x, y, mask)
        rng = np.random.default_rng(0)
        for name, P in m.p.items():
            for _ in range(3):
                idx = tuple(int(rng.integers(0, s)) for s in P.shape)
                old = P[idx]
                P[idx] = old + 1e-5
                up = m.loss(eng, x, y, mask)[0]
                P[idx] = old - 1e-5
                down = m.loss(eng, x, y, mask)[0]
                P[idx] = old
                self.assertAlmostEqual((up - down) / 2e-5, float(g[name][idx]), delta=1e-6 + 1e-4 * abs(float(g[name][idx])), msg=name)


class Learning(unittest.TestCase):
    def test_it_learns_on_hyperions_maths(self):
        # one-digit adding, a little while, every multiply through int8: the loss has to come down a lot
        eng = he.Engine('numpy', seed=1)
        m = Kepler({'ctx': 12, 'dim': 32, 'heads': 2, 'layers': 1, 'ff': 64}, seed=1)
        opt = AdamW(m.p, lr=1e-2)
        rng = tasks.rng(5)
        first = last = None
        for step in range(150):
            x, y, mask = tasks.batch(rng, 32, 12, 1, ['add'])
            loss, g = m.loss(eng, x, y, mask)
            opt.step(m.p, g)
            first = first if first is not None else loss
            last = loss
        self.assertLess(last, first * 0.6, (first, last))
        self.assertGreater(eng.calls, 1000)

    def test_saves_and_loads(self):
        m = Kepler(TINY, seed=4)
        with tempfile.TemporaryDirectory() as d:
            m.save(os.path.join(d, 'k.npz'), {'step': 7})
            m2, extra = Kepler.load(os.path.join(d, 'k.npz'))
        self.assertEqual((m2.cfg, extra), (m.cfg, {'step': 7}))
        for k in m.p:
            self.assertTrue(np.array_equal(m.p[k], m2.p[k]))
        self.assertEqual(len(m2.answer(he.Engine('numpy'), ['1+1', 'max 3 4'])), 2)


if __name__ == '__main__':
    unittest.main()
