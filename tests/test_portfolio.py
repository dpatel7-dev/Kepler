"""Several markets from one account: the shares, the days they share, and the account's sums."""
import unittest

import numpy as np

import hyperion_engine
from kepler import market
from kepler.portfolio import align, run, shares
from kepler.trader import LONG, Trader, backtest


class Portfolio(unittest.TestCase):
    def test_shares_follow_calm(self):
        calm = 100 * np.exp(np.cumsum(np.full(300, 0.001) + 0.005 * np.sin(np.arange(300))))
        wild = 100 * np.exp(np.cumsum(np.full(300, 0.001) + 0.02 * np.sin(np.arange(300))))
        w = shares(np.stack([calm, wild]))
        self.assertTrue(np.allclose(w.sum(0), 1))
        self.assertGreater(w[0, -1], 0.7)                    # the calm one gets most of the money

    def test_only_the_days_they_share(self):
        a = market.made_up(700, seed=1, name='a')
        b = market.made_up(700, seed=2, name='b')
        b.dates, b.close = b.dates[50:], b.close[50:]
        b.open = b.high = b.low = b.volume = None
        days, (a2, b2) = align([a, b])
        self.assertEqual(len(days), 650)
        self.assertEqual(list(a2.dates), list(b2.dates))

    def test_one_market_is_just_the_trader(self):
        eng = hyperion_engine.Engine('numpy')
        t = Trader(LONG, seed=3)
        p = market.made_up(600, seed=5, name='only')
        r = run(t, eng, [p])
        alone = backtest(p.close[market.WARM:], r['held'][0])
        self.assertTrue(np.allclose(r['account'].daily, alone))
        self.assertAlmostEqual(r['each'][0]['share_now'], 1.0)
        with self.assertRaises(ValueError):
            run(t, eng, [market.made_up(100, seed=1)])            # too short to warm up


if __name__ == '__main__':
    unittest.main()
