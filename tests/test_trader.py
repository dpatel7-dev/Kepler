import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from decimal import Decimal

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import hyperion_engine                                                  # noqa: E402
import trade                                                            # noqa: E402
from kepler import market                                               # noqa: E402
from kepler.trader import ES, LONG, Trader, backtest, decide, hold_all, score, soft  # noqa: E402


def write(path, text):
    with open(path, 'w') as f:
        f.write(text)


class TestPrices(unittest.TestCase):
    def test_reading_a_messy_csv(self):
        t = tempfile.mkdtemp()
        try:
            p = market.made_up(300, seed=1)
            rows = ['Date,Close,Adj Close,Volume']
            for i in range(len(p)):                      # newest first, US dates, dollar signs, a split at 150
                adj = p.close[i]
                raw = adj * (2 if i < 150 else 1)
                rows.append('%s,$%.2f,%.4f,"%s"' % (p.dates[i].strftime('%m/%d/%Y'), raw, adj, '{:,}'.format(int(p.volume[i]))))
            rows.insert(5, rows[5])                     # a day twice
            write(os.path.join(t, 'x.csv'), '\n'.join([rows[0]] + rows[:0:-1]) + '\n')
            got = market.read(os.path.join(t, 'x.csv'))
            self.assertEqual(len(got), 300)
            self.assertEqual(got.dates, p.dates)
            self.assertTrue(np.allclose(got.close, np.round(p.close, 4)))    # the adjusted close, not the split one
            self.assertIsNotNone(got.volume)
            self.assertIsNone(got.high)
            write(os.path.join(t, 'y.csv'), 'date,close\n2026-01-02,10\n')
            with self.assertRaises(ValueError):
                market.read(os.path.join(t, 'y.csv'))
            write(os.path.join(t, 'z.csv'), 'when,amount\n2026-01-02,10\n')
            with self.assertRaises(ValueError):
                market.read(os.path.join(t, 'z.csv'))
        finally:
            shutil.rmtree(t)

    def test_a_day_only_knows_its_past(self):
        p = market.made_up(600, seed=5)
        whole = market.features(p)
        for end in (250, 400, 599):
            part, _ = p.part(0, end)
            self.assertTrue(np.allclose(market.features(part)[-1], whole[end - 1], atol=1e-5), end)

    def test_made_up_markets_have_moods(self):
        p = market.made_up(3000, seed=9)
        self.assertGreater(len(set(p.moods)), 2)
        self.assertTrue((p.high >= p.close - 1e-9).all() and (p.low <= p.close + 1e-9).all())


class TestTrading(unittest.TestCase):
    def test_backtest_and_costs(self):
        close = np.array([100.0, 110.0, 99.0, 99.0])
        daily = backtest(close, [1.0, 0.0, 0.5], cost=0.01)
        self.assertTrue(np.allclose(daily, [0.10 - 0.01, 0.0 - 0.01, 0.0 - 0.005]))
        h = hold_all(close, cost=0.0)
        self.assertAlmostEqual(h.total, -0.01)
        self.assertAlmostEqual(h.worst_drop, 0.1)
        self.assertEqual(h.trades, 1)

    def test_it_doesnt_flip_back_and_forth(self):
        s = np.array([[0, 0, 1.0], [0.05, 0, 0], [0.5, 0, 0], [0.5, 0, 0.45]])
        self.assertEqual(list(decide(s, 0, hold=0.1)), [2, 2, 0, 0])

    def test_score_likes_steady(self):
        steady = np.full(252, 0.0004)
        wild = np.tile([0.05, -0.04686], 126)          # the same growth, by a bumpier road
        self.assertGreater(score(steady), score(wild))

    def test_soft_is_between_the_choices(self):
        s = np.random.default_rng(0).normal(size=(10, 3))
        h = soft(s, LONG)
        self.assertTrue(((h >= 0) & (h <= 1)).all())

    def test_a_new_trader_starts_out_holding_mostly(self):
        eng = hyperion_engine.Engine('numpy')
        t = Trader()
        f = market.features(market.made_up(400, seed=3))[market.WARM:]
        held = np.array(t.choices)[decide(t.scores(eng, f), t.cash)]
        self.assertGreater(held.mean(), 0.5)

    def test_es_learns(self):
        target = np.array([1.0, -2.0, 0.5])
        es = ES(np.zeros(3), pairs=8, sigma=0.1, lr=0.05, seed=0)
        for _ in range(300):
            es.generation(lambda tries: [-float(((th - target) ** 2).sum()) for th in tries])
        self.assertLess(np.abs(es.theta - target).max(), 0.2)

    def test_save_and_load(self):
        t = tempfile.mkdtemp()
        try:
            a = Trader(seed=4)
            a.save(os.path.join(t, 'x.npz'), {'name': 'x'})
            b, extra = Trader.load(os.path.join(t, 'x.npz'))
            self.assertTrue(np.array_equal(a.flat(), b.flat()))
            self.assertEqual((b.choices, extra), (LONG, {'name': 'x'}))
        finally:
            shutil.rmtree(t)


class TestCommand(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.mkdtemp()
        self.was = os.getcwd()
        os.chdir(self.t)
        market.write(market.made_up(700, seed=11), 'acme.csv')

    def tearDown(self):
        os.chdir(self.was)
        shutil.rmtree(self.t)

    def say(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            trade.main(list(argv))
        return out.getvalue()

    def test_base_learn_test_today_paper(self):
        with self.assertRaises(SystemExit):
            self.say('learn', 'acme.csv')                                   # no base yet
        self.say('base', '--generations', '2', '--pool', '6', '--markets', '4', '--pairs', '2')
        self.assertTrue(os.path.exists('runs/kepler/trader-base.npz'))
        out = self.say('learn', 'acme.csv', '--generations', '5', '--pairs', '2', '--windows', '2')
        self.assertIn('never learned from', out)
        self.assertTrue(os.path.exists('runs/kepler/trader-acme.npz'))
        self.assertIn('Only the days it never learned from', self.say('test', 'acme.csv'))
        self.assertTrue(os.path.exists('runs/kepler/acme-test.csv'))
        today = json.loads(self.say('today', 'acme.csv', '--json'))
        self.assertIn(today['hold'], LONG)
        self.say('paper', 'acme.csv', '--cash', '5000')
        with open('runs/kepler/paper-acme.json') as f:
            acc = json.load(f)
        price = Decimal(acc['start_price'])
        fees = sum(Decimal(x['fee']) for x in acc['trades'])
        spent = sum(Decimal(x['shares']) * Decimal(x['price']) for x in acc['trades'])
        self.assertEqual(Decimal(acc['cash']), Decimal('5000.00') - spent - fees)  # to the cent
        self.assertLessEqual(Decimal(acc['shares']) * price, Decimal('5000'))
        self.assertIn('Nothing new', self.say('paper', 'acme.csv'))

    def test_testing_a_downloaded_trader_with_no_runs_folder_yet(self):
        os.makedirs('downloads')
        Trader(seed=3).save('downloads/trader-base.npz', {'kind': 'base'})
        self.assertFalse(os.path.exists('runs'))
        self.assertIn('never learned from', self.say('test', 'acme.csv', '--model', 'downloads/trader-base.npz'))
        self.assertTrue(os.path.exists('runs/kepler/acme-test.csv'))


if __name__ == '__main__':
    unittest.main()
