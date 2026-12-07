"""Teach Kepler your own table, on Hyperion: your column names, your values, the questions you'd ask.

    python3 specialize.py --csv sales.csv
    python3 specialize.py --csv sales.csv --backend board        # on the real Arty
    python3 ask.py --csv sales.csv --adapter runs/kepler/sales-addon.npz "Total amount by region?"

It makes practice questions from your table, works out Kepler's part of them once (with Hyperion's exact
maths on this computer), then trains a small add-on (two little matrices) with every multiply on Hyperion. Kepler itself doesn't change, and your table
never leaves your computer: only the add-on is saved.
"""
import argparse
import os
import time

import numpy as np

import hyperion_engine
from kepler import calc
from kepler.model import Kepler
from kepler.solve import specialize


def main(argv=None):
    ap = hyperion_engine.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('--csv', required=True)
    ap.add_argument('--name', help='what to call the table (its file name if left out)')
    ap.add_argument('--model', default='runs/kepler/best.npz')
    ap.add_argument('--examples', type=int, default=400)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--rank', type=int, default=16, help='how big the add-on is')
    ap.add_argument('--out', help='where to save the add-on (runs/kepler/NAME-addon.npz)')
    args = ap.parse_args(argv)
    model, _ = Kepler.load(args.model)
    table = calc.Table.from_csv(args.csv)
    name = args.name or os.path.splitext(os.path.basename(args.csv))[0].lower().replace(' ', '_')
    eng = hyperion_engine.from_args(args)
    print('Teaching Kepler %s (%s), on %s' % (name, table.schema(name), args.backend))
    t0 = time.time()
    # Kepler's own part, once: with Hyperion's exact maths on this computer (the same numbers the board would
    # give, without sending millions of multiplies down the USB link); then the add-on trains on --backend.
    feat = hyperion_engine.Engine('numpy') if args.backend in ('board', 'fake') else eng
    ad, losses = specialize(model, eng, table, name, n=args.examples, steps=args.steps, rank=args.rank, log=print, feat_eng=feat)
    out = args.out or os.path.join(os.path.dirname(args.model) or '.', '%s-addon.npz' % name)
    np.savez(out, **ad)
    print('loss %.3f -> %.3f in %.0fs; saved the add-on to %s' % (np.mean(losses[:20]), np.mean(losses[-20:]), time.time() - t0, out))
    print(eng.report())
    eng.close()


if __name__ == '__main__':
    main()
