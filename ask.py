"""Ask Kepler about money, or about a table of yours (a CSV), and see the program it wrote and the exact answer.

    python3 ask.py "Dinner was $84.50 plus an 18% tip, split 3 ways. How much each?"
    python3 ask.py --csv sales.csv "Total amount by region?" "Which product sold the most units?"
    python3 ask.py --csv sales.csv --adapter runs/kepler/sales-addon.npz "..."    # with what it learned on your data
    python3 ask.py --check 50                         # 50 new questions of each job: how many it gets exactly right
    python3 ask.py --backend board "..."              # the multiplies on the real Arty

Kepler never shows an answer it couldn't work out with a program: if it can't, it says so.
"""
import argparse
import os

import numpy as np

import hyperion_engine
from kepler import calc, jobs
from kepler.model import Kepler
from kepler.solve import solve


def main(argv=None):
    ap = hyperion_engine.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('questions', nargs='*')
    ap.add_argument('--model', default='runs/kepler/best.npz', help='a model trained here, or exported from hyperion-model-training (kepler.hyp.npz)')
    ap.add_argument('--csv', help='a table to ask about (a CSV with a header row)')
    ap.add_argument('--name', help='what to call the table (its file name if left out)')
    ap.add_argument('--adapter', help='an add-on learned on Hyperion with specialize.py')
    ap.add_argument('--check', type=int, metavar='N', help='N new questions of each job: how many it gets exactly right')
    args = ap.parse_args(argv)
    if not os.path.exists(args.model):
        raise SystemExit('There\'s no %s yet. Train Kepler first (python3 train.py), or put kepler.hyp.npz from RunPod there.' % args.model)
    model, extra = Kepler.load(args.model)
    if args.adapter:
        model.adapter = dict(np.load(args.adapter))
    eng = hyperion_engine.from_args(args)
    table = calc.Table.from_csv(args.csv) if args.csv else None
    name = args.name or (os.path.splitext(os.path.basename(args.csv))[0].lower().replace(' ', '_') if args.csv else 'table')
    print('Kepler (%s weights%s)%s' % ('{:,}'.format(model.count()), ', int8' if model.q else '', '; table %s: %s rows' % (name, '{:,}'.format(table.n)) if table else ''))
    for q in args.questions:
        out = solve(model, eng, q, table, name)
        print('\n  %s\n  program: %s' % (q, out['program']))
        print(('  answer:  ' + out['answer'].replace('\n', '\n           ')) if out['answer'] is not None else '  ' + out['why'])
    if args.check:
        for job in jobs.JOBS:
            r, right = jobs.rng(7919 + len(job)), 0
            for _ in range(args.check):
                c, q, p, t = jobs.example(r, job)
                out = solve(model, eng, q, t, c.split(':')[0] if c else 'table', tries=1)
                right += out['answer'] is not None and out['answer'] == calc.show(calc.run(p, t))
            print('  %-8s %d%% exactly right' % (job, round(100 * right / args.check)))
    print(eng.report())
    eng.close()


if __name__ == '__main__':
    main()
