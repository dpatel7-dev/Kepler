"""Ask Kepler something, or see how often it's right.

    python3 ask.py "12+7" "max 3 9 4" "x+4=9, x"       # its answers
    python3 ask.py --check 200                          # 200 fresh problems at each level: how many it gets right
    python3 ask.py --backend board "12+7"               # the same, with the multiplies on the real Arty
"""
import argparse
import os

import hyperion_engine
from kepler import tasks
from kepler.model import Kepler


def main(argv=None):
    ap = hyperion_engine.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('questions', nargs='*')
    ap.add_argument('--model', default='runs/kepler/best.npz')
    ap.add_argument('--check', type=int, metavar='N', help='try N fresh problems at each level, and each kind')
    args = ap.parse_args(argv)
    if not os.path.exists(args.model):
        raise SystemExit('There\'s no %s yet. Train Kepler first: python3 train.py' % args.model)
    model, extra = Kepler.load(args.model)
    eng = hyperion_engine.from_args(args)
    print('Kepler from step %s (trained on %s)' % (extra.get('step', '?'), extra.get('backend', '?')))
    for q, a in zip(args.questions, model.answer(eng, args.questions) if args.questions else []):
        print('  %s : %s' % (q, a))
    if args.check:
        for level in (1, 2, 3):
            row = []
            for name in sorted(tasks.TASKS):
                rng = tasks.rng(level * 7919 + len(name))
                probs = [tasks.problem(rng, level, [name]) for _ in range(args.check)]
                got = model.answer(eng, [q for q, _ in probs])
                row.append('%s %d%%' % (name, round(100 * sum(g == a for g, (_, a) in zip(got, probs)) / args.check)))
            print('  level %d: %s' % (level, ', '.join(row)))
    print(eng.report())
    eng.close()


if __name__ == '__main__':
    main()
