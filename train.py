"""Train Kepler, with every matrix multiply on Hyperion (or Hyperion's maths on this computer).

Its real-life jobs (money, tables, a company's books), for which it writes programs that kepler.calc runs
exactly; or the warm-up (one-digit, then two, then three-digit maths). The big version of Kepler is trained
on a GPU (hyperion-model-training, on RunPod) and specialized here on your own data (specialize.py).

    python3 train.py                                  # the jobs, on Hyperion's maths here (numpy)
    python3 train.py --job money                      # only money questions
    python3 train.py --job warmup                     # the warm-up maths
    python3 train.py --backend fake --steps 20        # a few steps through the pretend board
    python3 train.py --backend board --steps 20       # a few steps on the real Arty
    python3 train.py --resume                         # carry on from runs/kepler/last.npz

It saves to runs/kepler/ (last.npz, and best.npz whenever it gets more right), and prints how it's going.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

import hyperion_engine
from kepler import calc, jobs, tasks
from kepler.model import AdamW, Kepler


def schedule(step, steps, lr, warm=100):
    if step < warm:
        return lr * (step + 1) / warm
    t = (step - warm) / max(1, steps - warm)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def job_accuracy(model, eng, rng, job, n=16):
    """How often the program it writes gives exactly the right answer."""
    exs = [jobs.example(rng, job) for _ in range(n)]
    got = model.answer(eng, [tasks.prompt(c, q) for c, q, _, _ in exs], most=160)
    right = 0
    for (c, q, p, t), g in zip(exs, got):
        try:
            right += calc.run(g, t) == calc.run(p, t)
        except calc.CalcError:
            pass
    return right / n, [((q, p), g) for (c, q, p, t), g in zip(exs[:3], got)]


def accuracy(model, eng, rng, level, n=64, which=None):
    probs = [tasks.problem(rng, level, which) for _ in range(n)]
    got = model.answer(eng, [q for q, _ in probs])
    return sum(g == a for g, (_, a) in zip(got, probs)) / n, list(zip(probs, got))[:3]


def main(argv=None):
    ap = hyperion_engine.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('--config', default='configs/small.json', help='the model\'s size (configs/*.json)')
    ap.add_argument('--job', default='all', choices=('all', 'warmup') + jobs.JOBS, help='its real-life jobs (all, money, tables, company), or the warm-up maths')
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--level', default='auto', help='1, 2 or 3 digits; auto starts at 1 and moves up at 90%% right')
    ap.add_argument('--tasks', help='only these, with commas (%s)' % ','.join(sorted(tasks.TASKS)))
    ap.add_argument('--every', type=int, default=100, help='check and save every this many steps')
    ap.add_argument('--out', default='runs/kepler')
    ap.add_argument('--resume', action='store_true', help='carry on from OUT/last.npz')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)

    which = args.tasks.split(',') if args.tasks else None
    for t in which or []:
        if t not in tasks.TASKS:
            sys.exit('No task called %r. The tasks: %s' % (t, ', '.join(sorted(tasks.TASKS))))
    os.makedirs(args.out, exist_ok=True)
    eng = hyperion_engine.from_args(args, seed=args.seed)
    cfg = json.load(open(args.config)) if os.path.exists(args.config) else {}
    last = os.path.join(args.out, 'last.npz')
    start, level, best = 0, 1 if args.level == 'auto' else int(args.level), -1.0
    if args.resume and os.path.exists(last):
        model, extra = Kepler.load(last)
        start, level, best = extra.get('step', 0), extra.get('level', level) if args.level == 'auto' else level, extra.get('best', -1.0)
        opt = AdamW(model.p, lr=args.lr)
        if os.path.exists(last + '.adam.npz'):
            opt.load_state(np.load(last + '.adam.npz'))
        print('carrying on from step %d (level %d)' % (start, level))
    else:
        model = Kepler(cfg, seed=args.seed)
        opt = AdamW(model.p, lr=args.lr)
    rng = tasks.rng(args.seed * 1000 + start)
    print('Kepler: %s weights, %s; on %s' % ('{:,}'.format(model.count()), json.dumps(model.cfg), args.backend))
    t0, losses = time.time(), []
    for step in range(start, args.steps):
        x, y, m = tasks.batch(rng, args.batch, model.cfg['ctx'], level, which, make=None if args.job == 'warmup' else tasks.job(None if args.job == 'all' else args.job))
        loss, grads = model.loss(eng, x, y, m)
        opt.step(model.p, grads, schedule(step, args.steps, args.lr))
        losses.append(loss)
        if (step + 1) % args.every == 0 or step + 1 == args.steps:
            if args.job == 'warmup':
                acc, seen = accuracy(model, eng, tasks.rng(10 ** 6 + step), level, which=which)
            else:
                acc, seen = job_accuracy(model, eng, jobs.rng(10 ** 6 + step), None if args.job == 'all' else args.job)
            print('step %5d  level %d  loss %.3f  right %3d%%  (%.1fs)  e.g. %s' % (
                step + 1, level, float(np.mean(losses)), round(acc * 100), time.time() - t0,
                '; '.join('%s -> %s %s' % (q[-50:], g[:70], 'yes' if g == a else '(should be %s)' % a[:70]) for (q, a), g in seen[:2])), flush=True)
            losses = []
            extra = {'step': step + 1, 'level': level, 'best': max(best, acc), 'backend': args.backend}
            model.save(last, extra)
            np.savez(last + '.adam.npz', **opt.state())
            if acc > best:
                best = acc
                model.save(os.path.join(args.out, 'best.npz'), extra)
            if args.job == 'warmup' and args.level == 'auto' and acc >= 0.9 and level < 3:
                model.save(os.path.join(args.out, 'passed-level-%d.npz' % level), extra)   # kept: the one that passed
                level += 1
                best = -1.0
                print('         90%% right: on to level %d' % level, flush=True)
    print(eng.report())
    eng.close()


if __name__ == '__main__':
    main()
