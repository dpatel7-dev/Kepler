"""Kepler's homework: small problems about numbers, made up fresh every time, with their answers.

Each one is a line of text: the question, then the answer. (Between them, and at the end, are two marks
of Kepler's own, SEP and END, that aren't letters: the answer starts after SEP and stops at END.)

    12+7 -> 19        sort 3 1 2 -> 1 2 3        x+4=9, x -> 5        is 7>3 -> yes

These are Kepler's warm-up. Its real-life jobs (money, tables, a company's books) are in jobs.py.

level 1 has one-digit numbers, level 2 two digits, level 3 three. The model only learns from the
part after the colon (the answer); the question is what it reads.
"""
import random

# every letter Kepler knows, in order: 0 is "nothing here" (padding), 1 SEP and 2 END, then a new line and
# every printable letter on a keyboard
CHARS = '\0\x01\x02\n' + ''.join(chr(c) for c in range(32, 127))
STOI = {c: i for i, c in enumerate(CHARS)}
PAD, SEP, END = 0, 1, 2


def encode(text):
    try:
        return [STOI[c] for c in text]
    except KeyError as e:
        raise ValueError('Kepler doesn\'t know the letter %r (it knows: %s)' % (e.args[0], CHARS[1:])) from None


def decode(ids):
    return ''.join(CHARS[i] for i in ids if i > END)


def _n(rng, level, low=0):
    return rng.randint(low, 10 ** level - 1)


def _nums(rng, level, k):
    return [_n(rng, level) for _ in range(k)]


def add(rng, level):
    a, b = _n(rng, level), _n(rng, level)
    return '%d+%d' % (a, b), str(a + b)


def sub(rng, level):
    a, b = _n(rng, level), _n(rng, level)
    return '%d-%d' % (a, b), str(a - b)


def mul(rng, level):
    a, b = _n(rng, max(1, level - 1)), _n(rng, 1)
    return '%d*%d' % (a, b), str(a * b)


def compare(rng, level):
    a, b = _n(rng, level), _n(rng, level)
    op = rng.choice('<>')
    return 'is %d%s%d' % (a, op, b), 'yes' if (a < b if op == '<' else a > b) else 'no'


def biggest(rng, level):
    xs = _nums(rng, level, rng.randint(2, 5))
    which = rng.choice(('max', 'min'))
    return '%s %s' % (which, ' '.join(map(str, xs))), str(max(xs) if which == 'max' else min(xs))


def total(rng, level):
    xs = _nums(rng, max(1, level - 1), rng.randint(2, 4))
    return 'sum %s' % ' '.join(map(str, xs)), str(sum(xs))


def mean(rng, level):
    k = rng.randint(2, 4)
    xs = _nums(rng, level, k - 1)
    m = rng.randint(min(xs), max(xs) + 1)   # pick the mean, then the last number that makes it whole
    last = m * k - sum(xs)
    if last < 0 or last >= 10 ** level:
        xs, last, m = [m] * (k - 1), m, m
    xs.append(last)
    rng.shuffle(xs)
    return 'mean %s' % ' '.join(map(str, xs)), str(m)


def sort(rng, level):
    xs = _nums(rng, max(1, level - 1), rng.randint(2, 5))
    return 'sort %s' % ' '.join(map(str, xs)), ' '.join(map(str, sorted(xs)))


def solve(rng, level):
    x, a = _n(rng, level), _n(rng, level)
    if rng.random() < 0.5:
        return 'x+%d=%d, x' % (a, x + a), str(x)
    a = rng.randint(1, 9)
    return '%d*x=%d, x' % (a, a * x), str(x)


def count(rng, level):
    xs = [rng.randint(0, 9) for _ in range(rng.randint(3, 7))]
    d = rng.choice(xs) if rng.random() < 0.8 else rng.randint(0, 9)
    return 'count %d in %s' % (d, ' '.join(map(str, xs))), str(xs.count(d))


TASKS = {f.__name__: f for f in (add, sub, mul, compare, biggest, total, mean, sort, solve, count)}


def problem(rng, level=1, tasks=None):
    """One problem: (question, answer)."""
    name = rng.choice(tasks or sorted(TASKS))
    return TASKS[name](rng, level)


def line(question, answer):
    return question + CHARS[SEP] + answer + CHARS[END]


def prompt(context, question):
    """What Kepler reads: a table's name and columns (if there's a table), then the question."""
    return (context + '\n' if context else '') + question


def batch(rng, n, ctx, level=1, tasks=None, make=None):
    """n problems as numbers, ready for the model: inputs (n x ctx), targets (n x ctx, the next letter),
    and a mask that's 1 only where the target is part of the answer. make(rng) -> (question, answer) makes
    them (the warm-up's problems if it's left out)."""
    import numpy as np
    x = np.zeros((n, ctx), dtype=np.int64)
    y = np.zeros((n, ctx), dtype=np.int64)
    m = np.zeros((n, ctx), dtype=np.float32)
    for i in range(n):
        while True:
            q, a = make(rng) if make else problem(rng, level, tasks)
            ids = encode(line(q, a))
            if len(ids) <= ctx + 1:
                break
        x[i, :len(ids) - 1] = ids[:-1]
        y[i, :len(ids) - 1] = ids[1:]
        start = ids.index(SEP)              # from SEP on, every next letter is the answer
        m[i, start:len(ids) - 1] = 1.0
    return x, y, m


def rng(seed):
    return random.Random(seed)


def job(job=None):
    """make= for batch(): Kepler's real-life jobs (money, tables, company), as (what it reads, the program)."""
    from . import jobs

    def make(r):
        ctx, q, p, _ = jobs.example(r, job)
        return prompt(ctx, q), p
    return make
