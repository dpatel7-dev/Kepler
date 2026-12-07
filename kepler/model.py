"""Kepler: a small transformer (the same kind of model as GPT-2, much smaller) for problems about numbers.

Written out by hand in numpy, forwards and backwards, so every matrix multiply, in training too, can go to
Hyperion (through hyperion_engine). What's on the computer: looking up the letters, the norms, softmax,
adding things up, and the optimizer. What's on Hyperion: every multiply of one matrix by another.

The shape:  letters -> embedding (+ where each letter is) -> [attention, then an MLP] x layers -> norm -> scores
for the next letter. Sizes are multiples of 16, so they fill Hyperion's 16 x 16 tiles exactly.
"""
import json

import numpy as np

from .tasks import CHARS

DEFAULT = {'vocab': len(CHARS), 'ctx': 32, 'dim': 64, 'heads': 4, 'layers': 2, 'ff': 128}
MATRICES = ('qkv', 'o', 'up', 'down')        # each layer's; plus 'head'


class Kepler:
    def __init__(self, cfg=None, seed=0):
        self.cfg = dict(DEFAULT, **(cfg or {}))
        c = self.cfg
        if c['dim'] % c['heads']:
            raise ValueError('dim (%d) has to split evenly into heads (%d)' % (c['dim'], c['heads']))
        r = np.random.default_rng(seed)
        d, f, v = c['dim'], c['ff'], c['vocab']
        out_std = 0.5 / np.sqrt(d * 2 * c['layers'])      # the layers that add back into the stream start small
        p = {'tok': r.normal(0, 0.5, (v, d)), 'pos': r.normal(0, 0.1, (c['ctx'], d)), 'norm': np.ones(d), 'head': r.normal(0, 1 / np.sqrt(d), (d, v))}
        for i in range(c['layers']):
            p['%d.n1' % i] = np.ones(d)
            p['%d.qkv' % i] = r.normal(0, 1 / np.sqrt(d), (d, 3 * d))
            p['%d.o' % i] = r.normal(0, out_std, (d, d))
            p['%d.n2' % i] = np.ones(d)
            p['%d.up' % i] = r.normal(0, np.sqrt(2 / d), (d, f))
            p['%d.down' % i] = r.normal(0, out_std, (f, d))
        self.p = {k: v.astype(np.float32) for k, v in p.items()}
        self.q = {}          # weights already in int8 (from an export): name -> (int8 matrix, scale per column)
        self.adapter = None  # a small add-on learned on Hyperion for one person's data: {'A': dim x r, 'B': r x vocab}

    def _mm(self, eng, x, name):
        if name in self.q:
            return eng.mm_q(x, *self.q[name])
        return eng.mm(x, self.p[name])

    def count(self):
        return sum(v.size for v in self.p.values())

    # ── forwards ─────────────────────────────────────────────────────────────────────────────────────
    def forward(self, eng, ids, keep=False):
        """ids (B x T) -> scores for the next letter (B x T x vocab). keep=True keeps what backward needs."""
        c, p = self.cfg, self.p
        B, T = ids.shape
        d, H = c['dim'], c['heads']
        dh = d // H
        cache = {'ids': ids}
        x = p['tok'][ids] + p['pos'][:T]
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), 1)     # a letter only sees the ones before it
        for i in range(c['layers']):
            h, r1 = rmsnorm(x, p['%d.n1' % i])
            qkv = self._mm(eng, h.reshape(B * T, d), '%d.qkv' % i).reshape(B, T, 3, H, dh)
            q, k, v = (qkv[:, :, j].transpose(0, 2, 1, 3) for j in range(3))     # B x H x T x dh each
            s = eng.mm(q, k.transpose(0, 1, 3, 2)) / np.sqrt(dh) + mask
            a = softmax(s)
            o = eng.mm(a, v).transpose(0, 2, 1, 3).reshape(B * T, d)
            x2 = x + self._mm(eng, o, '%d.o' % i).reshape(B, T, d)
            h2, r2 = rmsnorm(x2, p['%d.n2' % i])
            u = self._mm(eng, h2.reshape(B * T, d), '%d.up' % i)
            g = np.maximum(u, 0)
            x3 = x2 + self._mm(eng, g, '%d.down' % i).reshape(B, T, d)
            if keep:
                cache[i] = (x, h, r1, q, k, v, a, o, x2, h2, r2, u, g)
            x = x3
        hf, rf = rmsnorm(x, p['norm'])
        logits = self._mm(eng, hf.reshape(B * T, d), 'head').reshape(B, T, -1)
        if self.adapter is not None:
            logits = logits + adapt(eng, self.adapter, hf.reshape(B * T, d)).reshape(B, T, -1)
        if keep:
            cache['final'] = (x, hf, rf)
        return (logits, cache) if keep else logits

    def loss(self, eng, ids, targets, mask):
        """The average surprise at each answer letter (cross-entropy), and the gradient of every weight."""
        logits, cache = self.forward(eng, ids, keep=True)
        B, T, V = logits.shape
        prob = softmax(logits)
        n = max(1.0, float(mask.sum()))
        picked = np.take_along_axis(prob, targets[..., None], -1)[..., 0]
        loss = float(-(np.log(picked + 1e-9) * mask).sum() / n)
        dlogits = prob
        np.put_along_axis(dlogits, targets[..., None], np.take_along_axis(dlogits, targets[..., None], -1) - 1, -1)
        dlogits = dlogits * (mask / n)[..., None]
        return loss, self.backward(eng, cache, dlogits)

    # ── backwards ────────────────────────────────────────────────────────────────────────────────────
    def backward(self, eng, cache, dlogits):
        c, p = self.cfg, self.p
        B, T, V = dlogits.shape
        d, H = c['dim'], c['heads']
        dh = d // H
        gr = {k: np.zeros_like(v) for k, v in p.items()}
        x, hf, rf = cache['final']
        dl = dlogits.reshape(B * T, V)
        gr['head'] = eng.mm(hf.reshape(B * T, d).T, dl, grad=True)
        dhf = eng.mm(dl, p['head'].T, grad=True).reshape(B, T, d)
        dx, gr['norm'] = rmsnorm_back(dhf, x, p['norm'], rf)
        for i in reversed(range(c['layers'])):
            x0, h, r1, q, k, v, a, o, x2, h2, r2, u, g = cache[i]
            # the MLP
            ddown = dx.reshape(B * T, d)
            gr['%d.down' % i] = eng.mm(g.T, ddown, grad=True)
            dg = eng.mm(ddown, p['%d.down' % i].T, grad=True)
            du = dg * (u > 0)
            gr['%d.up' % i] = eng.mm(h2.reshape(B * T, d).T, du, grad=True)
            dh2 = eng.mm(du, p['%d.up' % i].T, grad=True).reshape(B, T, d)
            dx2_n, gr['%d.n2' % i] = rmsnorm_back(dh2, x2, p['%d.n2' % i], r2)
            dx2 = dx + dx2_n
            # attention
            do_ = dx2.reshape(B * T, d)
            gr['%d.o' % i] = eng.mm(o.T, do_, grad=True)
            do = eng.mm(do_, p['%d.o' % i].T, grad=True).reshape(B, T, H, dh).transpose(0, 2, 1, 3)
            da = eng.mm(do, v.transpose(0, 1, 3, 2), grad=True)
            dv = eng.mm(a.transpose(0, 1, 3, 2), do, grad=True)
            ds = a * (da - (da * a).sum(-1, keepdims=True)) / np.sqrt(dh)
            dq = eng.mm(ds, k, grad=True)
            dk = eng.mm(ds.transpose(0, 1, 3, 2), q, grad=True)
            dqkv = np.stack([dq, dk, dv], axis=2).transpose(0, 3, 2, 1, 4).reshape(B * T, 3 * d)
            gr['%d.qkv' % i] = eng.mm(h.reshape(B * T, d).T, dqkv, grad=True)
            dh1 = eng.mm(dqkv, p['%d.qkv' % i].T, grad=True).reshape(B, T, d)
            dx1_n, gr['%d.n1' % i] = rmsnorm_back(dh1, x0, p['%d.n1' % i], r1)
            dx = dx2 + dx1_n
        ids = cache['ids']
        np.add.at(gr['tok'], ids, dx)
        gr['pos'][:T] = dx.sum(0)
        return gr

    # ── answering ────────────────────────────────────────────────────────────────────────────────────
    def features(self, eng, ids):
        """The last hidden state at every letter (B x T x dim), and the scores from it (B x T x vocab):
        what a specialization on Hyperion learns from, worked out once."""
        logits, cache = self.forward(eng, ids, keep=True)
        return cache['final'][1], logits

    def answer(self, eng, questions, most=12, temp=0.0, rng=None):
        """Answers to a list of questions: the likeliest letter each time (temp=0), or picked at random in
        proportion (temp > 0, for more than one try)."""
        from .tasks import encode, decode, END, PAD, SEP
        ctx = self.cfg['ctx']
        rng = rng or np.random.default_rng()
        rows = [encode(q)[-(ctx - most - 1):] + [SEP] for q in questions]
        out = [[] for _ in rows]
        done = [False] * len(rows)
        for _ in range(most):
            T = max(len(r) for r in rows)
            ids = np.full((len(rows), T), PAD, dtype=np.int64)
            for j, r in enumerate(rows):
                ids[j, :len(r)] = r
            logits = self.forward(eng, ids)
            for j, r in enumerate(rows):
                if done[j]:
                    continue
                row = logits[j, len(r) - 1]
                if temp > 0:
                    pr = np.exp((row - row.max()) / temp)
                    nxt = int(rng.choice(len(row), p=pr / pr.sum()))
                else:
                    nxt = int(np.argmax(row))
                if nxt == END or len(r) >= ctx:
                    done[j] = True
                    continue
                r.append(nxt)
                out[j].append(nxt)
            if all(done):
                break
        return [decode(o) for o in out]

    # ── keeping it ───────────────────────────────────────────────────────────────────────────────────
    def save(self, path, extra=None):
        np.savez(path, __cfg__=json.dumps(self.cfg), __extra__=json.dumps(extra or {}), **self.p)

    @classmethod
    def load(cls, path):
        """A model saved here (float weights), or exported by hyperion-model-training (int8 weights with a
        scale per column: name and name.s), which then runs on Hyperion exactly as it was trained."""
        z = np.load(path, allow_pickle=False)
        m = cls(json.loads(str(z['__cfg__'])))
        for k in m.p:
            w = z[k]
            if w.dtype == np.int8 and k + '.s' in z.files:
                m.q[k] = (w, z[k + '.s'].astype(np.float32))
                m.p[k] = (w.astype(np.float32) * z[k + '.s']).astype(np.float32)
            else:
                m.p[k] = w.astype(np.float32)
        return m, json.loads(str(z['__extra__'])) if '__extra__' in z.files else {}


# ── the add-on learned on Hyperion ──────────────────────────────────────────────────────────────────

def adapt(eng, ad, h, keep=False):
    """The add-on's scores: relu(h A) B. Small (rank r), so it trains on the Arty in minutes, on top of
    a model that stays exactly as it was trained."""
    pre = eng.mm(h, ad['A'])
    mid = np.maximum(pre, 0)
    out = eng.mm(mid, ad['B'])
    return (out, pre, mid) if keep else out


def new_adapter(dim, vocab, r=16, seed=0):
    g = np.random.default_rng(seed)
    return {'A': g.normal(0, 1 / np.sqrt(dim), (dim, r)).astype(np.float32), 'B': np.zeros((r, vocab), np.float32)}


# ── the pieces that stay on the computer ────────────────────────────────────────────────────────────

def softmax(s):
    s = s - s.max(-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(-1, keepdims=True)


def rmsnorm(x, g, eps=1e-5):
    r = np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return x / r * g, r


def rmsnorm_back(dy, x, g, r):
    d = x.shape[-1]
    dg = (dy * x / r).reshape(-1, d).sum(0)
    gy = dy * g
    dx = gy / r - x * (gy * x).sum(-1, keepdims=True) / (d * r ** 3)
    return dx, dg


class AdamW:
    """The optimizer, on the computer, in ordinary numbers (Hyperion's job is the multiplies)."""

    def __init__(self, params, lr=3e-3, betas=(0.9, 0.98), wd=0.01, clip=1.0):
        self.lr, self.b1, self.b2, self.wd, self.clip = lr, betas[0], betas[1], wd, clip
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads, lr=None):
        lr = self.lr if lr is None else lr
        norm = float(np.sqrt(sum(float((g * g).sum()) for g in grads.values())))
        k = min(1.0, self.clip / (norm + 1e-6))
        self.t += 1
        for name, g in grads.items():
            g = g * k
            self.m[name] = self.b1 * self.m[name] + (1 - self.b1) * g
            self.v[name] = self.b2 * self.v[name] + (1 - self.b2) * g * g
            mh = self.m[name] / (1 - self.b1 ** self.t)
            vh = self.v[name] / (1 - self.b2 ** self.t)
            decay = self.wd if params[name].ndim == 2 and name not in ('tok', 'pos') else 0.0
            params[name] -= (lr * (mh / (np.sqrt(vh) + 1e-8) + decay * params[name])).astype(np.float32)
        return norm

    def state(self):
        return {'t': self.t, **{'m.' + k: v for k, v in self.m.items()}, **{'v.' + k: v for k, v in self.v.items()}}

    def load_state(self, z):
        self.t = int(z['t'])
        for k in self.m:
            self.m[k], self.v[k] = z['m.' + k].astype(np.float32), z['v.' + k].astype(np.float32)
