# Kepler: the exact specification

## The model

A decoder-only transformer over letters (like GPT-2, smaller), written by hand in numpy so every matrix
multiply, forwards and backwards, can go to Hyperion:

    letters → embedding + learned position → [RMSNorm → attention → + ; RMSNorm → MLP (ReLU) → +] × layers
            → RMSNorm → scores for the next letter

| Size | `configs/` | Width | Heads | Layers | MLP | Context | Weights | Where it's trained |
|---|---|---|---|---|---|---|---|---|
| tiny | `tiny.json` | 64 | 2 | 2 | 128 | 288 | 96,960 | here (tests, trying things) |
| small | `small.json` | 128 | 4 | 4 | 512 | 288 | 849,792 | here, slowly |
| **base** | `base.json` | 384 | 6 | 8 | 1,536 | 288 | **14,348,928** | a GPU (RunPod), with `hyperion-model-training` |

- Letters: 99 (`\0` padding, `\x01` between question and program, `\x02` the end, newline, and printable ASCII).
- No biases; causal attention; the output layer isn't tied to the embedding.
- Every size is a multiple of 16, so the matrices fill Hyperion's 16 × 16 tiles exactly.

## What it reads and writes

    [the table's name and columns, if there is one]\n[the question] \x01 [the program] \x02

e.g. `sales: date, region, product, units, amount\nTotal amount by region?\x01sum(amount) by region\x02`.
Only the program part is trained on (the loss is masked elsewhere). The table's rows never go in: only its
name and column names, so the same program works on 10 rows or 10 million.

## Asking (`kepler/solve.py`)

Up to 4 tries: the first greedy, the others sampled (temperature 0.6), up to 160 letters each. The first
program that `calc.check` accepts and that runs on the table is the answer; if none does, it says it
couldn't, with the reason. Answers come from `calc.run`, never from the model.

## The calculator (`kepler/calc.py`)

- Arithmetic in Python's `Decimal` (34 significant digits); `round` rounds half up (money's way).
- Aggregates over a column: `sum mean count max min median`, with `| col=value, col>number, ...` filters
  (`= != > < >= <=`; text is compared lower-case), `by col` (one answer per value), `top N`, `per month|year`.
- Tables: numbers as float64 (numpy, so millions of rows are quick), text lower-cased; a `date` column
  (YYYY-MM-DD) gives `month` and `year`. CSVs through pandas if it's there, else Python's csv.

## Training the base (on a GPU)

`hyperion-model-training/kepler/train_torch.py` mirrors this model exactly in PyTorch, with
**quantisation-aware training**: every matrix the model multiplies is rounded to int8 the way Hyperion does
(per-row scales for what comes in, per-column scales for the weights) on the forward pass, with straight-
through gradients, so the weights it ends with are the ones the chip will use.

| | |
|---|---|
| Practice questions | made fresh every step: money (10 kinds), tables (11 kinds, made-up tables with their own column names), company books (9 kinds) |
| Optimiser | AdamW, betas 0.9 / 0.98, weight decay 0.01, gradient clip 1.0 |
| Learning rate | 3e-4 peak, 500 warm-up steps, cosine down to 10% |
| Batch | 128 sequences of up to 288 letters |
| Steps | 30,000 |
| GPU | one RTX 4090 (24 GB): about 2-3 hours, about $1-3 on RunPod |
| Out | `kepler.hyp.npz`: int8 weights (`name`) with a float32 scale per column (`name.s`), float32 for the norms and embeddings, `__cfg__` and `__extra__` JSON |

`Kepler.load` reads that file and multiplies with the int8 weights as they are (`Engine.mm_q`).

## Specialising on Hyperion (`specialize.py`)

1. Make 400 practice questions from your table (its own column names and values), all of which run on it.
2. Work out Kepler's part once: the final hidden state and the scores at every letter of every program
   (with Hyperion's exact maths on the computer: the same numbers the board would give, far quicker).
3. Train the add-on, relu(h·A)·B added to Kepler's scores: A is 384 × 16, B is 16 × 99 for the base
   (7,728 weights). 300 steps of AdamW (learning rate 3e-3), batch 64, every multiply on Hyperion
   (`--backend board`). About 1.5 million multiply-adds a step: a few minutes on the Arty plus the USB link.

Kepler itself never changes, and only the add-on is saved (`runs/kepler/NAME-addon.npz`).

## The quant (`kepler/market.py`, `kepler/trader.py`, `trade.py`)

**What it reads each day** (16 numbers, from that day's close and earlier only; 200 days of history first;
each clipped to ±4). "Normal movement" is the 20-day volatility of daily log returns (v20).

| # | Number | # | Number |
|---|---|---|---|
| 0 | the day's log return / v20 | 8 | ln(v20·√252 / 0.2) |
| 1 | 5-day log return / (v20·√5) | 9 | ln(v20 / 100-day volatility) |
| 2 | 20-day log return / (v20·√20) | 10 | ln(close / 200-day highest close) / (v20·√60) |
| 3 | 60-day log return / (v20·√60) | 11 | 14-day RSI as (up − down) / (up + down), −1 to 1 |
| 4 | log return from 200 to 20 days ago / (v20·√180) | 12 | place in the 20-day range of closes, −1 to 1 |
| 5 | ln(close / 20-day average) / (v20·√10) | 13 | ln(volume / 20-day average volume) (0 without volume) |
| 6 | ln(close / 50-day average) / (v20·√25) | 14 | ln(max(high, close) / min(low, close)) / v20 − 1.5 (0 without high and low) |
| 7 | ln(close / 200-day average) / (v20·√100) | 15 | 1 |

**The network:** 16 → 32 (ReLU) → [32 + the 16] → one score per choice: 16·32 + 48·3 = **656 weights**
(the choices out, half, all in), or 16·32 + 48·5 = 752 with `--short` (all short, half short, out, half,
all in). It starts with the all-in score's weight on the constant 1 at 0.4, so it starts out mostly holding.
On Hyperion: two multiplies for any number of days and markets at once (int8, per-row and per-column scales).

**Deciding:** it holds the choice with the best score, but only moves off what it holds when the new score is
more than 0.1 higher. It decides at a day's close and holds until the next close.

**Money:** each trade costs 0.05% of what's traded. A day's return is held × the market's return, less 0.05% ×
how much the holding changed. Score = 252 × the mean of ln(1 + daily return), less 0.15 × the worst drop
(peak to trough).

**Learning** (evolution strategies, forward passes only): pairs of random nudges, ranked, Adam (β 0.9,
0.999). While learning it holds the smooth mixture softmax(scores / 0.5) · choices, so every nudge changes
the result a little; it's judged and saved by the real decisions (best score, with the 0.1 rule).

| | The base (`trade.py base`) | Specialising (`trade.py learn`) |
|---|---|---|
| Markets | 240 made-up ones, 500 traded days each (+200 warm-up); 48 others to check on | yours: first 60% to learn, next 20% to choose, last 20% to test once |
| Each generation | 24 markets; 12 pairs; σ 0.04; learning rate 0.01 | 16 stretches of up to 250 days (4 with `--backend board`); 8 pairs; σ 0.03; learning rate 0.005; less 2.0 × mean((w − base)²) |
| Generations | 300; checked every 10, the best saved | 150; checked every 5 on the choosing days, the best kept |
| Measured | 47 s on an ordinary CPU; on the 48 check markets **+11.2% a year, worst drop 14%** (buying and holding: +8.3%, 26%). 57 G multiply-adds (about 42 h on the Arty, so it's done with Hyperion's maths on the computer) | the example: 5 s; 6.3 G multiply-adds with 16 stretches (about 4.6 h on the Arty; a bit over an hour with the board's 4) |

**Made-up markets:** five moods, each with a drift a year, a volatility a year and how long it tends to last:
calm (+8%, 12%, 250 days), rising (+30%, 16%, 120), choppy (0%, 20%, 90, pulled 4% a day back to where it
started), falling (−30%, 30%, 80), crashing (−180%, 65%, 15). Moods change at random to likely next ones.
Volatility clusters (0.94 of yesterday's level plus 0.06 of today's surprise), and moves are fat-tailed
(Student's t, 5 degrees of freedom). The base learns how these moods look. Real markets have no such tidy
moods, which is why only the specialised test on your own unseen days counts.

**The pretend account** (`trade.py paper`): Python's exact decimals. Prices to 4 places, money to the cent
(rounded half up). Whole shares (`--fractional`: to 0.0001), never spending more than the cash. A fee of 0.05%
of each trade, and one trade a day at most, at that day's close. Saved in `runs/kepler/paper-NAME.json`
(every trade).

## Files (never committed)

- `runs/kepler/best.npz`, `last.npz` (+ optimiser state): float32 weights, `__cfg__`, `__extra__`
- `runs/kepler/kepler.hyp.npz`: from `hyperion-model-training` (copy it to `best.npz`)
- `runs/kepler/NAME-addon.npz`: `A`, `B`
- `runs/kepler/trader-base.npz` (and `-short`), `trader-NAME.npz`: `w1`, `w2`, `choices`, `__extra__` (the test's
  results); `trader-base-last.npz`: the learning state, for `--resume`
- `runs/kepler/NAME-test.csv`, `paper-NAME.json`
