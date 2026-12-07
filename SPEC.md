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

## Files (never committed)

- `runs/kepler/best.npz`, `last.npz` (+ optimiser state): float32 weights, `__cfg__`, `__extra__`
- `runs/kepler/kepler.hyp.npz`: from `hyperion-model-training` (copy it to `best.npz`)
- `runs/kepler/NAME-addon.npz`: `A`, `B`
