# Kepler

Kepler is Hyperion's model for **numbers**: a small transformer (the same kind of model as GPT-2, much
smaller) that learns to add, subtract, multiply, compare, sort, find the biggest, the mean and the sum,
count, and solve `x + 4 = 9`.

It's written to **train on Hyperion**. Every matrix multiply, forwards and backwards, goes to Hyperion
as int8 (whole numbers from −128 to 127), and comes back as Hyperion's 32-bit sums. Everything else
(looking up letters, softmax, the optimizer) stays on the computer.

```
12+7:19|        sort 3 1 2:1 2 3|        x+4=9, x:5|        is 7>3:yes|        mean 2 4 6:4|
```

## Where the multiplies happen

| `--backend` | What does the multiplies | Speed |
|---|---|---|
| `numpy` (the default) | Hyperion's maths on this computer: int8 in, int32 out, **exactly** what the chip gives | fast |
| `fake` | the real command stream, answered by the pretend board in `hyperion-hardware/host` | slow |
| `board` | the real Arty A7-100T, over USB | the USB link is the slow part |
| `float` | no Hyperion: ordinary float maths, to compare against | fast |

`numpy`, `fake` and `board` give the same numbers bit for bit (the tests check it), so a run can start
on one and carry on on another with `--resume`.

At the end of every run it says how long the same multiplies would take on the Arty. Most of that is
the USB link (about 200 KB a second): 600 steps of the small model is about a day on the Arty. So the
way to go is: train with `numpy` (the same maths), check a few steps with `fake`, then on the board.

## Step by step

You need Python 3.9 or newer, and numpy.

1. **Get it.** In Terminal (Mac) or PowerShell (Windows):
   ```
   git clone https://github.com/dpatel7-dev/Kepler
   cd Kepler
   ```
2. **Get numpy**, once:
   ```
   python3 -m pip install numpy
   ```
   (On Windows, type `py` instead of `python3`, here and below.)
3. **Check it works.** This runs the tests (a minute or so):
   ```
   python3 -m unittest discover -s tests -v
   ```
   Every line should end in `ok`. The one that says `skipped` is the pretend board: step 6 turns it on.
4. **Train it**, with Hyperion's maths on this computer:
   ```
   python3 train.py
   ```
   Every 100 steps it prints how it's going: the loss (lower is better), how many problems out of
   100 it got right, and two examples. It starts with one-digit numbers and moves to two digits, then
   three, when it gets 90% right (and keeps the one that passed, as `passed-level-1.npz`). One-digit
   adding takes it about 200 steps; two-digit adding about 1,500. It saves to `runs/kepler/` as it goes.
   Stop it any time with
   Ctrl+C, and carry on later with:
   ```
   python3 train.py --resume
   ```
5. **Ask it things:**
   ```
   python3 ask.py "12+7" "max 3 9 4" "x+4=9, x"
   python3 ask.py --check 100
   ```
   `--check` tries 100 new problems of every kind, at every level, and says how many it got right.
6. **The pretend board.** Put `hyperion-hardware` next to this folder (so `Kepler` and
   `hyperion-hardware` are side by side):
   ```
   cd ..
   git clone https://github.com/dpatel7-dev/hyperion-hardware
   cd Kepler
   python3 train.py --backend fake --steps 20 --every 10 --out runs/fake
   ```
7. **The real board.** Load Hyperion's bitstream onto the Arty (see `hyperion-hardware/docs/BOARDS.md`),
   plug it in, then:
   ```
   python3 ask.py --backend board "12+7"
   python3 train.py --backend board --resume
   ```
   On Windows the host program needs pyserial once: `py -m pip install pyserial`.

## Options

`python3 train.py --help` lists them all. The useful ones:

- `--tasks add,sub`: only some kinds of problem (`add, biggest, compare, count, mean, mul, solve, sort, sub, total`)
- `--level 2`: two-digit numbers from the start (`auto`, the default, moves up by itself)
- `--config configs/tiny.json`: a smaller Kepler (quicker on the board)
- `--steps 3000 --batch 32 --lr 0.003`: how long, how many problems at a time, how big the steps are

## The files

- `hyperion_engine.py`: where the multiplies go (the same file is in Hermes and Orion)
- `kepler/model.py`: the transformer, forwards and backwards, by hand
- `kepler/tasks.py`: the problems, made up fresh every time
- `train.py`, `ask.py`: training it, and asking it
- `configs/`: sizes. Every size is a multiple of 16, so the matrices fill Hyperion's 16 × 16 tiles
- `tests/`: the checks (`.github/workflows/tests.yml` runs them on GitHub after every push)
