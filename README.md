# Kepler

Kepler is Hyperion's model for **numbers you can trust**: money questions, questions about a table of yours (a
CSV), and a company's books. It's a small transformer (the same kind of model as GPT-2, much smaller), and it
answers by **writing a short program**, which a calculator then runs exactly:

```
"Dinner was $84.50 plus an 18% tip, split 3 ways. How much each?"
    program: round(84.50 * (1 + 18/100) / 3, 2)
    answer:  33.24

examples/sales.csv (date, region, product, units, amount; 400 rows):  "Total amount by region?"
    program: sum(amount) by region
    answer:  east: 49550   north: 48474.5   south: 49588   west: 43832

examples/ledger.csv: "We have $853000 in the bank. At 2025's average monthly cost, how many months of runway is that?"
    program: round(853000 / (sum(amount | type=cost, year=2025) / 12), 1)
    answer:  7
```

## How Kepler is different

- **It can't slip on a digit.** Chatbots work digits out one at a time and sometimes get them wrong. Kepler
  never works out a digit itself: it writes the program, and `kepler/calc.py` runs it with exact decimal
  arithmetic (money rounds the way money should).
- **Its working is the program.** Anyone can read `sum(amount | region=west, month=2026-03)` and check it.
- **It scales to millions of rows.** The table never goes into the model, only its column names: the program
  runs over the columns, however many rows there are.
- **It says when it can't.** If none of its tries gives a program that runs, it says so instead of guessing.
- **It learns your table on your desk.** `specialize.py` teaches it your column names and values, on Hyperion,
  without changing Kepler itself (a small add-on), and your data never leaves your computer.

## Its jobs

| Job | Questions like |
|---|---|
| `money` | tips and splits, discounts and tax, interest (simple and compound), loan payments, take-home pay, percent change, unit prices, budgets, currency |
| `tables` | totals, averages, counts, biggest and smallest, by a column, top 3, per month, share of the total, with conditions (`region=west, amount>500`) |
| `company` | profit, margin, growth year on year, average monthly cost, runway, revenue by team, the costliest team, monthly revenue, a team's spend in a month |

## Step by step

You need Python 3.9 or newer, and numpy (pandas too, if you have big CSVs: it reads them faster).

1. **Get it.** In Terminal (Mac) or PowerShell (Windows):
   ```
   git clone https://github.com/dpatel7-dev/Kepler
   cd Kepler
   python3 -m pip install numpy
   ```
   (On Windows, type `py` instead of `python3`, here and below.)
2. **Check it works** (the tests, about a minute):
   ```
   python3 -m unittest discover -s tests -v
   ```
3. **Get a trained Kepler.** The good one (`configs/base.json`, 14.4 million weights) is trained on a GPU with
   `hyperion-model-training` on RunPod (about 2-3 hours on one RTX 4090; its README goes step by step). Put the
   `kepler.hyp.npz` it makes in `runs/kepler/` and call it `best.npz`.
   Or train a small one here, slowly, with Hyperion's maths on this computer:
   ```
   python3 train.py --config configs/small.json
   ```
4. **Ask it things:**
   ```
   python3 ask.py "Dinner was \$84.50 plus an 18% tip, split 3 ways. How much each?"
   python3 ask.py --csv examples/sales.csv "Total amount by region?" "Which product sold the most units?"
   python3 ask.py --csv examples/ledger.csv "What was the profit in 2026?"
   python3 ask.py --check 50
   ```
   It prints the program it wrote and the exact answer. `--check 50` asks 50 new questions of each job and
   says how many it got exactly right.
5. **Teach it your table, on Hyperion:**
   ```
   python3 specialize.py --csv examples/sales.csv --backend board
   python3 ask.py --csv examples/sales.csv --adapter runs/kepler/sales-addon.npz "Average amount in the west in March?"
   ```
   It makes practice questions from your table, works out Kepler's part once, then trains a small add-on
   (two little matrices) with every multiply on the Arty. Leave out `--backend board` to do it on this
   computer with Hyperion's exact maths.
6. **The calculator on its own.** You can run programs yourself:
   ```python
   from kepler import calc
   t = calc.Table.from_csv('examples/sales.csv')
   print(calc.show(calc.run('sum(amount | region=west) per month', t)))
   ```

## The calculator's language

```
12 * (1 - 20/100) * (1 + 6.625/100)              arithmetic, exact (+ - * / ^, brackets)
round(84.50 * 1.18 / 3, 2)                       round(x, places), ceil, floor, abs, min, max
sum(amount)                                      a column of the table, added up
mean(amount | region=west, month=2026-03)        only the rows where... (= != > < >= <=; commas mean "and")
count(amount | amount>500)                       also max, min, median
sum(amount) by region top 3                      once for each region, the biggest 3
sum(amount | type=cost) per month                once for each month (from a date column)
```

A column called `date` (YYYY-MM-DD) also gives `month` and `year` to filter and group by.

## Where the multiplies happen

| `--backend` | What does the multiplies |
|---|---|
| `numpy` (the default) | Hyperion's maths on this computer: int8 in, int32 out, **exactly** what the chip gives |
| `fake` | the real command stream, answered by the pretend board in `hyperion-hardware/host` |
| `board` | the real Arty A7-100T, over USB |
| `float` | no Hyperion: ordinary float maths, to compare against |

Training the whole model on the Arty is slow (the USB link: the small model is about a day for 600 steps), which
is why the base is trained on a GPU and only the small add-on is trained on the Arty.

## The files

- `kepler/calc.py`: the exact calculator, and tables
- `kepler/jobs.py`: the practice questions (money, tables, a company's books), made up fresh every time
- `kepler/tasks.py`: turning questions and programs into Kepler's letters (and the warm-up maths)
- `kepler/model.py`: the transformer, forwards and backwards, by hand; int8 weights; the add-on
- `kepler/solve.py`: asking (several tries, keeping the first program that runs) and specialising
- `train.py`, `ask.py`, `specialize.py`
- `examples/`: a year of sales and two years of a company's books, to try
- `configs/`: sizes (every size a multiple of 16, to fill Hyperion's 16 × 16 tiles)
- `SPEC.md`: the exact sizes, numbers and costs
- `hyperion_engine.py`: where the multiplies go (the same file is in Hermes, Orion and Phaethon)
