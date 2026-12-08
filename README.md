# Kepler

Kepler is Hyperion's numbers model, and it has two halves:

- **The calculator half** answers money questions, questions about a table of yours (a CSV) and questions
  about a company's books, exactly. It's a small transformer (the same kind of model as GPT-2, much
  smaller), and it answers by **writing a short program**, which a calculator then runs exactly.
- **The quant half** makes decisions from numbers that change over time. You train it on one market of
  your own (its daily prices), and it becomes a **trading bot** for that market. Every day after the close,
  it says how much to hold (nothing, half or all in) and why. It's honest about whether that would have
  beaten simply buying and holding. See [Kepler the quant](#kepler-the-quant-a-trading-bot-you-train).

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

## The calculator half: its jobs

| Job | Questions like |
|---|---|
| `money` | tips and splits, discounts and tax, interest (simple and compound), loan payments, take-home pay, percent change, unit prices, budgets, currency |
| `tables` | totals, averages, counts, biggest and smallest, by a column, top 3, per month, share of the total, with conditions (`region=west, amount>500`) |
| `company` | profit, margin, growth year on year, average monthly cost, runway, revenue by team, the costliest team, monthly revenue, a team's spend in a month |

## Step by step: the calculator half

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

## Kepler the quant: a trading bot you train

Every day, at the close, Kepler reads 16 numbers about the market. They cover how it moved over the last
day, week, month, quarter and year, where it is against its 20, 50 and 200-day averages, how wild it is,
how far below its high it is, and so on. From those it chooses what to hold until the next close: **out**,
**half in** or **all in** (with `--short`, it can also bet half or all on a fall). It only changes what it
holds when it's clearly sure, so it doesn't trade back and forth every day.

It learns in two steps, like every Hyperion model:

1. **The base** learns on thousands of **made-up markets** that change their mood now and then: calm,
   rising, choppy, falling, crashing. It learns what each mood looks like from the inside, and when it pays
   to step aside. This takes about a minute on any computer.
2. **Specialising** teaches it your market. It learns from the first 60% of your prices, chooses its best
   version on the next 20%, and is then **tested once on the last 20%, days it never learned from**. That
   last part is the only number worth believing, so it says plainly whether Kepler beat buying and holding
   there. Every multiply can happen on the Arty (`--backend board`).

**Be careful with it.** It's not financial advice, and it only trades pretend money. Real markets are much
harder than made-up ones. Most strategies that look good on past prices don't beat buying and holding on
future ones, especially after costs. That's why the test only counts unseen days, and why there's a
pretend-money account to watch it for a few months before you'd trust it with anything.

### Step by step

1. **Make the base** (once, about a minute):
   ```
   python3 trade.py base
   ```
   It prints how it's doing on 48 made-up markets it doesn't learn from, against buying and holding.
2. **Get your market's prices** as a CSV: a date column and a close column, one row a day. Open, high,
   low and volume are used if they're there. Most sites that show a stock's or a fund's history let you
   download exactly this (look for "historical data" and "download"); "Adj Close" is used if it's there.
   Get as many years as you can: at least 3. `examples/prices.csv` is a **made-up** market, to try it on.
3. **Specialise on it:**
   ```
   python3 trade.py learn examples/prices.csv
   python3 trade.py learn examples/prices.csv --backend board      (every multiply on the Arty: a bit over an hour)
   ```
   At the end you get the test, on days it never learned from:
   ```
                          Kepler   buy and hold
     total                +28.0%         +41.1%
     a year               +27.0%         +39.6%
     worst drop           -17.3%         -14.3%
     Sharpe                 1.54           1.88
     trades                   21              1
     in the market           73%           100%
   On those days it did WORSE than buying and holding. Don't use it on this market: what it learned didn't
   carry over to new days.
   ```
   (That's a real run on the example, and an honest answer. On another market, or with more years, it can
   come out the other way.)
4. **Ask what it would do now:**
   ```
   python3 trade.py today examples/prices.csv
   ```
   ```
   prices, after the close on 2025-10-01 (248.16): Kepler would be ALL IN.
     It has been all in since 2025-09-12.
     What pushed it that way, more than towards out (in cash):
       how wild it is               -0.26
       against the 50-day average   +2.10
       against the 20-day average   +1.26
   ```
   With `--json` it prints the same as JSON, for another program (like Sentinel) to read.
5. **Paper trade it.** This is a pretend account that follows Kepler, with exact money (whole shares, a
   0.05% fee on each trade, to the cent):
   ```
   python3 trade.py paper examples/prices.csv --cash 10000
   ```
   Each day, add the new day's prices to the CSV and run it again. It trades that day and shows the
   account against buying and holding since it started.
6. **Try it on a market it never saw:** `python3 trade.py test other.csv --model runs/kepler/trader-prices.npz`.
   `python3 trade.py test` also writes the test day by day (`runs/kepler/NAME-test.csv`), so you can ask
   the calculator half about it: `python3 ask.py --csv runs/kepler/NAME-test.csv "What was the max kepler?"`.
7. **Several markets, one account** (new in Kepler-Nyx). Give it two or more price CSVs:
   ```
   python3 trade.py portfolio fund1.csv fund2.csv fund3.csv
   ```
   ```
   3 markets, one account, 599 days (2020-10-09 to 2023-01-25), with trader-base.npz:
     Kepler                              +4.6% a year, worst drop 10%
     the same, evenly, bought and held:  +4.6% a year, worst drop 10%
     Now (after the last close):
       fund1                     34% of the account, holding all in
       fund2                     34% of the account, holding all in
       fund3                     32% of the account, holding all in
   ```
   It only uses the days every market has. Each market gets a share of the account: calmer markets get
   more, wilder ones less (by how much they moved over the last 60 days). It only moves money between them
   when a share is more than 5% off, so it doesn't pay fees every day. Inside each share, Kepler decides
   out, half in or all in, the same as for one market. Use `--model` for a trader you specialised, and
   `--json` for another program to read.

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
- `kepler/market.py`: price histories (from a CSV, or made up) and the 16 numbers a day
- `kepler/trader.py`: the trader network, deciding, backtesting, scoring, and learning (evolution strategies)
- `trade.py`: the quant: `base`, `learn`, `test`, `today`, `paper`
- `train.py`, `ask.py`, `specialize.py`
- `examples/`: a year of sales, two years of a company's books, and a made-up market's prices, to try
- `configs/`: sizes (every size a multiple of 16, to fill Hyperion's 16 × 16 tiles)
- `SPEC.md`: the exact sizes, numbers and costs
- `hyperion_engine.py`: where the multiplies go (the same file is in Hermes, Orion and Phaethon)
