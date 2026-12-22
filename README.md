# Does Fading the Run Work? Reverse Momentum on Kalshi NBA Markets

Code for an undergraduate independent project. It tests whether betting against
sudden price jumps in live NBA games makes money on Kalshi, using 36 million
trades from 1,490 games (April 2025 to November 2026).

**Result: it does not.** After a jump, prices keep drifting slightly the same way
instead of bouncing back. The basic version loses about 4¢ per $1 contract on both
training and testing games. The full write-up is
[nba_reverse_momentum.pdf](nba_rm_paper/nba_reverse_momentum.pdf).

## Files

| File | What it does |
|---|---|
| `kalshi_api.py` | Connects to Kalshi (signed requests, live price feed) |
| `nba_rm_data.py` | Downloads games, 1-minute prices and every trade |
| `nba_rm_strategy.py` | The trading rule and its settings |
| `nba_rm_backtest.py` | Replays past games and searches the 3,360 settings |
| `nba_rm_report.py` | Computes the paper's numbers and charts |
| `nba_rm_paper.py` | Builds the PDF |
| `nba_rm_live.py` | Live bot; paper trading (no real orders) by default |
| `nba_rm_paper/` | The PDF, charts and `results.json` |

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                    # then add your own Kalshi API key

python nba_rm_data.py all               # download the data (several GB, slow)
python nba_rm_backtest.py prep
python nba_rm_backtest.py replay 30     # check the bot and the backtest agree
python nba_rm_backtest.py search train  # 3,360 settings, about 30 min each
python nba_rm_backtest.py search test
python nba_rm_report.py
python nba_rm_paper.py
```

The downloaded data is not included because of its size. `nba_rm_paper.py` can
rebuild the PDF from the included `results.json` without it. Downloading again
later adds newer games, so the numbers will shift slightly from the paper.

Paper trading during live games:

```bash
python nba_rm_live.py --contracts 10
```

This is a class project, not investment advice. The strategy loses money.
