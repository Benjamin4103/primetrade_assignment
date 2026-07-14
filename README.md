# Trader Performance vs Bitcoin Market Sentiment

Assignment submission for the Primetrade.ai Data Science hiring process.

## Objective

Explore the relationship between trader performance on Hyperliquid and Bitcoin market
sentiment (Fear/Greed Index), uncover hidden patterns, and derive insights that can
inform a smarter trading strategy.

## Datasets

| Dataset | Description |
|---|---|
| `data/historical_trader_data.csv` | ~211k Hyperliquid trade records: account, coin, execution price, size (tokens/USD), side, timestamp, closed PnL, fee, etc. |
| `data/fear_greed_index.csv` | Daily Bitcoin Fear/Greed classification from 2018 to 2025 (Extreme Fear → Extreme Greed). |

The two are joined on **trade date** (trade timestamps converted from IST to a
calendar date, matched against the daily sentiment reading). 211,218 of 211,224
trade rows (99.997%) successfully matched to a sentiment day.

## Repo Structure

```
primetrade-assignment/
├── README.md
├── requirements.txt
├── build_notebook.py         # script used to generate the notebook programmatically
├── data/
│   ├── historical_trader_data.csv
│   └── fear_greed_index.csv
├── notebooks/
│   └── analysis.ipynb        # full EDA + analysis + charts + insights (executed)
├── src/
│   ├── data_prep.py          # loading, cleaning, merging
│   ├── analysis.py           # aggregation & metrics functions
│   └── visualize.py          # chart generation (saved to outputs/charts)
└── outputs/
    └── charts/                # PNG charts referenced in the notebook/README
```

## How to Run

```bash
pip install -r requirements.txt
python src/data_prep.py     # sanity-check merge
python src/analysis.py      # print aggregated tables
python src/visualize.py     # regenerate charts into outputs/charts
jupyter notebook notebooks/analysis.ipynb   # full walkthrough
```

## Approach

1. **Clean & merge**: parsed trade timestamps, coerced numeric columns, joined trades
   to daily sentiment classification.
2. **Segment performance by sentiment**: win rate, average/median closed PnL, trade
   volume, and average trade size across the 5 sentiment levels (and a simplified
   Fear/Neutral/Greed bucket view).
3. **Coin-level breakdown**: identified which coins contribute most PnL within each
   sentiment regime.
4. **Regime-change effect**: compared performance on days where sentiment *flipped*
   from the prior day vs days where it stayed the same.
5. **Account concentration check**: confirmed how many unique accounts/traders are
   represented, since this affects how generalizable the findings are.

## Key Findings

| Sentiment | Trades | Win Rate | Avg PnL/Trade | Avg Trade Size (USD) |
|---|---|---|---|---|
| Extreme Greed | 20,853 | **89.17%** | **$130.21** | $2,779.56 |
| Fear | 29,808 | 87.29% | $112.63 | **$8,041.14** |
| Greed | 25,176 | 76.89% | $85.40 | $5,438.67 |
| Neutral | 18,159 | 82.39% | $71.20 | $5,556.44 |
| Extreme Fear | 10,406 | 76.22% | $71.03 | $5,467.57 |

1. **Extreme Greed is the strongest performance regime** — both win rate (~89%) and
   average PnL per trade (~$130) peak here, consistent with momentum being easier to
   ride profitably in strongly bullish conditions.
2. **Regular Fear days see the largest position sizing** — average trade size and
   total volume are highest here, even though win rate (~87%) sits just below Extreme
   Greed. This is consistent with traders sizing up conviction dip-buys.
3. **Extreme Fear and Neutral are the weakest regimes**, both in win rate (76–82%)
   and average PnL (~$71/trade). Downside sentiment extremes appear harder to trade
   profitably than upside extremes, at least for this trader panel.
4. **Sentiment-flip days underperform stable-sentiment days**: win rate drops from
   ~84.3% (sentiment unchanged from prior day) to ~79.3% (sentiment changed), and
   average PnL drops by roughly 30% around transitions.
5. **Results are concentrated**: only 32 unique accounts are in the dataset, and a
   handful of coins (HYPE, @107, SOL, ETH, BTC) drive nearly all PnL — so these
   patterns reflect a specific active-trader panel rather than the broader market.

Full breakdowns, all 4 charts, and coin-level tables are in
[`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

## Strategy Implications

- Treat **Extreme Greed** as the highest-confidence regime for momentum/trend-following entries.
- Apply tighter entry filters or reduced size during **Extreme Fear / Neutral** regimes, where historical win rate and PnL/trade are weakest.
- Avoid over-committing size immediately at a **sentiment transition**; consider waiting for one day of sentiment confirmation before scaling in.
- Validate these patterns on a broader/more representative trader sample before using them in a live strategy, given the concentration in ~32 accounts and a handful of coins.

## Author

Nirmit ([@Benjamin4103](https://github.com/Benjamin4103))
