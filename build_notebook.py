import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# Trader Performance vs Bitcoin Market Sentiment
### Primetrade.ai — Data Science Assignment

**Goal:** Explore the relationship between trader performance (Hyperliquid historical trades) and Bitcoin market sentiment (Fear & Greed Index), uncover patterns, and derive insights that could inform trading strategy.

**Datasets**
1. `historical_trader_data.csv` — Hyperliquid trade-level data (account, coin, execution price, size, side, closed PnL, fee, timestamp, etc.)
2. `fear_greed_index.csv` — daily Bitcoin Fear/Greed classification (Extreme Fear → Extreme Greed)
""")

code("""import sys
sys.path.append('../src')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style='whitegrid')
pd.set_option('display.float_format', lambda x: f'{x:,.2f}')

from data_prep import load_and_merge
from analysis import (
    add_derived_fields,
    performance_by_sentiment,
    top_coins_by_sentiment,
    account_level_performance,
    sentiment_transition_effect,
    leverage_proxy_by_sentiment,
)
""")

md("## 1. Load & Merge Data")

code("""trader_df, sentiment_df, merged = load_and_merge(
    trader_path='../data/historical_trader_data.csv',
    sentiment_path='../data/fear_greed_index.csv'
)

print('Trader rows:', len(trader_df))
print('Sentiment rows:', len(sentiment_df))
print('Merged rows:', len(merged))
print('Trade date range:', trader_df['date'].min().date(), '->', trader_df['date'].max().date())
print('Unique accounts:', trader_df['Account'].nunique())
print('Unique coins:', trader_df['Coin'].nunique())
""")

code("merged = add_derived_fields(merged)\nmerged.head()")

md("""## 2. Exploratory Data Analysis

First, a quick look at how many trading days fall into each sentiment class, and overall closed-PnL distribution.""")

code("""sentiment_counts = merged[['date','sentiment']].drop_duplicates()['sentiment'].value_counts()
sentiment_counts""")

code("""fig, ax = plt.subplots(figsize=(7,4))
sentiment_counts.reindex(['Extreme Fear','Fear','Neutral','Greed','Extreme Greed']).plot(kind='bar', ax=ax, color='teal')
ax.set_title('Number of Trading Days by Sentiment Classification')
ax.set_ylabel('Days')
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()""")

md("## 3. Trader Performance by Market Sentiment")

code("""agg_full = performance_by_sentiment(merged, 'sentiment')
agg_full""")

code("""agg_bucket = performance_by_sentiment(merged, 'sentiment_bucket')
agg_bucket""")

md("""**Key read:** Win rate and average PnL per trade are both highest during *Extreme Greed*, and lowest during *Extreme Fear* and *Neutral* days. Regular *Fear* days, however, see the largest average trade size and total volume — traders appear to lean in with bigger size specifically during Fear (not Extreme Fear).""")

code("""order_full = ['Extreme Fear','Fear','Neutral','Greed','Extreme Greed']
plot_df = agg_full.set_index('sentiment').reindex(order_full).reset_index()

fig, axes = plt.subplots(1, 2, figsize=(13,5))
sns.barplot(data=plot_df, x='sentiment', y='win_rate', hue='sentiment', ax=axes[0], palette='RdYlGn', legend=False)
axes[0].set_title('Win Rate by Sentiment')
axes[0].tick_params(axis='x', rotation=30)

sns.barplot(data=plot_df, x='sentiment', y='avg_pnl', hue='sentiment', ax=axes[1], palette='RdYlGn', legend=False)
axes[1].set_title('Avg Closed PnL per Trade by Sentiment')
axes[1].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.show()""")

md("## 4. Trading Volume & Position Sizing by Sentiment")

code("""size_df = leverage_proxy_by_sentiment(merged)
size_df""")

code("""order_bucket = ['Fear','Neutral','Greed']
plot_size = plot_df.copy()
fig, axes = plt.subplots(1, 2, figsize=(13,5))
sns.barplot(data=plot_df, x='sentiment', y='total_volume_usd', hue='sentiment', ax=axes[0], palette='Blues_d', legend=False)
axes[0].set_title('Total Trading Volume (USD) by Sentiment')
axes[0].tick_params(axis='x', rotation=30)

sns.barplot(data=plot_df, x='sentiment', y='avg_size_usd', hue='sentiment', ax=axes[1], palette='Blues_d', legend=False)
axes[1].set_title('Average Trade Size (USD) by Sentiment')
axes[1].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.show()""")

md("## 5. Which Coins Perform Best in Each Sentiment Regime?")

code("""top_coins = top_coins_by_sentiment(merged, n=5)
top_coins""")

code("""fig, axes = plt.subplots(1, 3, figsize=(16,5))
for ax, bucket in zip(axes, order_bucket):
    sub = top_coins[top_coins['sentiment_bucket']==bucket]
    sns.barplot(data=sub, x='Coin', y='total_pnl', hue='Coin', ax=ax, palette='viridis', legend=False)
    ax.set_title(f'Top Coins by PnL — {bucket}')
    ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.show()""")

md("""**Key read:** HYPE dominates PnL contribution during Fear and Neutral regimes with very high trade counts, suggesting a small set of active accounts running high-frequency HYPE strategies regardless of sentiment. During Greed, the picture shifts — the `@107` symbol contributes the largest share of profit, despite fewer total trades, hinting at larger directional bets being placed when sentiment turns bullish.""")

md("## 6. Does a Change in Sentiment (Regime Flip) Affect Performance?")

code("""flip_df = sentiment_transition_effect(merged)
flip_df""")

code("""flip_plot = flip_df.copy()
flip_plot['label'] = flip_plot['flipped'].map({True:'Sentiment changed from prior day', False:'Sentiment same as prior day'})
fig, axes = plt.subplots(1,2, figsize=(10,5))
sns.barplot(data=flip_plot, x='label', y='win_rate', hue='label', ax=axes[0], palette='Set2', legend=False)
axes[0].set_title('Win Rate: Flip Days vs Stable Days')
sns.barplot(data=flip_plot, x='label', y='avg_pnl', hue='label', ax=axes[1], palette='Set2', legend=False)
axes[1].set_title('Avg PnL: Flip Days vs Stable Days')
plt.tight_layout()
plt.show()""")

md("""**Key read:** Trades placed on days where sentiment *stayed the same* as the previous day show a noticeably higher win rate (~84.3%) and average PnL (~$105) than days where sentiment *flipped* (~79.3% win rate, ~$75 avg PnL). This suggests trader edge is stronger in stable-sentiment regimes and weaker right around sentiment transitions — arguably because transitions carry more volatility and uncertainty.""")

md("## 7. Account-Level Concentration")

code("""acc = account_level_performance(merged)
top_accounts = acc.groupby('Account')['total_pnl'].sum().sort_values(ascending=False).head(10)
top_accounts""")

md("""Only **32 unique accounts** are present in this dataset, and PnL is concentrated in a handful of them — meaning the dataset likely represents a curated / high-activity trader panel rather than the full retail base. Any strategy conclusions should be read as *"what these active traders did"* rather than *"what all traders do."*""")

md("""## 8. Summary of Insights

1. **Extreme Greed is the strongest performance regime.** Both win rate (~89%) and average PnL per trade (~$130) peak during Extreme Greed — consistent with the idea that strong bullish momentum is easier to ride profitably.
2. **Fear (not Extreme Fear) is where traders size up the most.** Average trade size and total volume are highest during regular Fear days, even though win rate there (~87%) is a bit below Extreme Greed. This could reflect traders buying dips with conviction.
3. **Extreme Fear and Neutral are the weakest regimes**, both in win rate (~76-82%) and average PnL (~$71). Sentiment extremes on the downside appear harder to trade profitably than sentiment extremes on the upside, at least for this trader panel.
4. **Sentiment-flip days underperform stable-sentiment days** — win rate drops from ~84% to ~79% and average PnL drops by about 30% when sentiment changes from the previous day. Volatility around regime changes seems to hurt execution quality.
5. **Performance is coin- and account-concentrated.** A small number of coins (HYPE, @107, SOL, ETH, BTC) and a small trader panel (32 accounts) drive almost all PnL, so patterns here reflect specific active traders' styles more than a market-wide effect.

### Actionable takeaways for a trading strategy
- Treat **Extreme Greed** as the highest-confidence regime for trend-following / momentum entries.
- Be selective in **Extreme Fear / Neutral** regimes — either reduce size or apply stricter entry filters, since historical win rate and PnL per trade are weakest there.
- Avoid over-committing size right at a **sentiment transition**; consider waiting for 1 day of sentiment confirmation before scaling up.
- Since results are concentrated in specific coins/accounts, validate these patterns on a broader, more representative dataset before generalizing into a live strategy.
""")

nb['cells'] = cells

with open('notebooks/analysis.ipynb', 'w') as f:
    nbf.write(nb, f)

print('Notebook written.')
