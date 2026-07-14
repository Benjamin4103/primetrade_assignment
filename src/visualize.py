"""
visualize.py
Generates charts for the sentiment-vs-performance analysis.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from data_prep import load_and_merge
from analysis import (
    add_derived_fields,
    performance_by_sentiment,
    top_coins_by_sentiment,
    sentiment_transition_effect,
)

sns.set_theme(style="whitegrid")
ORDER_FULL = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
ORDER_BUCKET = ["Fear", "Neutral", "Greed"]
OUT = "outputs/charts"


def chart_winrate_pnl(agg_full):
    agg_full = agg_full.set_index("sentiment").reindex(ORDER_FULL).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.barplot(data=agg_full, x="sentiment", y="win_rate", ax=axes[0], palette="RdYlGn")
    axes[0].set_title("Win Rate by Market Sentiment")
    axes[0].set_ylabel("Win rate (%)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=30)

    sns.barplot(data=agg_full, x="sentiment", y="avg_pnl", ax=axes[1], palette="RdYlGn")
    axes[1].set_title("Average Closed PnL per Trade by Sentiment")
    axes[1].set_ylabel("Avg Closed PnL (USD)")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    plt.savefig(f"{OUT}/winrate_pnl_by_sentiment.png", dpi=150)
    plt.close()


def chart_volume_size(agg_full):
    agg_full = agg_full.set_index("sentiment").reindex(ORDER_FULL).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.barplot(data=agg_full, x="sentiment", y="total_volume_usd", ax=axes[0], palette="Blues_d")
    axes[0].set_title("Total Trading Volume by Sentiment")
    axes[0].set_ylabel("Total Volume (USD)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=30)

    sns.barplot(data=agg_full, x="sentiment", y="avg_size_usd", ax=axes[1], palette="Blues_d")
    axes[1].set_title("Average Trade Size by Sentiment")
    axes[1].set_ylabel("Avg Trade Size (USD)")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    plt.savefig(f"{OUT}/volume_size_by_sentiment.png", dpi=150)
    plt.close()


def chart_top_coins(top_coins):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    for ax, bucket in zip(axes, ORDER_BUCKET):
        sub = top_coins[top_coins["sentiment_bucket"] == bucket]
        sns.barplot(data=sub, x="Coin", y="total_pnl", ax=ax, palette="viridis")
        ax.set_title(f"Top Coins by PnL — {bucket}")
        ax.set_xlabel("")
        ax.set_ylabel("Total Closed PnL (USD)")
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(f"{OUT}/top_coins_by_sentiment.png", dpi=150)
    plt.close()


def chart_flip_effect(flip_df):
    flip_df = flip_df.copy()
    flip_df["label"] = flip_df["flipped"].map({True: "Sentiment changed\nfrom prior day", False: "Sentiment same\nas prior day"})
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    sns.barplot(data=flip_df, x="label", y="win_rate", ax=axes[0], palette="Set2")
    axes[0].set_title("Win Rate: Sentiment-Flip Days vs Stable Days")
    axes[0].set_ylabel("Win rate")
    axes[0].set_xlabel("")

    sns.barplot(data=flip_df, x="label", y="avg_pnl", ax=axes[1], palette="Set2")
    axes[1].set_title("Avg PnL: Sentiment-Flip Days vs Stable Days")
    axes[1].set_ylabel("Avg Closed PnL (USD)")
    axes[1].set_xlabel("")

    plt.tight_layout()
    plt.savefig(f"{OUT}/sentiment_flip_effect.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    _, _, merged = load_and_merge()
    merged = add_derived_fields(merged)

    agg_full = performance_by_sentiment(merged, "sentiment")
    top_coins = top_coins_by_sentiment(merged)
    flip_df = sentiment_transition_effect(merged)

    chart_winrate_pnl(agg_full)
    chart_volume_size(agg_full)
    chart_top_coins(top_coins)
    chart_flip_effect(flip_df)

    print("Charts saved to", OUT)
