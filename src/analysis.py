"""
analysis.py
Core analysis: trader performance metrics broken down by market sentiment.
"""

import pandas as pd
import numpy as np
from data_prep import load_and_merge


def add_derived_fields(merged):
    merged = merged.copy()
    merged["is_win"] = merged["Closed PnL"] > 0
    merged["is_loss"] = merged["Closed PnL"] < 0
    merged["is_closed_trade"] = merged["Closed PnL"] != 0

    # Collapse 7-level index into simpler Fear vs Greed buckets for some views
    def bucket(s):
        if "Fear" in s:
            return "Fear"
        if "Greed" in s:
            return "Greed"
        return "Neutral"
    merged["sentiment_bucket"] = merged["sentiment"].apply(bucket)
    return merged


def performance_by_sentiment(merged, group_col="sentiment"):
    closed = merged[merged["is_closed_trade"]]
    agg = closed.groupby(group_col).agg(
        trades=("Closed PnL", "count"),
        total_pnl=("Closed PnL", "sum"),
        avg_pnl=("Closed PnL", "mean"),
        median_pnl=("Closed PnL", "median"),
        win_rate=("is_win", "mean"),
        avg_size_usd=("Size USD", "mean"),
        total_volume_usd=("Size USD", "sum"),
    ).reset_index()
    agg["win_rate"] = (agg["win_rate"] * 100).round(2)
    agg["avg_pnl"] = agg["avg_pnl"].round(2)
    agg["median_pnl"] = agg["median_pnl"].round(2)
    agg["total_pnl"] = agg["total_pnl"].round(0)
    agg["avg_size_usd"] = agg["avg_size_usd"].round(2)
    agg["total_volume_usd"] = agg["total_volume_usd"].round(0)
    return agg.sort_values("trades", ascending=False)


def top_coins_by_sentiment(merged, n=5):
    closed = merged[merged["is_closed_trade"]]
    grp = closed.groupby(["sentiment_bucket", "Coin"]).agg(
        trades=("Closed PnL", "count"),
        total_pnl=("Closed PnL", "sum"),
    ).reset_index()
    top = grp.sort_values(["sentiment_bucket", "total_pnl"], ascending=[True, False])
    return top.groupby("sentiment_bucket").head(n)


def account_level_performance(merged):
    closed = merged[merged["is_closed_trade"]]
    acc = closed.groupby(["Account", "sentiment_bucket"]).agg(
        trades=("Closed PnL", "count"),
        total_pnl=("Closed PnL", "sum"),
        win_rate=("is_win", "mean"),
    ).reset_index()
    return acc


def sentiment_transition_effect(merged):
    """Does performance change on days right after a sentiment flip (Fear->Greed etc)?"""
    daily_sentiment = merged[["date", "sentiment_bucket"]].drop_duplicates().sort_values("date")
    daily_sentiment["prev_sentiment"] = daily_sentiment["sentiment_bucket"].shift(1)
    daily_sentiment["flipped"] = daily_sentiment["sentiment_bucket"] != daily_sentiment["prev_sentiment"]
    merged2 = merged.merge(daily_sentiment[["date", "flipped"]], on="date", how="left")
    closed = merged2[merged2["is_closed_trade"]]
    return closed.groupby("flipped").agg(
        trades=("Closed PnL", "count"),
        avg_pnl=("Closed PnL", "mean"),
        win_rate=("is_win", "mean"),
    ).reset_index()


def leverage_proxy_by_sentiment(merged):
    """No explicit leverage column; use Size USD vs Start Position as a proxy for position scaling behavior."""
    closed = merged[merged["is_closed_trade"]]
    return closed.groupby("sentiment_bucket").agg(
        avg_trade_size_usd=("Size USD", "mean"),
        median_trade_size_usd=("Size USD", "median"),
        max_trade_size_usd=("Size USD", "max"),
    ).round(2).reset_index()


if __name__ == "__main__":
    _, _, merged = load_and_merge()
    merged = add_derived_fields(merged)

    print("\n=== Performance by full sentiment classification ===")
    print(performance_by_sentiment(merged, "sentiment").to_string(index=False))

    print("\n=== Performance by Fear/Greed/Neutral bucket ===")
    print(performance_by_sentiment(merged, "sentiment_bucket").to_string(index=False))

    print("\n=== Top 5 coins by PnL per bucket ===")
    print(top_coins_by_sentiment(merged).to_string(index=False))

    print("\n=== Position sizing by sentiment ===")
    print(leverage_proxy_by_sentiment(merged).to_string(index=False))

    print("\n=== Sentiment-flip day effect ===")
    print(sentiment_transition_effect(merged).to_string(index=False))

    acc = account_level_performance(merged)
    print("\n=== Number of unique accounts ===", merged["Account"].nunique())
