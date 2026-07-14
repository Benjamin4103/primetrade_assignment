"""
data_prep.py
Loads the Hyperliquid trader data and the Bitcoin Fear/Greed index,
cleans both, and merges them on date.
"""

import pandas as pd


def load_trader_data(path="data/historical_trader_data.csv"):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    # Parse trade timestamp (IST) -> date
    df["Timestamp IST"] = pd.to_datetime(df["Timestamp IST"], format="%d-%m-%Y %H:%M", errors="coerce")
    df["date"] = df["Timestamp IST"].dt.date
    df["date"] = pd.to_datetime(df["date"])

    # Numeric coercion
    for col in ["Execution Price", "Size Tokens", "Size USD", "Start Position", "Closed PnL", "Fee"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["date"])
    return df


def load_sentiment_data(path="data/fear_greed_index.csv"):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    df = df[["date", "value", "classification"]].rename(
        columns={"value": "sentiment_value", "classification": "sentiment"}
    )
    return df


def merge_datasets(trader_df, sentiment_df):
    merged = trader_df.merge(sentiment_df, on="date", how="inner")
    return merged


def load_and_merge(trader_path="data/historical_trader_data.csv",
                    sentiment_path="data/fear_greed_index.csv"):
    trader_df = load_trader_data(trader_path)
    sentiment_df = load_sentiment_data(sentiment_path)
    merged = merge_datasets(trader_df, sentiment_df)
    return trader_df, sentiment_df, merged


if __name__ == "__main__":
    trader_df, sentiment_df, merged = load_and_merge()
    print("Trader rows:", len(trader_df))
    print("Sentiment rows:", len(sentiment_df))
    print("Merged rows:", len(merged))
    print("Date range (trades):", trader_df["date"].min(), "to", trader_df["date"].max())
    print("Date range (sentiment):", sentiment_df["date"].min(), "to", sentiment_df["date"].max())
    print("Unmatched trade dates:", trader_df["date"].nunique() - merged["date"].nunique())
