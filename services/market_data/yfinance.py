
import yfinance as yf
import pandas as pd

from pathlib import Path
from datetime import datetime, timedelta, timezone


# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "raw"


class DataMaker:

    def __init__(self, ticker="BTC-USD"):
        self.ticker = ticker

    def download_data(self, interval, start=None, period=None):

        print(f"\nDownloading {self.ticker} | {interval}")

        try:
            kwargs = {
                "tickers": self.ticker,
                "interval": interval,
                "progress": False,
                "auto_adjust": False,
                "prepost": False
            }

            if period:
                kwargs["period"] = period
            else:
                kwargs["start"] = start
                kwargs["end"] = datetime.now(timezone.utc).date()

            df = yf.download(**kwargs)

            if df.empty:
                print(f"No data available for {interval}")
                return None

            # Remove MultiIndex columns
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df.columns.name = None

            # Clean data
            df = df.reset_index()
            df.columns.name = None

            df = df.dropna(subset=["Close"])

            # Save CSV
            filename = f"{self.ticker}_{interval}.csv"
            RAW_DIR.mkdir(parents=True, exist_ok=True)
            filepath = RAW_DIR / filename

            df.to_csv(filepath, index=False)

            print(f"Saved: {filepath}")
            print(f"Rows: {len(df):,}")

            return df

        except Exception as error:
            print(f"Error downloading {interval}: {error}")
            return None

    def create_4h_data(self):

        print("\nCreating 4H candles from 1H data...")

        df = self.download_data(
            interval="1h",
            period="730d"
        )

        if df is None:
            return None

        df["Datetime"] = pd.to_datetime(df["Datetime"])

        df = df.set_index("Datetime")

        # Convert 1H candles into 4H candles
        df_4h = df.resample(
            "4h",
            label="left",
            closed="left"
        ).agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        })

        df_4h = df_4h.dropna(subset=["Close"])

        df_4h = df_4h.reset_index()

        # Save
        filepath = RAW_DIR / f"{self.ticker}_4h.csv"
        RAW_DIR.mkdir(parents=True, exist_ok=True)

        df_4h.to_csv(filepath, index=False)

        print(f"Saved: {filepath}")
        print(f"Rows: {len(df_4h):,}")

        return df_4h

    def run(self):

        print("=" * 50)
        print("BITCOIN DATA COLLECTION")
        print("=" * 50)

        # 1. Monthly data
        self.download_data(
            interval="1mo",
            start="2015-01-01"
        )

        # 2. Weekly data
        self.download_data(
            interval="1wk",
            start="2015-01-01"
        )

        # 3. Daily data
        self.download_data(
            interval="1d",
            start="2015-01-01"
        )

        # 4. Four-hour data
        self.create_4h_data()

        # 5. Thirty-minute data
        self.download_data(
            interval="30m",
            period="60d"
        )

        # 6. One-minute data
        self.download_data(
            interval="1m",
            period="7d"
        )

        print("\n" + "=" * 50)
        print("DATA COLLECTION COMPLETED")
        print("=" * 50)


if __name__ == "__main__":
    maker = DataMaker()
    maker.run()
