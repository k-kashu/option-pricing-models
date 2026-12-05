import pandas as pd
from pathlib import Path
import yfinance as yf
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT_DIR = ROOT / "data" / "raw"
TICKER = "SPY"
EXPIRATIONS = ["2026-12-11", "2027-01-15"]
LOG_FILE = OUT_DIR / "fetch_log.txt"



if __name__ == "__main__":
    print(OUT_DIR)
    japan_time = pd.Timestamp.now(tz="Asia/Tokyo")
    fetch_time_et = japan_time.tz_convert(tz="America/New_York")
    print(japan_time)
    print(fetch_time_et)
    ticker = yf.Ticker(TICKER)
    spot_history = ticker.history(period="1d", interval="1m")
    spot = spot_history["Close"].iloc[-1]
    spot_time = spot_history.index[-1]
    print(spot)
    print(spot_time)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for expiration in EXPIRATIONS:
        try:
            option_chain = ticker.option_chain(expiration)
            calls = option_chain.calls
            calls[["option_type", "expiration", "fetch_time_et", "spot", "spot_time"]] = ["call", expiration, fetch_time_et, spot, spot_time]
            puts = option_chain.puts
            puts[["option_type", "expiration", "fetch_time_et", "spot", "spot_time"]] = ["put", expiration, fetch_time_et, spot, spot_time]
            chain_table = pd.concat([calls, puts], ignore_index=True)
            file_name = f"spy_{expiration}_fetched_{fetch_time_et.strftime('%Y%m%d_%H%M')}ET.csv"
            chain_table.to_csv(OUT_DIR / file_name, index=False)
            n_rows = len(chain_table)
            n_bid_positive = (chain_table["bid"] > 0).sum()
            print(file_name)
            print(n_rows)
            print(n_bid_positive)
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"fetch_time_et: {fetch_time_et}, expiration: {expiration}, file_name: {file_name}, rows: {n_rows}, n_bid_positive: {n_bid_positive}, spot: {spot}, spot_time: {spot_time}\n" )
        except Exception:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(f"fetch_time_et: {fetch_time_et}, expiration: {expiration}, ERROR\n")
                f.write(traceback.format_exc())
            print("ERROR", f"expiration: {expiration}")
