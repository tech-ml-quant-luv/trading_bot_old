import pandas as pd
from fetch_ohlcv_data import fyers_history_to_df
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import ThreadPoolExecutor

import time

portfolio_tickers = ["SUNPHARMA","TECHM","TRENT", "ETERNAL", "MAXHEALTH", "JIOFIN", "POWERGRID", "TATACONSUM", "BHARTIARTL", "NESTLEIND"]

if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=10) as executor:
        start_time = time.time()
        results = list(executor.map(fyers_history_to_df, portfolio_tickers))
        end_time = time.time()    
        print(end_time-start_time)




   


