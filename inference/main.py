from add_prediction import process_stock
from concurrent.futures import ThreadPoolExecutor
import os
import time


portfolio_tickers = ["SUNPHARMA","TECHM","TRENT", "ETERNAL", "MAXHEALTH", "JIOFIN", "POWERGRID", "TATACONSUM", "BHARTIARTL", "NESTLEIND"]


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=10) as executor:
        start_time = time.time()
        results = list(executor.map(process_stock, portfolio_tickers))
        end_time = time.time()    
        print(end_time-start_time)
