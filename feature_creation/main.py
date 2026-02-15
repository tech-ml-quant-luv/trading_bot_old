import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import ThreadPoolExecutor
from create_features import create_features

import time

portfolio_tickers = ["SUNPHARMA","TECHM","TRENT", "ETERNAL", "MAXHEALTH", "JIOFIN", "POWERGRID", "TATACONSUM", "BHARTIARTL", "NESTLEIND"]

if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=10) as executor:
        start_time = time.time()
        results = list(executor.map(create_features, portfolio_tickers))
        end_time = time.time()    
        print(end_time-start_time)




   


