import pandas as pd
import numpy as np


def data_wrangling(filename):


    try:
        # df = pd.read_parquet(f"../fresh_data_nifty_50/{filename}.parquet")
        df = pd.read_csv(f"../temp_data_with_inference/{filename}.csv")
    except FileNotFoundError:
        print(f"File not found: {filename}.parquet")
        return
    # df = pd.read_parquet(f"./fresh_data_nifty_50/{filename}.parquet")
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.set_index("datetime")
    required_columns = ["open", "high", "low", "close", "volume", "y_pred"]
    df = df[required_columns]
    df = df.loc["2026-02-05":]
    return df

def ema(source: pd.Series, length: int) -> pd.Series:
    """Calculate Exponential Moving Average"""
    return source.ewm(span=length, adjust=False).mean()

def macd(
    source: pd.Series,
    fast_length: int = 12,
    slow_length: int = 26,
    signal_length: int = 9
) -> pd.DataFrame:
    """
    Calculate MACD indicator
    
    Parameters:
    -----------
    source : pd.Series
        Price series (typically close prices)
    fast_length : int
        Fast EMA period (default: 12)
    slow_length : int
        Slow EMA period (default: 26)
    signal_length : int
        Signal line period (default: 9)
    
    Returns:
    --------
    pd.DataFrame with columns: macd, signal
    """
    # Calculate fast and slow EMAs
    ma_fast = ema(source, fast_length)
    ma_slow = ema(source, slow_length)
    
    # Calculate MACD line
    macd_line = ma_fast - ma_slow
    
    # Calculate signal line
    signal_line = ema(macd_line, signal_length)
    
    return pd.DataFrame({
        'macd': macd_line,
        'signal': signal_line
    })





def indicators_and_microstructures(df):
    df = df.copy()
    df["resistance"] = df["close"].shift().rolling(10).max()
    df["support"]    = df["close"].shift().rolling(10).min()

    # Calculate True Range (Wilder's definition)
    df['prev_close'] = df['close'].shift(1)
    df['tr'] = df[['high', 'low', 'prev_close']].apply(
        lambda x: max(x['high'] - x['low'], 
                        abs(x['high'] - x['prev_close']), 
                                            abs(x['low'] - x['prev_close'])), axis=1
                                            )
    df['atr'] = df['tr'].shift().rolling(14).mean()

    # Moving Averages
    df['sma_50'] = df['close'].shift().rolling(50).mean()
    df['sma_200'] = df['close'].shift().rolling(200).mean()
    df["sma_20"] = df["close"].shift().rolling(20).mean() 

    return df


def creating_entry_and_exit_conditions(df):

    macd_result = macd(df['close']) # No shift needed: MACD is known at bar close, entry is at next bar's open.
    df['macd'] = macd_result['macd']
    df['signal'] = macd_result['signal']

    #Calculating volume

    df["volume_ma"] = df["volume"].shift().rolling(5).mean()

    df = df.dropna(how="any")


    not_last_bar = df.groupby(df.index.date).cumcount(ascending=False) > 0

    entry_signal = (
        (df["low"] <= df["support"]) #Remove this and check
        & (df['macd'] < df['signal'])
        & (df['macd'] < 0)
        & (df['close'] <= df["sma_20"])
        & (df["volume"] > df["volume_ma"])
        & not_last_bar
        & (df["y_pred"]==1)
    ).astype(int)

    entry_signal_short = (
        (df["high"] >= df["resistance"]) # Remove this and check
        & (df['macd'] > df['signal'])
        & (df['macd'] > 0)
        & (df['close'] >= df["sma_20"])
        & (df["volume"] > df["volume_ma"])
        & not_last_bar
        & (df["y_pred"]==1)
    ).astype(int)

    #Entry Signals
    df["entry_signal"] = entry_signal
    df['entry_signal_short'] = entry_signal_short
    

    #Entry and Exit prices
    
    #long
    # df["entry_price"] = np.where(df["entry_signal"]==1, df["close"], np.nan)
    df["entry_price"] = np.where(df["entry_signal"]==1, df["open"].shift(-1), np.nan)
    df["target_price"] = np.where(df["entry_signal"]==1, df["resistance"], np.nan)
    df["stop_loss_price"] = np.where(df["entry_signal"]==1, df["support"]-(1 * df["atr"]), np.nan)
    
    #short
    # df["entry_price_short"] = np.where(df["entry_signal_short"]==1, df["close"], np.nan)
    df["entry_price_short"] = np.where(df["entry_signal_short"]==1, df["open"].shift(-1), np.nan)
    df["target_price_short"] = np.where(df["entry_signal_short"]==1, df["support"], np.nan)
    df["stop_loss_price_short"] = np.where(df["entry_signal_short"]==1, 
                                            df["resistance"] + (1 * df["atr"]), np.nan)

    
    return df


def creating_long_positions(df, filename):
    df = df.copy()

    #Initializing trade pnl logic
    df["trade_pnl"] = 0.0
    df["exit_reason"] = ''
    df["in_position"] = 0
    trade_pnls = []
    starting_capital = df.iloc[0]['close']
    # starting_capital = 10000


    entry_price = np.nan
    stop_price = np.nan
    target_price = np.nan
    in_trade = False
    TRANSACTION_COST = 0.0002

    #For machine Learning
    entry_index = None
    df["ml_target"] =  np.nan
    df["holding_period"] = np.nan
    df["trade_end_price"] = np.nan
    df["trade_end_time"] = ""

    for i in range(len(df)):
        idx = df.index[i]

        #Mark if we are in position in this bar

        df.loc[idx, "in_position"] = 1 if  in_trade else 0


        #Exit logic first
        if in_trade:
            current_low = df.loc[idx, "low"]
            current_high = df.loc[idx, "high"]
            current_close = df.loc[idx, "close"]

            # CORRECT PRIORITY: STOP > TARGET > EOD
            if current_low <= stop_price:  # ← Check FIRST
                exit_price = stop_price
                exit_reason = "STOP" 
            elif current_high >= target_price:  # ← Check SECOND
                exit_price = target_price
                exit_reason = "TARGET"
            elif idx.hour == 15 and idx.minute == 25:  # ← Check LAST
                exit_price = current_close
                exit_reason = "EOD"
            else:
                exit_price = None
            #Calculating PNL
            if exit_price is not None:
                pnl_per_share_gross = exit_price - entry_price
                
                #Calculating transaction cost
                cost_entry_per_share = entry_price * TRANSACTION_COST
                cost_exit_per_share = exit_price * TRANSACTION_COST
                total_cost_per_share = cost_entry_per_share + cost_exit_per_share

                pnl_per_share_net = pnl_per_share_gross - total_cost_per_share

                #Calculate position size
                # position_value = starting_capital
                # shares = position_value/entry_price
                shares = 1

                pnl_total_net = pnl_per_share_net * shares

                trade_pnls.append(pnl_total_net)

                # Assign to dataframe at exit bar

                df.loc[entry_index, 'trade_pnl'] =  pnl_total_net
                df.loc[entry_index, 'exit_reason'] = exit_reason
                # Use percentage return (comparable across stocks):
                df.loc[entry_index, 'ml_target'] = (pnl_per_share_net / entry_price) * 100
                df.loc[entry_index, "holding_period"] = i - df.index.get_loc(entry_index)
                df.loc[entry_index, "trade_end_price"] = exit_price
                df.loc[entry_index, "trade_end_time"] = str(idx)


                #Reset state

                in_trade = False
                entry_price = np.nan
                stop_price = np.nan
                target_price = np.nan

        #Entry logic
        elif df.loc[idx, "entry_signal"] == 1 and (not in_trade):
            in_trade = True
            entry_price = df.loc[idx, "entry_price"]
            stop_price = df.loc[idx, "stop_loss_price"]
            target_price = df.loc[idx, "target_price"]

            entry_index = idx

    print(f"{filename} Long pnl: {np.sum(trade_pnls)}")
    df["cumulative_pnl"] = df["trade_pnl"].cumsum()
    df["equity_curve"] = starting_capital + df["cumulative_pnl"]

    return df


def creating_short_positions(df, filename):
    df = df.copy()
    # Initializing trade pnl logic for SHORTS
    starting_capital = df.iloc[0]['close']
    df["trade_pnl_short"] = 0.0
    df["exit_reason_short"] = ''
    df["in_position_short"] = 0
    trade_pnls_short = []
    # starting_capital_short = 10000

    entry_price_short = np.nan
    stop_price_short = np.nan
    target_price_short = np.nan
    in_trade_short = False
    TRANSACTION_COST_SHORT = 0.0002  # Consider if shorts have higher costs

    # For machine learning
    entry_index_short = None
    df["ml_target_short"] = np.nan
    df["holding_period_short"] = np.nan
    df["trade_end_price_short"] = np.nan
    df["trade_end_time_short"] = ""

    for i in range(len(df)):
        idx = df.index[i]

        # Mark if we are in position in this bar
        df.loc[idx, "in_position_short"] = 1 if in_trade_short else 0

        # Exit logic first
        if in_trade_short:
            current_low = df.loc[idx, "low"]
            current_high = df.loc[idx, "high"]
            current_close = df.loc[idx, "close"]
            
            # CORRECT PRIORITY: STOP > TARGET > EOD
            if current_high >= stop_price_short:  # ← Check FIRST
                exit_price = stop_price_short
                exit_reason = "STOP" 
            elif current_low <= target_price_short:  # ← Check SECOND
                exit_price = target_price_short
                exit_reason = "TARGET"
            elif idx.hour == 15 and idx.minute == 25:  # ← Check LAST
                exit_price = current_close
                exit_reason = "EOD"
            else:
                exit_price = None
                
            # Calculating PNL
            if exit_price is not None:
                # INVERTED: profit when exit < entry for shorts
                pnl_per_share_gross = entry_price_short - exit_price  
                
                # Calculating transaction cost
                cost_entry_per_share = entry_price_short * TRANSACTION_COST_SHORT
                cost_exit_per_share = exit_price * TRANSACTION_COST_SHORT
                total_cost_per_share = cost_entry_per_share + cost_exit_per_share

                pnl_per_share_net = pnl_per_share_gross - total_cost_per_share

                shares = 1
                pnl_total_net = pnl_per_share_net * shares

                trade_pnls_short.append(pnl_total_net)

                # Assign to dataframe at exit bar
                df.loc[entry_index_short, 'trade_pnl_short'] = pnl_total_net
                df.loc[entry_index_short, 'exit_reason_short'] = exit_reason

                # Use percentage return (comparable across stocks):
                df.loc[entry_index_short, 'ml_target_short'] = (pnl_per_share_net / entry_price_short) * 100
                df.loc[entry_index_short, "holding_period_short"] = i - df.index.get_loc(entry_index_short)
                df.loc[entry_index_short, "trade_end_price_short"] = exit_price
                df.loc[entry_index_short, "trade_end_time_short"] = str(idx)

                # Reset state
                in_trade_short = False
                entry_price_short = np.nan
                stop_price_short = np.nan
                target_price_short = np.nan
        
        # Entry logic
        elif (df.loc[idx, "entry_signal_short"] == 1) and (not in_trade_short):

            in_trade_short = True
            entry_price_short = df.loc[idx, "entry_price_short"]
            stop_price_short = df.loc[idx, "stop_loss_price_short"]
            target_price_short = df.loc[idx, "target_price_short"]
            
            entry_index_short = idx
    print(f"{filename} Short PnL: {np.sum(trade_pnls_short)}")

    df["trade_pnl_total"] = df["trade_pnl"] + df["trade_pnl_short"]
    df["cumulative_pnl"] = df["trade_pnl_total"].cumsum()
    df["equity_curve"] = starting_capital + df["cumulative_pnl"]

    return df

# Group by year and calculate metrics
def calculate_year_metrics(group):
    # Equity metrics
    start_equity = group['equity_curve'].iloc[0]
    end_equity = group['equity_curve'].iloc[-1]
    year_return = (end_equity - start_equity) / start_equity * 100
    
    # Drawdown
    running_max = group['equity_curve'].cummax()
    drawdown = (group['equity_curve'] - running_max) / running_max * 100
    max_drawdown = drawdown.min()
    
    # Trade metrics
    trades = group[group['trade_pnl_total'] != 0]
    num_trades = len(trades)
    winning_trades = len(trades[trades['trade_pnl_total'] > 0])
    losing_trades = len(trades[trades['trade_pnl_total'] < 0])
    win_rate = (winning_trades / num_trades * 100) if num_trades > 0 else 0
    
    # Average win/loss
    avg_win = trades[trades['trade_pnl_total'] > 0]['trade_pnl_total'].mean() if winning_trades > 0 else 0
    avg_loss = trades[trades['trade_pnl_total'] < 0]['trade_pnl_total'].mean() if losing_trades > 0 else 0
    
    # Sharpe ratio
    daily_returns = group['equity_curve'].pct_change().dropna()
    sharpe = np.sqrt(252) * daily_returns.mean() / daily_returns.std() if len(daily_returns) > 1 and daily_returns.std() > 0 else 0
    
    return pd.Series({
        'Start Equity': start_equity,
        'End Equity': end_equity,
        'Total Return (%)': year_return,
        'Max Drawdown (%)': max_drawdown,
        'Trades': num_trades,
        'Win Rate (%)': win_rate,
        'Avg Win': avg_win,
        'Avg Loss': avg_loss,
        'Sharpe Ratio': sharpe
    })

def apply_year_on_year(df, filename):
    df = df.copy()

    df['year'] = df.index.year

    # Apply to all years at once
    yearly_df = df.groupby('year').apply(calculate_year_metrics).reset_index()

    # Calculate overall CAGR
    first_equity = df['equity_curve'].iloc[0]
    last_equity = df['equity_curve'].iloc[-1]
    years_total = (df.index[-1] - df.index[0]).days / 365.25
    cagr = ((last_equity / first_equity) ** (1 / years_total) - 1) * 100

    # Overall max drawdown
    running_max_all = df['equity_curve'].cummax()
    drawdown_all = (df['equity_curve'] - running_max_all) / running_max_all * 100
    max_dd_all = drawdown_all.min()
    print(f"{filename}")
    print("=" * 80)
    print("YEAR-ON-YEAR PERFORMANCE")
    print("=" * 80)
    print(yearly_df.to_string(index=False))
    print("\n" + "=" * 80)
    print("OVERALL METRICS")
    print("=" * 80)
    print(f"Starting Capital: ₹{first_equity:,.2f}")
    print(f"Ending Capital: ₹{last_equity:,.2f}")
    print(f"Total Return: {((last_equity/first_equity - 1) * 100):.2f}%")
    print(f"CAGR: {cagr:.2f}%")
    print(f"Max Drawdown: {max_dd_all:.2f}%")
    print(f"Total Period: {years_total:.2f} years")
    print("=" * 80)

    return df


def save_results(df, filename):
    required_columns = ['open', 'high', 'low', 'close', 'volume', 'resistance', 'support','atr', 'sma_50', 'sma_200', 'sma_20','ml_target', 'ml_target_short', 'trade_pnl', 'trade_pnl_short', 'trade_end_price', 'trade_end_time', 'trade_end_price_short', 'trade_end_time_short', 'equity_curve', 'y_pred']
    df = df[required_columns]
    df.to_csv(f"./ml_results/{filename}.csv", index='datetime')


def common_function(filename):
    print(f"Started For {filename}")
    df = data_wrangling(filename)
    print(f"Downloaded Data for {filename}")
    df = indicators_and_microstructures(df)
    df = creating_entry_and_exit_conditions(df)
    df = creating_long_positions(df, filename)
    df = creating_short_positions(df, filename)
    df = apply_year_on_year(df, filename)
    save_results(df, filename)
    
    return filename

if __name__ == "__main__":
    filename = "TRENT"
    top_picks = ["SUNPHARMA","TECHM","TRENT", "ETERNAL", "MAXHEALTH", "JIOFIN", "POWERGRID", "TATACONSUM", "BHARTIARTL", "NESTLEIND"]

    for filename in top_picks:
        common_function(filename)