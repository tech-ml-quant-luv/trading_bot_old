import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from joblib import load
import os

def wrangle(filename):
    columns_to_drop = [
        "atr",
        "sma_50",
        "sma_200",
        "sma_20",
        "support",
        "resistance",
    ]
    df = (
        pd.read_csv(f"./raw_data_for_machine_learning/{filename}.csv")
        .set_index("datetime")
        .drop(columns=columns_to_drop)
    )
    df.index = pd.to_datetime(df.index)
    return df


def calculate_macd(data, fast=12, slow=26, signal=9):
    shifted_data = data.shift(1)
    ema_fast = shifted_data.ewm(span=fast, adjust=False).mean()
    ema_slow = shifted_data.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    macd_histogram = macd_line - signal_line
    return macd_line, signal_line, macd_histogram


def features_engineering(df):

    # Calculate Support and Resistance
    df["resistance"] = df["close"].shift().rolling(10).max()
    df["support"] = df["close"].shift().rolling(10).min()

    # Calculate True Range (Wilder's definition)
    df["prev_close"] = df["close"].shift(1)
    df["tr"] = df[["high", "low", "prev_close"]].apply(
        lambda x: max(
            x["high"] - x["low"],
            abs(x["high"] - x["prev_close"]),
            abs(x["low"] - x["prev_close"]),
        ),
        axis=1,
    )
    df["atr"] = df["tr"].shift().rolling(14).mean()

    # Time of the day feature
    df["hour"] = df.index.hour
    # First, let's define market hours in minutes
    market_open_minutes = 9 * 60 + 15  # 9:15 AM = 555 minutes from midnight
    market_close_minutes = 15 * 60 + 30  # 3:30 PM = 930 minutes from midnight
    total_trading_minutes = (
        market_close_minutes - market_open_minutes
    )  # 375 minutes (6h 15min)

    # Get current time in minutes from midnight
    df["current_minutes"] = df["hour"] * 60 + pd.to_datetime(df.index).minute

    # Calculate session progress (0 at open, 1 at close)
    df["session_progress"] = (
        df["current_minutes"] - market_open_minutes
    ) / total_trading_minutes

    # Create binary flags for early and late sessions
    df["is_early_session"] = (df["session_progress"] < 0.33).astype(
        int
    )  # First ~2 hours
    df["is_late_session"] = (df["session_progress"] > 0.67).astype(int)  # Last ~2 hours

    # Optional: You can drop the intermediate 'current_minutes' column if you don't need it
    # df = df.drop('current_minutes', axis=1)

    # Intrabar Volatility
    df["hl_ratio"] = (df["high"].shift(1) - df["low"].shift(1)) / df["close"].shift(
        1
    )  # This comes from previous candle

    # Price position features
    df["open_to_support_dist"] = (df["open"] - df["support"]) / df["open"]

    # Volume Features

    df = df.copy()
    lookback = 20  # 20 bars = 5 hours of 15min data

    df["volume_ma"] = df["volume"].shift().rolling(window=lookback).mean()
    df["volume_ratio"] = df["volume"].shift() / df["volume_ma"]

    # Calculating RSI
    period = 14
    data = df["close"]
    delta = data.diff().shift(1)  # ✓ Shift after diff
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    df["rsi_14"] = rsi

    # MACD
    df["macd"], df["macd_signal"], df["macd_hist"] = calculate_macd(df["close"])

    # Normalize by PREVIOUS close (not current)
    df["macd_norm"] = df["macd"] / df["close"].shift(1)
    df["macd_hist_norm"] = df["macd_hist"] / df["close"].shift(1)

    # Moving averages (just for calculation, not direct features)
    df["5ma"] = df["close"].shift().rolling(5).mean()
    df["10ma"] = df["close"].shift().rolling(10).mean()
    df["50ma"] = df["close"].shift().rolling(50).mean()
    df["200ma"] = df["close"].shift().rolling(200).mean()  # Fixed: was 100

    # RELATIVE features (normalized by price)
    df["5_10_ma_diff_pct"] = (df["5ma"] - df["10ma"]) / df["close"].shift()
    df["close_5ma_diff_pct"] = (df["close"].shift() - df["5ma"]) / df["close"].shift()
    df["close_10ma_diff_pct"] = (df["close"].shift() - df["10ma"]) / df["close"].shift()
    df["golden_cross_pct"] = (df["50ma"] - df["200ma"]) / df["close"].shift()

    # Additional useful MA features
    df["close_50ma_diff_pct"] = (df["close"].shift() - df["50ma"]) / df["close"].shift()
    df["close_200ma_diff_pct"] = (df["close"].shift() - df["200ma"]) / df[
        "close"
    ].shift()

    # Slope/momentum of MAs (rate of change)
    df["5ma_roc"] = df["5ma"].pct_change(periods=5)
    df["50ma_roc"] = df["50ma"].pct_change(periods=10)

    # pressure features
    df["volume_pressure_prev"] = (df["close"].shift(1) - df["open"].shift(1)) / df[
        "volume"
    ].shift(1)
    df["range_per_volume_prev"] = (df["high"].shift(1) - df["low"].shift(1)) / df[
        "volume"
    ].shift(1)

    # Gap Pressure

    df["gap_pct"] = (df["open"] - df["close"].shift(1)) / df["close"].shift(1)

    # Candle Type

    # Calculate range safely
    candle_range = df["high"].shift() - df["low"].shift()

    # Prevent division by zero
    df["candle_type"] = np.where(
        candle_range != 0,
        (df["close"].shift() - df["open"].shift()) / candle_range,
        0,  # Doji candles get value of 0
    )

    df["candle_type_lag1"] = df["candle_type"].shift(1)
    df["candle_type_lag2"] = df["candle_type"].shift(2)

    # Support and Resistance Features

    # Open's position relative to S/R levels
    df["open_above_resistance"] = ((df["open"] - df["resistance"]) / df["atr"]).shift(1)
    df["open_below_support"] = ((df["support"] - df["open"]) / df["atr"]).shift(1)

    # Or combined - where is open in the S/R range?
    df["open_sr_position"] = (
        ((df["open"] - df["support"]) / (df["resistance"] - df["support"]))
    ).shift(
        1
    )  # 0 = at support, 1 = at resistance, >1 = above, <0 = below

    # S/R range width (how wide is the channel?)
    df["sr_range_atr"] = ((df["resistance"] - df["support"]) / df["atr"]).shift(1)

    # Breakout Features

    # Strength
    df["resistance_breakout_strength"] = (
        ((df["close"] - df["resistance"]) / df["atr"]).clip(lower=0).shift(1)
    )
    df["support_breakdown_strength"] = (
        ((df["support"] - df["close"]) / df["atr"]).clip(lower=0).shift(1)
    )
    # Conviction
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    df["resistance_breakout_conviction"] = (
        ((df["close"] - df["resistance"]) / rng).clip(-1, 1).shift(1)
    )
    df["support_breakdown_conviction"] = (
        ((df["support"] - df["close"]) / rng).clip(-1, 1).shift(1)
    )
    # Volume
    df["breakout_volume_ratio"] = (
        df["volume"] / df["volume"].rolling(20).mean()
    ).shift(1)
    # Pressure / velocity
    df["resistance_touch_count"] = (
        (df["high"].shift(1) >= df["resistance"].shift(1)).rolling(10).sum()
    )
    df["support_touch_count"] = (
        (df["low"].shift(1) <= df["support"].shift(1)).rolling(10).sum()
    )
    return df

def create_current_bar_features(df):
    """Current bar features using open, high, low (available before close/entry)."""
    df = df.copy()

    # --- Basic Range & Position ---
    current_range = df["high"] - df["low"]
    df["current_range_pct"] = current_range / df["open"]
    df["current_high_from_open"] = (df["high"] - df["open"]) / df["open"]
    df["current_low_from_open"] = (df["low"] - df["open"]) / df["open"]
    df["current_open_position"] = np.where(
        current_range != 0,
        (df["open"] - df["low"]) / current_range,
        0.5
    )

    # --- S/R interactions (using previous bars, 20-bar lookback) ---
    current_support = df["low"].shift(1).rolling(20).min()
    current_resistance = df["high"].shift(1).rolling(20).max()
    df["current_high_vs_resistance"] = (df["high"] - current_resistance) / current_resistance
    df["current_low_vs_support"] = (df["low"] - current_support) / current_support
    df["current_open_vs_resistance"] = (df["open"] - current_resistance) / current_resistance
    df["current_open_vs_support"] = (df["open"] - current_support) / current_support
    df["current_broke_resistance"] = (df["high"] > current_resistance).astype(int)
    df["current_broke_support"] = (df["low"] < current_support).astype(int)

    # --- ATR-normalized features (reuse atr from features_engineering) ---
    df["current_range_vs_atr"] = np.where(df["atr"] != 0, current_range / df["atr"], 1.0)
    df["current_high_vs_atr"] = (df["high"] - df["open"]) / df["atr"]
    df["current_low_vs_atr"] = (df["open"] - df["low"]) / df["atr"]

    # --- RSI context (reuse rsi_14 from features_engineering) ---
    df["current_open_in_oversold"] = (df["rsi_14"] < 30).astype(int)
    df["current_open_in_overbought"] = (df["rsi_14"] > 70).astype(int)

    # --- VWAP interactions (rolling 20-bar VWAP from previous bars) ---
    typical_price_prev = (df["high"].shift(1) + df["low"].shift(1) + df["close"].shift(1)) / 3
    cumulative_tpv = (typical_price_prev * df["volume"].shift(1)).rolling(20).sum()
    cumulative_vol = df["volume"].shift(1).rolling(20).sum()
    vwap = cumulative_tpv / cumulative_vol
    df["current_open_vs_vwap"] = (df["open"] - vwap) / vwap
    df["current_high_vs_vwap"] = (df["high"] - vwap) / vwap
    df["current_low_vs_vwap"] = (df["low"] - vwap) / vwap

    # --- MACD context (reuse macd from features_engineering) ---
    df["current_macd_bullish"] = (df["macd"] > df["macd_signal"]).astype(int)
    df["current_macd_bearish"] = (df["macd"] < df["macd_signal"]).astype(int)

    # --- Moving Average interactions (using previous close) ---
    close_shifted = df["close"].shift(1)
    sma_20 = close_shifted.rolling(20).mean()
    sma_50 = close_shifted.rolling(50).mean()
    ema_20 = close_shifted.ewm(span=20, adjust=False).mean()
    df["current_open_vs_sma20"] = (df["open"] - sma_20) / sma_20
    df["current_open_vs_sma50"] = (df["open"] - sma_50) / sma_50
    df["current_open_vs_ema20"] = (df["open"] - ema_20) / ema_20
    df["current_high_above_sma20"] = (df["high"] > sma_20).astype(int)
    df["current_low_below_sma20"] = (df["low"] < sma_20).astype(int)

    # --- Bollinger Bands (using previous close) ---
    bb_middle = sma_20  # same as close_shifted.rolling(20).mean()
    bb_std = close_shifted.rolling(20).std()
    bb_upper = bb_middle + (2 * bb_std)
    bb_lower = bb_middle - (2 * bb_std)
    df["current_open_bb_position"] = np.where(
        (bb_upper - bb_lower) != 0,
        (df["open"] - bb_lower) / (bb_upper - bb_lower),
        0.5
    )
    df["current_high_above_bb_upper"] = (df["high"] > bb_upper).astype(int)
    df["current_low_below_bb_lower"] = (df["low"] < bb_lower).astype(int)

    # --- Gap behavior (current_gap_from_prev_close skipped — same as gap_pct) ---
    gap = df["open"] - df["close"].shift(1)
    df["current_gap_filled"] = (
        ((gap > 0) & (df["low"] <= df["close"].shift(1))) |
        ((gap < 0) & (df["high"] >= df["close"].shift(1)))
    ).astype(int)

    # --- Intraday Momentum Proxies ---
    df["current_upside_explored"] = (df["high"] - df["open"]) / df["open"]
    df["current_downside_explored"] = (df["open"] - df["low"]) / df["open"]
    df["current_directional_bias"] = df["current_upside_explored"] - df["current_downside_explored"]

    return df


# Target Creation
def target_creation(df):
    df["ml_target"] = np.where(
        df["ml_target"].isna(), 0, np.where(df["ml_target"] > 0, 1, -1)
    )

    df["ml_target_short"] = np.where(
        df["ml_target_short"].isna(), 0, np.where(df["ml_target_short"] > 0, 1, -1)
    )

    print(df["ml_target"].value_counts(dropna=False))
    print(df["ml_target_short"].value_counts(dropna=False))

    df["ml_target_combined"] = df["ml_target"].where(
        df["ml_target"] != 0, df["ml_target_short"]
    )

    print(df["ml_target_combined"].value_counts())

    return df


FEATURES = [
    "hour", "session_progress", "is_early_session", "is_late_session",
    "hl_ratio",
    "volume_ratio", "volume_pressure_prev", "range_per_volume_prev", "breakout_volume_ratio",
    "rsi_14", "macd_norm", "macd_hist_norm",
    "5_10_ma_diff_pct", "close_5ma_diff_pct", "close_10ma_diff_pct",
    "golden_cross_pct", "close_50ma_diff_pct", "close_200ma_diff_pct",
    "5ma_roc", "50ma_roc",
    "gap_pct",
    "candle_type", "candle_type_lag1", "candle_type_lag2",
    "open_to_support_dist",
    "resistance_breakout_strength", "support_breakdown_strength",
    "resistance_breakout_conviction", "support_breakdown_conviction",
    "resistance_touch_count", "support_touch_count",
    "current_range_pct", "current_high_from_open", "current_low_from_open", "current_open_position",
    "current_high_vs_resistance", "current_low_vs_support", "current_open_vs_resistance",
    "current_open_vs_support", "current_broke_resistance", "current_broke_support",
    "current_range_vs_atr", "current_high_vs_atr", "current_low_vs_atr",
    "current_open_in_oversold", "current_open_in_overbought",
    "current_open_vs_vwap", "current_high_vs_vwap", "current_low_vs_vwap",
    "current_macd_bullish", "current_macd_bearish",
    "current_open_vs_sma20", "current_open_vs_sma50", "current_open_vs_ema20",
    "current_high_above_sma20", "current_low_below_sma20",
    "current_open_bb_position", "current_high_above_bb_upper", "current_low_below_bb_lower",
    "current_gap_filled",
    "current_upside_explored", "current_downside_explored", "current_directional_bias",
]


def add_predictions(df, filename):
    model_path = f"deployable_models/{filename}_XGB.joblib"
    if not os.path.exists(model_path):
        print(f"Model not found for {filename}, skipping predictions.")
        return df

    model = load(model_path)

    X = df[FEATURES].replace([np.inf, -np.inf], np.nan)

    # Predict: XGBoost outputs 0/1, convert to -1/1
    y_pred_binary = model.predict(X)
    df["y_pred"] = y_pred_binary * 2 - 1

    # Predict probabilities: column 1 = probability of positive class (1)
    y_pred_proba = model.predict_proba(X)
    df["y_pred_proba"] = y_pred_proba[:, 1]

    return df


def process_stock(filename):
    df = wrangle(filename)
    df = features_engineering(df)
    df = create_current_bar_features(df)
    df = add_predictions(df, filename)

    output_dir = "./final_data_for_machine_learning"
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(f"{output_dir}/{filename}.csv")
    print(f"Saved {filename}")


if __name__ == "__main__":
    from multiprocessing import Pool

    model_dir = "deployable_models"
    model_files = [f for f in os.listdir(model_dir) if f.endswith("_XGB.joblib")]
    filenames = sorted([f.replace("_XGB.joblib", "") for f in model_files])

    with Pool(processes=8) as pool:
        pool.map(process_stock, filenames)
