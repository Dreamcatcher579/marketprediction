import MetaTrader5 as mt5
import pandas as pd
import os
from datetime import datetime


# ===== CSV SAVE =====
def save_csv(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


# ===== CSV LOAD =====
def load_csv(path):
    return pd.read_csv(path, parse_dates=['ds'])


# ===== TRANSFORM (пока заглушка) =====
def transform(df):
    # Здесь позже добавишь лог-возвраты, нормализацию, дельты и т.д.
    return df


# ===== MT5 DATA =====
def load_mt5_data(symbol: str, timeframe, n_bars, test_size: int = None):
    # establish connection to MetaTrader 5 terminal
    if not mt5.initialize():
        print("initialize() failed, error code =", mt5.last_error())
        quit()

    rates_x = mt5.copy_rates_from_pos(symbol, timeframe, 0, n_bars)

    # shut down connection to the MetaTrader 5 terminal
    mt5.shutdown()

    df = pd.DataFrame(rates_x)

    df['ds'] = pd.to_datetime(df['time'], unit='s')
    df['y'] = df['close']
    df['unique_id'] = symbol
    df = df[['unique_id', 'ds', 'y']]

    # Если test_size не указан → вернуть весь датасет как есть
    if test_size is None:
        return df, None

    # Проверка test_size
    if test_size <= 0 or test_size >= len(df):
        raise ValueError(f"test_size должен быть >0 и <{len(df)}")

    # Разделение
    df_train = df.iloc[:-test_size].reset_index(drop=True)
    df_valid = df.iloc[-test_size:].reset_index(drop=True)

    save_csv(df_train, f"data/raw/{symbol}_{timeframe}_train.csv")
    save_csv(df_valid, f"data/raw/{symbol}_{timeframe}_test.csv")

    return df_train, df_valid