import os

import torch
import MetaTrader5 as mt5

from src.data import load_mt5_data, save_csv, load_csv
from src.trainer import Trainer
from src.plot import plot_tf

torch.set_float32_matmul_precision('high')
torch.set_float32_matmul_precision('medium')

# === CONFIG ===
SYMBOL = "BTCUSD"
INPUT_SIZE = 32
MAX_STEPS = 2000
H_VALUES = [4]  # список горизонтов, можно расширять
OVERWRITE = False  # если False и модель существует — будет загружена

# tf_name -> (mt5 timeframe constant, freq string)
TIMEFRAMES = {
    # "M15": (mt5.TIMEFRAME_M15, "15min"),
    "H1": (mt5.TIMEFRAME_H1, "1h"),
    # "H4": (mt5.TIMEFRAME_H4, "4h"),
    # "D1": (mt5.TIMEFRAME_D1, "D"),
}


def load_or_fetch_data(symbol, mt5_tf, n_bars=50000, test_size=10000):
    train_path = f"data/raw/{symbol}_{mt5_tf}_train.csv"
    test_path = f"data/raw/{symbol}_{mt5_tf}_test.csv"

    if os.path.exists(train_path) and os.path.exists(test_path):
        return load_csv(train_path), load_csv(test_path)

    X, Y = load_mt5_data(symbol, mt5_tf, n_bars, test_size)
    save_csv(X, train_path)
    save_csv(Y, test_path)
    return X, Y


def main():
    for tf_name, (mt5_tf, freq) in TIMEFRAMES.items():
        print(f"\n=== TIMEFRAME {tf_name} ===")

        # 1) загрузка данных
        X, Y = load_or_fetch_data(SYMBOL, mt5_tf)

        models = {}
        preds = []

        for h in H_VALUES:
            model_path = f"models/{SYMBOL}_{tf_name}_h{h}"

            trainer = Trainer(
                model_name="nhits",
                input_size=INPUT_SIZE,
                h=h,
                max_steps=MAX_STEPS,
                freq=freq,
                model_path=model_path,
                overwrite=OVERWRITE,
            )

            model = trainer.get_model()

            # если модель только что создана или overwrite=True, нужно обучить
            if OVERWRITE or not os.path.exists(os.path.join(model_path, "model_params.json")):
                model.fit(X, val_df=Y)
                trainer.save_model(model)

            models[h] = model

            pred = model.validate(Y, step_size=max(H_VALUES), input_size=INPUT_SIZE)
            preds.append(pred if len(pred) > 0 else None)

        # построение графика (валидация + предсказания)
        dfs_for_plot = [Y]
        dfs_for_plot.extend([p for p in preds if p is not None])

        plot_tf(
            depth=120,
            dfs=dfs_for_plot,
            title=f"{SYMBOL} — {tf_name}",
            h_values=H_VALUES,
        )


if __name__ == "__main__":
    main()
