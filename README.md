# N-HiTS Time Series Forecasting

A project for forecasting time series of financial instruments (BTCUSD, XAUUSD, EURUSD, TSLA, AAPL, etc.) using neural network models from the NeuralForecast family (NHITS and others).

## Description

The system allows you to:
- Load historical data from MetaTrader 5 or CSV files
- Train forecasting models for specified horizons (h)
- Validate models using sliding window predictions
- Visualize results on graphs

## Requirements

- **Python**: 3.8+ (recommended 3.9 or 3.10)
- **MetaTrader 5**: Required for automatic data loading (optional, CSV files can be used instead)

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd N-HiTS
```

### 2. Install dependencies

```bash
pip install torch pandas numpy matplotlib MetaTrader5 neuralforecast
```

Or create a `requirements.txt` file:

```txt
torch>=2.0.0
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
MetaTrader5>=5.0.45
neuralforecast>=1.6.0
```

Then install:

```bash
pip install -r requirements.txt
```

### 3. Install MetaTrader 5

If you plan to load data automatically from MT5:

1. Download and install [MetaTrader 5](https://www.metatrader5.com/)
2. Launch the MT5 terminal and log in to a demo/real account
3. Make sure the terminal is running when executing the script

**Alternative**: If MT5 is not installed, you can use CSV files:
- Download historical data in CSV format (columns: `unique_id`, `ds`, `y`)
- Place files in `data/raw/` with names `{SYMBOL}_{TIMEFRAME}_train.csv` and `{SYMBOL}_{TIMEFRAME}_test.csv`

## Quick Start

### 1. Configure parameters in `main.py`

Open `main.py` and configure the parameters:

```python
# Select instrument for forecasting
SYMBOL = "BTCUSD"

# Model parameters
INPUT_SIZE = 32        # Input window size
MAX_STEPS = 10000      # Number of training iterations
H_VALUES = [4]         # Forecasting horizons (can specify multiple: [2, 4, 8])
OVERWRITE = True       # True = retrain model, False = load existing model

# Select timeframe
TIMEFRAMES = {
    "H1": (mt5.TIMEFRAME_H1, "1h"),  # 1 hour
    # "H4": (mt5.TIMEFRAME_H4, "4h"),  # 4 hours
    # "D1": (mt5.TIMEFRAME_D1, "D"),   # 1 day
}
```

### 2. Model hyperparameters (in `src/trainer.py`)

When creating a `Trainer`, you can configure architectural parameters:

```python
trainer = Trainer(
    model_name="nhits",      # Model selection (currently only "nhits")
    input_size=32,            # Input window size
    h=4,                     # Forecasting horizon
    max_steps=10000,         # Number of training iterations
    freq="1h",               # Data frequency
    n_stacks=3,              # Number of stacks (default 3)
    n_blocks=1,              # Number of blocks per stack (default 1)
    model_path="models/...", # Path for saving/loading
    overwrite=True,          # Overwrite existing model
)
```

### 3. Run

```bash
python main.py
```

The script will automatically:
1. Load data from `data/raw/` (if files exist) or from MT5
2. Create/load model via `Trainer`
3. Train the model (if `OVERWRITE=True` or model doesn't exist)
4. Perform validation with sliding predictions
5. Save predictions to `data/predict/`
6. Display a graph with results

## Project Structure

```
N-HiTS/
├── main.py              # Main script (parameter configuration and execution)
├── src/
│   ├── trainer.py        # Wrapper for model selection and training management
│   ├── model.py          # Model class (training, prediction, validation)
│   ├── data.py           # Data loading (MT5 and CSV)
│   └── plot.py           # Results visualization
├── data/
│   ├── raw/              # Raw data (train/test CSV)
│   └── predict/          # Saved predictions
└── models/               # Saved trained models
```

## Usage Examples

### Forecasting BTCUSD for 4-hour horizon

```python
SYMBOL = "BTCUSD"
H_VALUES = [4]
TIMEFRAMES = {"H1": (mt5.TIMEFRAME_H1, "1h")}
```

### Forecasting XAU (gold) for multiple horizons

```python
SYMBOL = "XAU"
H_VALUES = [2, 4, 8]
TIMEFRAMES = {"H1": (mt5.TIMEFRAME_H1, "1h")}
```

### Using CSV data (without MT5)

1. Prepare CSV files:
   - `data/raw/BTCUSD_16385_train.csv`
   - `data/raw/BTCUSD_16385_test.csv`
   
2. CSV format:
   ```csv
   unique_id,ds,y
   BTCUSD,2023-01-01 00:00:00,42000.0
   BTCUSD,2023-01-01 01:00:00,42100.0
   ...
   ```

3. Run `python main.py` — data will be loaded from CSV automatically

## Results

After script execution:
- **Models** are saved in `models/{SYMBOL}_{TIMEFRAME}_h{h}/`
- **Predictions** are saved in `data/predict/{SYMBOL}_{TIMEFRAME}_h{h}.csv`
- **Graph** is displayed automatically (validation + predictions)

## Notes

- On first run, data will be loaded from MT5 (if installed) or you need to prepare CSV files
- Model training may take time depending on `MAX_STEPS` and data size
- Set `OVERWRITE=False` to use an already trained model without retraining
- For MT5 work, make sure the terminal is running and connected to an account
