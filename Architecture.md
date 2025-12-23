## System Architecture and Design

### 1. High-Level Overview

The project is a **time-series forecasting pipeline** for financial data (e.g., `BTCUSD`), built around:
- A **core model wrapper** (`Model`) using `neuralforecast` (currently NHITS).
- A **lightweight trainer/orchestrator** (`Trainer`) that selects and configures models, handles load/save.
- A **main script** (`main.py`) that owns data loading, training loops, validation, and visualization.
- Supporting modules for **data I/O** and **plotting**.

The goal is to keep:
- **Model logic** encapsulated in `Model`.
- **Model selection + persistence** in `Trainer`.
- **Workflow orchestration** (data → train → validate → plot) in `main.py`.

### 2. Components

#### 2.1 `Model` (`src/model.py`)
**Responsibility**: Encapsulate all interaction with `neuralforecast`:
- Holds architecture and training hyperparameters:
  - `model_name`, `input_size`, `h`, `max_steps`, `freq`, `n_stacks`, `n_blocks`.
- Wraps an underlying `BaseForecastModel` (currently NHITS) and `NeuralForecast` container.
- Public API:
  - `fit(train_df, val_df=None, val_size=None)`: training + final metrics (RMSE, MAE).
  - `predict(df)`: single inference.
  - `validate(df_val, step_size=None, input_size=None)`: sliding window validation, batch predictions across the validation set.
  - `save(path)`: save model weights and hyperparameters (`model_params.json`).
  - `load(path) @staticmethod`: restore model and `NeuralForecast` from disk.

**Design decisions**:
- `Model` is **agnostic to data source** and higher-level orchestration.
- All metric computation (train/val RMSE/MAE) lives inside `Model`, close to predictions.
- Saving/loading is centralized here, so any orchestrator (`Trainer`, CLI, scripts) uses the same format.

#### 2.2 `Trainer` (`src/trainer.py`)
**Responsibility**: Thin wrapper over `Model` for **model selection and persistence**, not data:
- Stores the configuration needed to build a `Model`:
  - `model_name`, `input_size`, `h`, `max_steps`, `freq`, `n_stacks`, `n_blocks`.
  - `model_path`, `overwrite`.
- Public API:
  - `get_model() -> Model`:
    - If `model_path` exists and `overwrite == False` → load via `Model.load`.
    - Else → instantiate a fresh `Model` using the stored hyperparameters.
  - `save_model(model: Model)`:
    - Save the given `Model` to `model_path` (if configured).

**Design decisions**:
- `Trainer` **does not know about dataframes**; it only handles model construction and persistence.
- All architecture branching is localized in `Trainer._build_model` (currently NHITS; later TCN, etc.).
- This keeps `main.py` simple and `Model` focused on ML logic.

#### 2.3 `data.py` (`src/data.py`)
**Responsibility**: Data I/O and basic preprocessing:
- `save_csv(df, path)` / `load_csv(path)`.
- `load_mt5_data(symbol, timeframe, n_bars, test_size=None)`:
  - Pulls OHLCV data from MetaTrader5, standardizes to columns: `unique_id`, `ds`, `y`.
  - Performs train/validation split if `test_size` is provided and saves to `data/raw`.
- `transform(df)`:
  - Placeholder hook for future feature engineering (log-returns, normalization, etc.).

**Design decisions**:
- Keep **data access** and **modeling** separated.
- Use a consistent long-format schema required by `neuralforecast`: `['unique_id', 'ds', 'y']`.
- Raw vs processed vs prediction paths are explicit (`data/raw`, `data/predict`).

#### 2.4 `plot.py` (`src/plot.py`)
**Responsibility**: Visualization of actual vs predicted series:
- `plot_tf(depth, dfs, title="", h_values=None)`:
  - Accepts a list of DataFrames: `[val_df, pred_h1, pred_h2, ...]`.
  - Aligns on timestamps, limits to last `depth` unique dates, plots with consistent colors and labels.

**Design decisions**:
- Plotting is purely **read-only**: it consumes prepared data and does not mutate state.
- The function is generic enough to handle multiple horizons and timeframes.

#### 2.5 `main.py`
**Responsibility**: End-to-end orchestration:
- Defines configuration:
  - `SYMBOL`, `INPUT_SIZE`, `MAX_STEPS`, `H_VALUES`, `OVERWRITE`, `TIMEFRAMES`.
- For each timeframe:
  1. **Load data**:
     - Use `load_csv` from `data/raw` when available.
     - Otherwise fetch from MT5 via `load_mt5_data` and persist.
  2. **For each horizon `h` in `H_VALUES`**:
     - Build `model_path` for this `(symbol, timeframe, h)`.
     - Instantiate `Trainer` with model config and `model_path`.
     - Get `Model` instance via `trainer.get_model()`.
     - If model needs (re)training (`OVERWRITE` or no saved model):
       - Call `model.fit(X, val_df=Y)`.
       - Persist via `trainer.save_model(model)`.
     - Run `model.validate(Y, ...)` to get sliding-window predictions.
  3. **Aggregate predictions** and call `plot_tf` to visualize validation + forecasts.

**Design decisions**:
- All **control flow and looping** over timeframes/horizons lives in `main.py`.
- `main.py` owns **data lifecycle** (fetch → cache → reuse).
- `Trainer` and `Model` are used as reusable building blocks; this structure can later be moved into a CLI or pipeline without changing the internals.

### 3. Data Flow

1. **Raw acquisition** (first run only):
   - `main.py` → `data.load_mt5_data` → MetaTrader5 → DataFrame with OHLC data.
   - Data transformed to `unique_id`, `ds`, `y`, split into train/test.
   - Saved to `data/raw/{SYMBOL}_{TIMEFRAME}_train.csv` and `_test.csv`.

2. **Subsequent runs**:
   - `main.py` → `data.load_csv` → existing CSVs from `data/raw`.

3. **Model lifecycle**:
   - `main.py` → `Trainer.get_model()`:
     - Loads from disk if allowed, else constructs new `Model`.
   - `Model.fit` trains using `NeuralForecast` and computes metrics.
   - `Trainer.save_model(model)` persists neuralforecast artifacts + JSON params.

4. **Validation & predictions**:
   - `main.py` → `Model.validate`:
     - Performs sliding-window prediction over validation set.
   - Predictions saved to `data/predict/{SYMBOL}_{TF}_h{h}.csv` (optional, via `data.save_csv`).

5. **Visualization**:
   - `main.py` → `plot.plot_tf` with `[Y, pred_h1, pred_h2, ...]`.

### 4. Key Design Decisions

- **Separation of Concerns**
  - `Model`: ML logic and metrics.
  - `Trainer`: model selection + persistence.
  - `main.py`: orchestration and data flow.
  - `data.py` / `plot.py`: I/O and visualization.

- **Extensibility for Multiple Models**
  - `Trainer._build_model` is the central switch on `model_name`.
  - Adding a new architecture (e.g., `tcn`) only requires:
    - Implementing its branch in `Model`/`Trainer`.
    - Optionally extending configuration in `main.py`.

- **Reproducibility & Portability**
  - All configs needed to reconstruct a model are saved in `model_params.json`.
  - `Model.load` is symmetric to `Model.save`, so models can be reused across runs or environments.

- **Performance Considerations**
  - `validate` uses a **batched sliding-window** approach rather than many small calls.
  - Early stopping is enabled in NHITS (`early_stop_patience_steps`) to prevent overfitting and excessive training.

### 5. Future Enhancements

- Add more architectures (`tcn`, transformers) behind the same `Trainer`/`Model` interface.
- Introduce a configuration file (YAML/JSON) or CLI arguments to avoid hardcoding in `main.py`.
- Implement real `transform(df)` with normalization, feature generation, and inverse transforms for metrics.
- Add richer logging/monitoring (tensorboard or custom dashboards) and more evaluation metrics.

## UML Diagrams

### Class Diagram
```mermaid
classDiagram
    direction LR

    class Model{
        +fit(train_df, val_df=None, val_size=None)
        +predict(df)
        +validate(df_val, step_size=None, input_size=None)
        +save(path)
        +load(path) static
        -_compute_metrics()
        -model_name: str
        -input_size: int
        -h: int
        -max_steps: int
        -freq: str
        -n_stacks: int
        -n_blocks: int
        -model: BaseForecastModel
        -nf: NeuralForecast
    }

    class Trainer{
        +get_model() Model
        +save_model(model)
        -model_name: str
        -input_size: int
        -h: int
        -max_steps: int
        -freq: str
        -n_stacks: int
        -n_blocks: int
        -model_path: str|None
        -overwrite: bool
    }

    class data_py{
        +save_csv(df, path)
        +load_csv(path)
        +transform(df)
        +load_mt5_data(symbol, timeframe, n_bars, test_size=None)
    }

    class plot_py{
        +plot_tf(depth, dfs, title="", h_values=None)
    }

    class main_py{
        +orchestrates data load
        +builds Trainer
        +trains/validates models
        +plots results
    }

    main_py --> Trainer : create/use
    Trainer --> Model : instantiate/load
    main_py --> data_py : load/save data
    main_py --> plot_py : visualize
    NeuralForecast <|-- Model : composition
    NHITS <|-- Model : wraps (current)
```

### Sequence Diagram
```mermaid
sequenceDiagram
    participant Main
    participant Data as data.py
    participant Trainer
    participant Model
    participant Plot as plot.py

    Main->>Data: load_csv(train/test) or load_mt5_data()
    Main->>Trainer: new Trainer(cfg)
    Main->>Trainer: get_model()
    alt model exists and overwrite==False
        Trainer->>Model: load(model_path)
    else
        Trainer->>Model: init(model_name, hyperparams)
    end
    Main->>Model: fit(train_df, val_df)
    Main->>Trainer: save_model(model) (if path set)
    Main->>Model: validate(val_df, step_size=max(H_VALUES))
    Model-->>Main: preds
    Main->>Data: save_csv(preds, data/predict)
    Main->>Plot: plot_tf([val_df, preds], h_values)
```

### System Flow Diagram
```mermaid
flowchart LR
    user([User])
    pipeline([Automation/Pipeline])

    subgraph System
        main[(main.py)]
        trainer[(trainer.py)]
        model[(Model)]
        data[(data.py)]
        plot[(plot.py)]
    end

    user --> main
    pipeline --> main

    main --> data
    main --> trainer
    trainer --> model
    main --> plot
```