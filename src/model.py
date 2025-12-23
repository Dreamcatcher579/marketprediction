from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS
import numpy as np
import os
import pandas as pd
import json


def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


class Model:
    def __init__(self, model_name="nhits", input_size=120, h=4, max_steps=500, freq='D',
                 n_stacks=3, n_blocks=1):
        # Сохраняем параметры модели для последующего сохранения/загрузки
        self.model_name = model_name
        self.input_size = input_size
        self.h = h
        self.max_steps = max_steps
        self.freq = freq
        self.n_stacks = n_stacks
        self.n_blocks = n_blocks

        # Выбор архитектуры по имени (пока поддерживается только NHITS)
        if self.model_name == "nhits":
            self.model = NHITS(
                input_size=input_size,
                h=h,
                max_steps=max_steps,
                n_blocks=[n_blocks] * n_stacks,
                scaler_type="minmax",
                early_stop_patience_steps=50  # Early stopping для предотвращения переобучения
            )
        else:
            raise ValueError(f"Unsupported model_name: {model_name}")

        self.nf = NeuralForecast(
            models=[self.model],
            freq=freq
        )
        
        self.train_df = None
        self.val_df = None
        
        # Выводим параметры модели при инициализации
        print(f"Model initialized with parameters:")
        print(f"  input_size: {input_size}, h: {h}, max_steps: {max_steps}")
        print(f"  freq: {freq}, n_stacks: {n_stacks}, n_blocks: {n_blocks}")

    # ---- FIT ----
    def fit(self, train_df, val_df=None, val_size=None):
        """
        Обучает модель на train_df с валидацией и вычисляет метрики
        
        Args:
            train_df: обучающая выборка
            val_df: валидационная выборка (если None, то val_size используется для разделения train_df)
            val_size: размер валидационной выборки (количество точек или доля, если val_df не указан)
        """
        self.train_df = train_df.copy()
        
        print("\n" + "="*70)
        print(" " * 25 + "TRAINING STARTED")
        print("="*70)
        print("Note: Monitor train_loss and valid_loss during training.")
        print("If valid_loss increases while train_loss decreases, model is overfitting.")
        print("="*70 + "\n")
        
        # Если передан val_df отдельно, объединяем для обучения
        if val_df is not None:
            self.val_df = val_df.copy()
            # Объединяем train и validation для NeuralForecast
            combined_df = pd.concat([train_df, val_df], ignore_index=True)
            # val_size будет количество точек в val_df
            val_size = len(val_df)
            self.nf.fit(df=combined_df, val_size=val_size, verbose=True)
        else:
            # Используем val_size для разделения train_df
            self.nf.fit(df=train_df, val_size=val_size, verbose=True)
        
        # После обучения вычисляем финальные метрики на валидации
        self._compute_metrics()
        
        return self
    
    def _compute_metrics(self):
        """Вычисляет метрики RMSE и MAE на train и validation после обучения"""
        print("\n" + "="*70)
        print(" " * 20 + "FINAL METRICS AFTER TRAINING")
        print("="*70)
        
        # Метрики на обучающей выборке
        if self.train_df is not None and len(self.train_df) > self.input_size + self.h:
            try:
                # Используем последние input_size точек train для предсказания
                # Модель предскажет следующие h шагов
                train_for_pred = self.train_df.tail(self.input_size).copy()
                train_pred = self.nf.predict(train_for_pred)
                
                if 'NHITS' in train_pred.columns and len(train_pred) > 0:
                    # Берем следующие h точек после input_size из train для сравнения
                    # Но так как мы использовали tail, нужно взять последние h точек train
                    train_last_h = self.train_df.tail(self.h).copy()
                    
                    # Синхронизируем по датам
                    train_merged = pd.merge(
                        train_last_h[['ds', 'y']],
                        train_pred[['ds', 'NHITS']],
                        on='ds',
                        how='inner'
                    )
                    
                    if len(train_merged) > 0:
                        y_true = train_merged['y'].values
                        y_pred = train_merged['NHITS'].values
                    else:
                        # Если даты не совпадают, используем последние h точек по порядку
                        min_len = min(len(train_last_h), len(train_pred))
                        y_true = train_last_h['y'].values[:min_len]
                        y_pred = train_pred['NHITS'].values[:min_len]
                    
                    if len(y_true) > 0 and len(y_pred) > 0:
                        train_rmse = rmse(y_true, y_pred)
                        train_mae = mae(y_true, y_pred)
                        
                        print(f"\n>>> TRAIN METRICS <<<")
                        print(f"Train dataset size: {len(self.train_df)}")
                        print(f"Prediction horizon (h): {self.h}")
                        print(f"Points used for metrics: {len(y_true)}")
                        print(f"  TRAIN RMSE: {train_rmse:.6f}")
                        print(f"  TRAIN MAE:  {train_mae:.6f}")
            except Exception as e:
                print(f"ERROR computing train metrics: {e}")
        
        # Метрики на валидационной выборке
        if self.val_df is not None:
            try:
                # Используем последние input_size точек train для предсказания на валидацию
                train_for_pred = self.train_df.tail(self.input_size).copy()
                val_pred = self.nf.predict(train_for_pred)
                
                if 'NHITS' not in val_pred.columns or len(val_pred) == 0:
                    print("ERROR: No predictions generated for validation")
                    return
                
                # Берем первые h точек валидации для сравнения (так как предсказали h шагов)
                val_first_h = self.val_df.head(min(self.h, len(self.val_df))).copy()
                
                # Синхронизируем по датам если возможно
                val_merged = pd.merge(
                    val_first_h[['ds', 'y']],
                    val_pred[['ds', 'NHITS']],
                    on='ds',
                    how='inner'
                )
                
                if len(val_merged) > 0:
                    # Используем совпадающие даты
                    y_true = val_merged['y'].values
                    y_pred = val_merged['NHITS'].values
                else:
                    # Если даты не совпадают, используем первые h точек по порядку
                    min_len = min(len(val_first_h), len(val_pred))
                    y_true = val_first_h['y'].values[:min_len]
                    y_pred = val_pred['NHITS'].values[:min_len]
                
                if len(y_true) > 0 and len(y_pred) > 0:
                    val_rmse = rmse(y_true, y_pred)
                    val_mae = mae(y_true, y_pred)
                    
                    print(f"\n>>> VALIDATION METRICS <<<")
                    print(f"Validation dataset size: {len(self.val_df)}")
                    print(f"Prediction horizon (h): {self.h}")
                    print(f"Points used for metrics: {len(y_true)}")
                    print(f"  VALIDATION RMSE: {val_rmse:.6f}")
                    print(f"  VALIDATION MAE:  {val_mae:.6f}")
                else:
                    print("WARNING: Could not compute validation metrics - no matching data")
                    
            except Exception as e:
                print(f"ERROR computing validation metrics: {e}")
                import traceback
                traceback.print_exc()
        
        print("="*70 + "\n")

    # ---- PREDICT ----
    def predict(self, df):
        """Делает предсказание (для единичного инференса)"""
        return self.nf.predict(df)

    # ---- VALIDATE ----
    def validate(self, df_val, step_size=None, input_size=None):
        """
        Делает скользящие предсказания по всей валидационной выборке батчами
        
        Args:
            df_val: валидационная выборка
            step_size: шаг для скользящих предсказаний (если None, используется self.h)
            input_size: размер входного окна (если None, используется self.input_size)
            
        Returns:
            DataFrame с предсказаниями для всех точек валидации
        """
        if step_size is None:
            step_size = self.h
        if input_size is None:
            input_size = self.input_size
        
        print(f"\n>>> Running validation with sliding predictions <<<")
        print(f"Validation dataset size: {len(df_val)}")
        print(f"Input size: {input_size}, Step size: {step_size}, Prediction horizon (h): {self.h}")
        
        # Объединяем train и validation для получения контекста
        if self.train_df is not None:
            combined_df = pd.concat([self.train_df, df_val], ignore_index=True)
        else:
            combined_df = df_val.copy()
        
        train_len = len(self.train_df) if self.train_df is not None else 0
        
        # Собираем все окна для предсказания с уникальными идентификаторами
        # NeuralForecast может обрабатывать несколько временных рядов одновременно
        windows_data = []
        val_indices_map = {}  # Маппинг window_id -> val_idx
        
        start_idx = input_size
        end_idx = len(combined_df)
        
        print(f"Preparing prediction windows...")
        
        window_id = 0
        for i in range(start_idx, end_idx, step_size):
            # Берем input_size точек перед текущей позицией для предсказания
            window_start = max(0, i - input_size)
            window_end = i
            
            window_df = combined_df.iloc[window_start:window_end].copy()
            
            if len(window_df) < input_size:
                continue
            
            # Определяем позицию в валидации
            val_idx = i - train_len
            
            # Пропускаем, если мы еще не дошли до валидации
            if val_idx < 0:
                continue
            
            # Добавляем уникальный идентификатор для каждого окна
            window_df_copy = window_df.copy()
            if 'unique_id' in window_df_copy.columns:
                # Используем unique_id + window_id для создания уникальных идентификаторов
                window_df_copy['unique_id'] = window_df_copy['unique_id'].astype(str) + f'_window_{window_id}'
            else:
                window_df_copy['unique_id'] = f'window_{window_id}'
            
            windows_data.append(window_df_copy)
            val_indices_map[window_id] = val_idx
            window_id += 1
        
        if len(windows_data) == 0:
            print("ERROR: No valid windows for prediction")
            return pd.DataFrame()
        
        print(f"Making batch predictions for {len(windows_data)} windows (batch processing)...")
        
        # Объединяем все окна в один датафрейм для батч-обработки
        all_windows_df = pd.concat(windows_data, ignore_index=True)
        
        # Подавляем вывод для батч-предсказания
        import os
        import sys
        from contextlib import redirect_stdout, redirect_stderr
        from io import StringIO
        
        old_tqdm = os.environ.get('TQDM_DISABLE', None)
        os.environ['TQDM_DISABLE'] = '1'
        
        f_stdout = StringIO()
        f_stderr = StringIO()
        
        try:
            with redirect_stdout(f_stdout), redirect_stderr(f_stderr):
                # Делаем одно большое предсказание для всех окон
                all_preds = self.nf.predict(all_windows_df)
        finally:
            f_stdout.close()
            f_stderr.close()
            if old_tqdm is None:
                os.environ.pop('TQDM_DISABLE', None)
            else:
                os.environ['TQDM_DISABLE'] = old_tqdm
        
        print(f"Processing {len(all_preds)} predictions...")
        
        # Разделяем результаты обратно по окнам и синхронизируем с валидацией
        all_predictions = []
        
        for window_id, val_idx in val_indices_map.items():
            # Фильтруем предсказания для текущего окна
            # Ищем по точному совпадению unique_id, который заканчивается на _window_{window_id}
            window_suffix = f'_window_{window_id}'
            window_preds = all_preds[all_preds['unique_id'].str.endswith(window_suffix, na=False)].copy()
            
            if len(window_preds) == 0:
                continue
            
            # Берем первые h предсказаний
            pred_to_use = window_preds.head(min(self.h, len(window_preds))).copy()
            
            # Используем даты и unique_id из валидации для синхронизации
            if val_idx < len(df_val):
                val_end_idx = min(len(df_val), val_idx + len(pred_to_use))
                val_slice = df_val.iloc[val_idx:val_end_idx]
                val_dates = val_slice['ds'].values
                
                if len(val_dates) == len(pred_to_use):
                    pred_to_use['ds'] = val_dates
                    if 'unique_id' in val_slice.columns:
                        pred_to_use['unique_id'] = val_slice['unique_id'].values
                elif len(val_dates) > 0:
                    pred_to_use['ds'] = val_dates[:len(pred_to_use)]
                    if 'unique_id' in val_slice.columns:
                        pred_to_use['unique_id'] = val_slice['unique_id'].values[:len(pred_to_use)]
            
            all_predictions.append(pred_to_use)
        
        if len(all_predictions) == 0:
            print("ERROR: No predictions generated")
            return pd.DataFrame()
        
        # Объединяем все предсказания
        result_df = pd.concat(all_predictions, ignore_index=True)
        
        # Удаляем дубликаты по датам, оставляя последнее предсказание
        if 'ds' in result_df.columns:
            result_df = result_df.drop_duplicates(subset=['ds'], keep='last')
            result_df = result_df.sort_values('ds').reset_index(drop=True)
        
        # Убеждаемся, что есть нужные колонки
        if 'unique_id' not in result_df.columns and len(df_val) > 0:
            if 'unique_id' in df_val.columns:
                result_df['unique_id'] = df_val.iloc[0]['unique_id']
        
        print(f"Generated {len(result_df)} unique predictions")
        
        return result_df

    # ---- SAVE ----
    def save(self, path):
        """
        Сохраняет модель и все её параметры
        
        Args:
            path: путь для сохранения модели (директория)
        """
        # Создаем директорию если не существует
        os.makedirs(path, exist_ok=True)
        
        # Сохраняем NeuralForecast модель
        self.nf.save(path, overwrite=True)
        
        # Сохраняем параметры модели в JSON
        params = {
            'model_name': self.model_name,
            'input_size': self.input_size,
            'h': self.h,
            'max_steps': self.max_steps,
            'freq': self.freq,
            'n_stacks': self.n_stacks,
            'n_blocks': self.n_blocks
        }
        
        params_path = os.path.join(path, 'model_params.json')
        with open(params_path, 'w') as f:
            json.dump(params, f, indent=2)
        
        print(f"Model saved successfully to: {path}")
        print(f"Model parameters: {params}")

    # ---- LOAD ----
    @staticmethod
    def load(path):
        """
        Загружает сохраненную модель и восстанавливает все параметры
        
        Args:
            path: путь к сохраненной модели (директория)
            
        Returns:
            Model: загруженная модель, готовая для инференса
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model path does not exist: {path}")
        
        # Загружаем параметры модели
        params_path = os.path.join(path, 'model_params.json')
        if os.path.exists(params_path):
            with open(params_path, 'r') as f:
                params = json.load(f)
        else:
            # Если параметры не найдены, используем значения по умолчанию
            print("WARNING: model_params.json not found, using default parameters")
            params = {
                'model_name': 'nhits',
                'input_size': 120,
                'h': 4,
                'max_steps': 500,
                'freq': 'D',
                'n_stacks': 3,
                'n_blocks': 1
            }
        
        # Создаем экземпляр модели с загруженными параметрами
        m = Model(
            model_name=params.get('model_name', 'nhits'),
            input_size=params['input_size'],
            h=params['h'],
            max_steps=params['max_steps'],
            freq=params['freq'],
            n_stacks=params['n_stacks'],
            n_blocks=params['n_blocks']
        )
        
        # Загружаем обученную модель
        m.nf = NeuralForecast.load(path)
        
        # Восстанавливаем ссылку на модель из NeuralForecast
        if len(m.nf.models) > 0:
            m.model = m.nf.models[0]
        
        print(f"Model loaded successfully from: {path}")
        print(f"Model parameters: {params}")
        
        return m
