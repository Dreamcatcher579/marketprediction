import matplotlib.pyplot as plt
import pandas as pd

COLORS = [
    'red',    # validation (реальные данные)
    'blue',   # pred h2
    'orange', # pred h4
    'green',  # pred h8
]

LABELS = [
    'Train',
    'Validation',
    'Prediction h2',
    'Prediction h4',
    'Prediction h8',
]


def plot_tf(depth, dfs, title="", h_values=None):
    """
    dfs = [
        df_train,
        df_valid,
        pred_h1,
        pred_h2,
        ...
    ]
    depth — размер временного окна (количество последних уникальных дат)
    h_values — список значений h для предсказаний (например, [2, 4, 8])
    """
    plt.figure(figsize=(15, 7))

    # Собираем все уникальные даты из всех датафреймов
    all_dates = set()
    
    for df in dfs:
        if df is None or 'ds' not in df.columns:
            continue
        all_dates.update(df['ds'].values)
    
    if not all_dates:
        return
    
    # Сортируем даты и берем последние depth уникальных дат
    sorted_dates = sorted(all_dates)
    if depth and depth > 0:
        window_dates = set(sorted_dates[-depth:])
    else:
        window_dates = set(sorted_dates)
    
    # Для каждого датафрейма фильтруем данные, попадающие в окно
    for i, df in enumerate(dfs):
        if df is None:
            continue
        
        # Определяем колонку с данными
        y_col = "y"
        if "NHITS" in df.columns:
            y_col = "NHITS"
        
        # Фильтруем только те строки, которые попадают в временное окно
        df_filtered = df[df['ds'].isin(window_dates)].copy()
        
        if len(df_filtered) == 0:
            continue
        
        # Сортируем по дате для правильного отображения
        df_filtered = df_filtered.sort_values('ds').reset_index(drop=True)
        
        color_idx = i % len(COLORS)
        
        # Формируем метку в зависимости от индекса
        if i == 0:
            # Первый элемент - это валидация (реальные данные)
            label = 'Validation'
        else:
            # Остальные элементы - предсказания
            if h_values and (i - 1) < len(h_values):
                h_val = h_values[i - 1]
                label = f'Prediction h{h_val}'
            else:
                # Fallback на старые метки
                label = LABELS[color_idx] if color_idx < len(LABELS) else f"Series {i + 1}"
        
        plt.plot(
            df_filtered['ds'],
            df_filtered[y_col],
            color=COLORS[color_idx],
            linewidth=2,
            label=label,
            marker='o' if i >= 1 else None,  # маркеры для предсказаний (i>=1, так как i=0 это валидация)
            markersize=3 if i >= 1 else None
        )

    plt.title(title)
    plt.xlabel('Date')
    plt.ylabel('Value')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()
