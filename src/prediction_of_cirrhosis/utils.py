# src/prediction_of_cirrhosis/utils.py
"""
Вспомогательные функции для проекта.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np


def setup_logging(log_file: Optional[str] = None, level: str = "INFO"):
    """
    Настройка логирования.
    
    Args:
        log_file: Путь к файлу лога
        level: Уровень логирования
    """
    log_level = getattr(logging, level.upper(), logging.INFO)
    
    handlers = [logging.StreamHandler(sys.stdout)]
    
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_path))
    
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )
    
    return logging.getLogger(__name__)


def validate_dataframe(
    df: pd.DataFrame,
    required_columns: list,
    name: str = "DataFrame"
) -> bool:
    """
    Проверка наличия необходимых колонок в DataFrame.
    
    Args:
        df: Проверяемый DataFrame
        required_columns: Список необходимых колонок
        name: Имя для логирования
        
    Returns:
        True если все колонки присутствуют
    """
    missing = [col for col in required_columns if col not in df.columns]
    
    if missing:
        logging.error(f"{name} отсутствуют колонки: {missing}")
        return False
    
    logging.info(f"{name} содержит все необходимые колонки")
    return True


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Расчет метрик качества.
    
    Args:
        y_true: Истинные значения
        y_pred: Предсказанные вероятности
        
    Returns:
        Словарь с метриками
    """
    from sklearn.metrics import log_loss, accuracy_score
    
    metrics = {
        'log_loss': log_loss(y_true, y_pred),
        'accuracy': accuracy_score(y_true, np.argmax(y_pred, axis=1))
    }
    
    return metrics


def load_data(file_path: str) -> pd.DataFrame:
    """
    Загрузка данных из CSV.
    
    Args:
        file_path: Путь к CSV файлу
        
    Returns:
        DataFrame с данными
    """
    try:
        df = pd.read_csv(file_path)
        logging.info(f"Данные загружены: {file_path}, строк: {len(df)}")
        return df
    except Exception as e:
        logging.error(f"Ошибка загрузки данных: {e}")
        raise