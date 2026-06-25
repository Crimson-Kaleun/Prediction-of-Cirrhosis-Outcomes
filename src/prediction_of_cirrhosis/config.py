# src/prediction_of_cirrhosis/config.py
"""
Конфигурация проекта.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Config:
    """Конфигурация для модели предсказания."""
    
    # Пути к данным
    data_dir: str = "./data/"
    model_dir: str = "./models/"
    log_file: str = "./data/log_file.log"
    
    # Колонки в данных
    id_column: str = "id"
    target_column: str = "Status"
    
    # Категориальные признаки
    categorical_features: List[str] = field(default_factory=lambda: [
        'Drug', 'Sex', 'Ascites', 'Hepatomegaly', 'Spiders', 'Edema'
    ])
    
    # Числовые признаки
    numerical_features: List[str] = field(default_factory=lambda: [
        'N_Days', 'Age', 'Bilirubin', 'Cholesterol', 'Albumin',
        'Copper', 'Alk_Phos', 'SGOT', 'Tryglicerides', 'Platelets',
        'Prothrombin', 'Stage'
    ])
    
    # Параметры модели
    model_params: dict = field(default_factory=lambda: {
        'iterations': 2000,
        'learning_rate': 0.03,
        'depth': 8,
        'l2_leaf_reg': 3,
        'border_count': 128,
        'loss_function': 'MultiClass',
        'eval_metric': 'MultiClass',
        'random_seed': 42,
        'verbose': 100,
        'task_type': 'CPU',
        'thread_count': -1
    })
    
    # WandB настройки
    wandb_project: str = "prediction-of-cirrhosis"
    wandb_entity: Optional[str] = None