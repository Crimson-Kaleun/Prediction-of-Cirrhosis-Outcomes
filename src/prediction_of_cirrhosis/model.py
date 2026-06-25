# src/prediction_of_cirrhosis/model.py
"""
Модуль для предсказания исходов цирроза печени.

Содержит класс My_Classifier_Model для обучения и предсказания с использованием CatBoost.
"""

import os
import sys
import json
import logging
import pickle
from pathlib import Path
from typing import Tuple, Optional, Union, List
from datetime import datetime

import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss
import wandb
from dotenv import load_dotenv

# Загружаем переменные окружения
load_dotenv()

# Настройка логирования
LOG_FILE = Path("./data/log_file.log")
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class My_Classifier_Model:
    """
    Класс для обучения и предсказания исходов цирроза печени.
    
    Использует градиентный бустинг CatBoost с поддержкой категориальных признаков.
    """
    
    def __init__(
        self,
        model_path: str = "./models/",
        categorical_features: Optional[List[str]] = None,
        numerical_features: Optional[List[str]] = None,
        target_column: str = "Status",
        id_column: str = "id",
        **kwargs
    ):
        """
        Инициализация модели.
        
        Args:
            model_path: Путь для сохранения/загрузки модели
            categorical_features: Список категориальных признаков
            numerical_features: Список числовых признаков
            target_column: Название целевой колонки
            id_column: Название колонки с ID
            **kwargs: Дополнительные параметры для CatBoost
        """
        self.model_path = Path(model_path)
        self.model_path.mkdir(parents=True, exist_ok=True)
        
        # Определяем признаки (если не указаны, используем стандартные)
        self.categorical_features = categorical_features or [
            'Drug', 'Sex', 'Ascites', 'Hepatomegaly', 'Spiders', 'Edema'
        ]
        self.numerical_features = numerical_features or [
            'N_Days', 'Age', 'Bilirubin', 'Cholesterol', 'Albumin',
            'Copper', 'Alk_Phos', 'SGOT', 'Tryglicerides', 'Platelets',
            'Prothrombin', 'Stage'
        ]
        
        self.target_column = target_column
        self.id_column = id_column
        
        # Параметры CatBoost по умолчанию
        default_params = {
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
        }
        
        # Объединяем с пользовательскими параметрами
        self.model_params = {**default_params, **kwargs}
        
        # Атрибуты для хранения состояния
        self.model = None
        self.classes_ = None
        self.feature_names_ = None
        self._is_fitted = False
        
        logger.info(f"Инициализирован My_Classifier_Model с параметрами: {self.model_params}")
    
    def _prepare_data(
        self,
        df: pd.DataFrame,
        train_df: Optional[pd.DataFrame] = None,
        for_prediction: bool = False
    ) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        Подготовка данных для CatBoost: заполнение пропусков и кодирование категорий.
        
        Args:
            df: DataFrame для подготовки
            train_df: Обучающий DataFrame для статистик (предотвращает data leakage)
            for_prediction: Флаг, указывающий, что данные для предсказания (без target)
            
        Returns:
            Кортеж (подготовленный DataFrame, целевая переменная или None)
        """
        logger.info("Начинаем подготовку данных...")
        
        # Создаем копию
        df_prepared = df.copy()
        
        # Если передан train_df, используем его для статистик
        ref_df = train_df if train_df is not None else df_prepared
        
        # Обрабатываем категориальные признаки
        for col in self.categorical_features:
            if col not in df_prepared.columns:
                logger.warning(f"Категориальный признак {col} отсутствует в данных")
                continue
                
            # Заполняем пропуски самой частой категорией
            most_frequent = ref_df[col].mode()[0]
            df_prepared[col] = df_prepared[col].fillna(most_frequent)
            
            # Преобразуем в строку (CatBoost требует строки для категорий)
            df_prepared[col] = df_prepared[col].astype(str)
            logger.debug(f"Признак {col}: пропуски заполнены значением '{most_frequent}'")
        
        # Обрабатываем числовые признаки
        for col in self.numerical_features:
            if col not in df_prepared.columns:
                logger.warning(f"Числовой признак {col} отсутствует в данных")
                continue
                
            # Заполняем пропуски медианой
            median_val = ref_df[col].median()
            df_prepared[col] = df_prepared[col].fillna(median_val)
            logger.debug(f"Признак {col}: пропуски заполнены медианой {median_val:.2f}")
        
        # Сохраняем названия признаков
        self.feature_names_ = [col for col in self.numerical_features + self.categorical_features 
                              if col in df_prepared.columns]
        
        # Если нужно, отделяем целевую переменную
        if not for_prediction and self.target_column in df_prepared.columns:
            y = df_prepared[self.target_column]
            X = df_prepared[self.feature_names_]
            logger.info(f"Данные подготовлены: {X.shape[0]} строк, {X.shape[1]} признаков")
            logger.info(f"Распределение классов: {y.value_counts().to_dict()}")
            return X, y
        else:
            X = df_prepared[self.feature_names_]
            logger.info(f"Данные для предсказания подготовлены: {X.shape[0]} строк, {X.shape[1]} признаков")
            return X, None
    
    def train(
        self,
        dataset_path: Union[str, Path],
        val_size: float = 0.2,
        use_cv: bool = True,
        n_folds: int = 5,
        save_artifacts: bool = True,
        log_to_wandb: bool = True
    ) -> float:
        """
        Обучение модели на данных из CSV файла.
        
        Args:
            dataset_path: Путь к CSV файлу с обучающими данными
            val_size: Размер валидационной выборки (если не используется CV)
            use_cv: Использовать кросс-валидацию
            n_folds: Количество фолдов для CV
            save_artifacts: Сохранять ли артефакты
            log_to_wandb: Логировать ли в WandB
            
        Returns:
            Значение log loss на валидации
        """
        logger.info(f"Начинаем обучение на данных: {dataset_path}")
        
        # Загружаем данные
        try:
            df = pd.read_csv(dataset_path)
            logger.info(f"Загружено {len(df)} строк данных")
        except Exception as e:
            logger.error(f"Ошибка загрузки данных: {e}")
            raise
        
        # Удаляем колонку ID (не нужна для обучения)
        if self.id_column in df.columns:
            df = df.drop(columns=[self.id_column])
            logger.info("Колонка ID удалена из данных")
        
        # Подготавливаем данные
        X, y = self._prepare_data(df, for_prediction=False)
        
        # Сохраняем классы
        self.classes_ = sorted(y.unique())
        logger.info(f"Целевые классы: {self.classes_}")
        
        # Индексы категориальных признаков для CatBoost
        cat_feature_indices = [X.columns.get_loc(col) for col in self.categorical_features 
                              if col in X.columns]
        
        # Обучение с кросс-валидацией или без
        if use_cv and len(X) > 100:
            logger.info(f"Используем {n_folds}-кратную кросс-валидацию")
            cv_scores = []
            
            skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
            
            for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
                logger.info(f"Fold {fold + 1}/{n_folds}")
                
                X_fold_train = X.iloc[train_idx]
                X_fold_val = X.iloc[val_idx]
                y_fold_train = y.iloc[train_idx]
                y_fold_val = y.iloc[val_idx]
                
                # Обучаем модель на фолде
                model_fold = CatBoostClassifier(**self.model_params)
                model_fold.fit(
                    X_fold_train, y_fold_train,
                    cat_features=cat_feature_indices,
                    eval_set=(X_fold_val, y_fold_val),
                    early_stopping_rounds=50,
                    verbose=0
                )
                
                # Оцениваем качество
                y_pred_fold = model_fold.predict_proba(X_fold_val)
                score = log_loss(y_fold_val, y_pred_fold)
                cv_scores.append(score)
                logger.info(f"Fold {fold + 1} Log Loss: {score:.4f}")
            
            avg_score = np.mean(cv_scores)
            std_score = np.std(cv_scores)
            logger.info(f"Средний Log Loss на CV: {avg_score:.4f} (+/- {std_score:.4f})")
            
        else:
            # Простое разбиение на train/val
            from sklearn.model_selection import train_test_split
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=val_size, random_state=42, stratify=y
            )
            logger.info(f"Разбиение данных: train={len(X_train)}, val={len(X_val)}")
            
            # Обучаем модель
            self.model = CatBoostClassifier(**self.model_params)
            self.model.fit(
                X_train, y_train,
                cat_features=cat_feature_indices,
                eval_set=(X_val, y_val),
                early_stopping_rounds=50,
                verbose=100
            )
            
            # Оцениваем качество
            y_pred_val = self.model.predict_proba(X_val)
            avg_score = log_loss(y_val, y_pred_val)
            logger.info(f"Log Loss на валидации: {avg_score:.4f}")
        
        # Обучаем финальную модель на всех данных
        logger.info("Обучаем финальную модель на всех данных...")
        self.model = CatBoostClassifier(**self.model_params)
        self.model.fit(
            X, y,
            cat_features=cat_feature_indices,
            verbose=100
        )
        self._is_fitted = True
        logger.info("Финальная модель обучена успешно!")
        
        # Сохраняем артефакты
        if save_artifacts:
            self._save_artifacts()
        
        # Логируем в WandB
        if log_to_wandb:
            self._log_to_wandb(avg_score, X, y)
        
        return avg_score
    
    def predict(
        self,
        dataset_path: Union[str, Path],
        save_results: bool = True
    ) -> pd.DataFrame:
        """
        Предсказание вероятностей для новых данных.
        
        Args:
            dataset_path: Путь к CSV файлу с тестовыми данными
            save_results: Сохранять ли результаты в CSV
            
        Returns:
            DataFrame с предсказаниями вероятностей для каждого класса
        """
        logger.info(f"Начинаем предсказание на данных: {dataset_path}")
        
        # Проверяем, что модель обучена
        if not self._is_fitted and self.model is None:
            # Пытаемся загрузить модель
            self._load_artifacts()
        
        if self.model is None:
            raise RuntimeError("Модель не обучена и не загружена. Вызовите train() или load()")
        
        # Загружаем данные
        try:
            df = pd.read_csv(dataset_path)
            logger.info(f"Загружено {len(df)} строк данных для предсказания")
        except Exception as e:
            logger.error(f"Ошибка загрузки данных: {e}")
            raise
        
        # Сохраняем ID
        ids = df[self.id_column] if self.id_column in df.columns else None
        
        # Подготавливаем данные
        X, _ = self._prepare_data(df, for_prediction=True)
        
        # Делаем предсказание
        logger.info("Выполняем предсказание...")
        pred_proba = self.model.predict_proba(X)
        logger.info(f"Предсказание выполнено: {pred_proba.shape}")
        
        # Создаем результат
        result_df = pd.DataFrame()
        if ids is not None:
            result_df[self.id_column] = ids
        
        # Добавляем вероятности для каждого класса
        for i, cls in enumerate(self.classes_):
            result_df[f'Status_{cls}'] = pred_proba[:, i]
        
        # Сохраняем результаты
        if save_results:
            result_path = Path("./data/results.csv")
            result_path.parent.mkdir(parents=True, exist_ok=True)
            result_df.to_csv(result_path, index=False)
            logger.info(f"Результаты сохранены в {result_path}")
        
        return result_df
    
    def _save_artifacts(self):
        """Сохранение модели и метаданных."""
        logger.info("Сохраняем артефакты модели...")
        
        # Сохраняем модель
        model_file = self.model_path / "model.cbm"
        self.model.save_model(str(model_file))
        logger.info(f"Модель сохранена в {model_file}")
        
        # Сохраняем метаданные
        metadata = {
            'classes': self.classes_,
            'feature_names': self.feature_names_,
            'categorical_features': self.categorical_features,
            'numerical_features': self.numerical_features,
            'model_params': self.model_params,
            'is_fitted': self._is_fitted,
            'timestamp': datetime.now().isoformat()
        }
        
        meta_file = self.model_path / "metadata.json"
        with open(meta_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Метаданные сохранены в {meta_file}")
    
    def _load_artifacts(self):
        """Загрузка модели и метаданных."""
        logger.info("Загружаем артефакты модели...")
        
        # Загружаем метаданные
        meta_file = self.model_path / "metadata.json"
        if not meta_file.exists():
            logger.error(f"Файл метаданных не найден: {meta_file}")
            raise FileNotFoundError(f"Metadata file not found: {meta_file}")
        
        with open(meta_file, 'r') as f:
            metadata = json.load(f)
        
        self.classes_ = metadata['classes']
        self.feature_names_ = metadata['feature_names']
        self.categorical_features = metadata['categorical_features']
        self.numerical_features = metadata['numerical_features']
        self.model_params = metadata['model_params']
        self._is_fitted = metadata['is_fitted']
        
        # Загружаем модель
        model_file = self.model_path / "model.cbm"
        if not model_file.exists():
            logger.error(f"Файл модели не найден: {model_file}")
            raise FileNotFoundError(f"Model file not found: {model_file}")
        
        self.model = CatBoostClassifier()
        self.model.load_model(str(model_file))
        logger.info("Модель и метаданные успешно загружены")
    
    def _log_to_wandb(self, score: float, X: pd.DataFrame, y: pd.Series):
        """
        Логирование в WandB.
        
        Args:
            score: Метрика log loss
            X: Признаки
            y: Целевая переменная
        """
        try:
            # Инициализируем WandB
            wandb.init(
                project="prediction-of-cirrhosis",
                name=f"catboost_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                config={
                    'model_params': self.model_params,
                    'classes': self.classes_,
                    'n_features': len(self.feature_names_),
                    'n_samples': len(X),
                    'score': score
                }
            )
            
            # Логируем важность признаков
            if self.model is not None:
                feature_importance = pd.DataFrame({
                    'feature': self.feature_names_,
                    'importance': self.model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                # Создаем таблицу для WandB
                table = wandb.Table(dataframe=feature_importance)
                wandb.log({
                    'feature_importance': wandb.plot.bar(
                        table, 'feature', 'importance',
                        title='Feature Importance'
                    )
                })
            
            # Сохраняем модель
            model_path = self.model_path / "model.cbm"
            wandb.save(str(model_path))
            
            # Завершаем логирование
            wandb.finish()
            logger.info("Данные залогированы в WandB")
            
        except Exception as e:
            logger.warning(f"Ошибка при логировании в WandB: {e}")
    
    def load(self, model_path: Optional[str] = None):
        """
        Загрузка ранее сохраненной модели.
        
        Args:
            model_path: Путь к директории с моделью (если None, используется self.model_path)
        """
        if model_path:
            self.model_path = Path(model_path)
        self._load_artifacts()
        return self

    def evaluate(self, dataset_path: Union[str, Path]) -> float:
        """
        Оценка модели на тестовых данных с известными ответами.
        
        Args:
            dataset_path: Путь к CSV с данными для оценки
            
        Returns:
            Значение log loss
        """
        logger.info(f"Оцениваем модель на данных: {dataset_path}")
        
        # Загружаем данные
        df = pd.read_csv(dataset_path)
        X, y = self._prepare_data(df, for_prediction=False)
        
        # Предсказываем
        pred_proba = self.model.predict_proba(X)
        
        # Вычисляем метрику
        score = log_loss(y, pred_proba)
        logger.info(f"Log Loss на тестовых данных: {score:.4f}")
        
        return score


# CLI интерфейс
if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Prediction of Cirrhosis Outcomes')
    subparsers = parser.add_subparsers(dest='command', help='Команды')
    
    # Команда train
    train_parser = subparsers.add_parser('train', help='Обучение модели')
    train_parser.add_argument('--dataset', required=True, help='Путь к файлу train.csv')
    train_parser.add_argument('--model-path', default='./models/', help='Путь для сохранения модели')
    train_parser.add_argument('--no-wandb', action='store_true', help='Отключить логирование в WandB')
    
    # Команда predict
    predict_parser = subparsers.add_parser('predict', help='Предсказание на новых данных')
    predict_parser.add_argument('--dataset', required=True, help='Путь к файлу test.csv')
    predict_parser.add_argument('--model-path', default='./models/', help='Путь к сохраненной модели')
    predict_parser.add_argument('--output', default='./data/results.csv', help='Путь для сохранения результатов')
    
    # Команда evaluate
    eval_parser = subparsers.add_parser('evaluate', help='Оценка модели на тестовых данных')
    eval_parser.add_argument('--dataset', required=True, help='Путь к файлу с тестовыми данными')
    eval_parser.add_argument('--model-path', default='./models/', help='Путь к сохраненной модели')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        model = My_Classifier_Model(model_path=args.model_path)
        model.train(
            dataset_path=args.dataset,
            log_to_wandb=not args.no_wandb
        )
        
    elif args.command == 'predict':
        model = My_Classifier_Model(model_path=args.model_path)
        model.load()
        results = model.predict(dataset_path=args.dataset)
        results.to_csv(args.output, index=False)
        print(f"Результаты сохранены в {args.output}")
        
    elif args.command == 'evaluate':
        model = My_Classifier_Model(model_path=args.model_path)
        model.load()
        score = model.evaluate(dataset_path=args.dataset)
        print(f"Log Loss: {score:.4f}")
        
    else:
        parser.print_help()