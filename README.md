# Prediction of Cirrhosis Outcomes

Предсказание исходов цирроза печени на основе клинических данных.

## 🚀 Быстрый старт

### Установка

```bash
# Клонируем репозиторий
git clone https://github.com/yourusername/Prediction-of-Cirrhosis.git
cd Prediction-of-Cirrhosis

# Устанавливаем зависимости через Poetry
poetry install

# Или устанавливаем .whl файл
pip install dist/prediction_of_cirrhosis-0.1.0-py3-none-any.whl
```

### Предсказание
```bash
# Через Poetry
poetry run python -m prediction_of_cirrhosis.model predict --dataset=./data/test.csv

# Или через CLI после установки
prediction-of-cirrhosis predict --dataset=./data/test.csv
```

## Оценка модели
```bash
poetry run python -m prediction_of_cirrhosis.model evaluate --dataset=./data/validation.csv
```

## Оценка влияния параметра на ответ

<img width="512" height="318" alt="Метрики предсказания печени" src="https://github.com/user-attachments/assets/11607fdf-a22a-44e6-93a5-d1f3d94cf2b5" />

https://wandb.ai/exorcist-tsu/prediction-of-cirrhosis

---

## Grades (Предварительно))

### 4.1 Data Science Part

| Points | Log Loss       | Description      |
|--------|----------------|------------------|
| 0      | > 0.55         |                  |
| 20     | (0.45; 0.55]   | Good Baseline    |
| 5      | (0.40; 0.45]   | Close to SOTA    |
| 5      | ≤ 0.40         | SOTA?            |
| 20+5+5= 30      | 0.38008         | MyPoints           |

**Total: 30 points**

### 4.2 MLOps Part

| Points | Bulletpoint                                | Description                                                                                                                                                                                                                                                                                         |
|--------|--------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 15/15     | `model.py`                                 | model.py по адресу src/prediction_of_cirrhosis                                                                                                                                                                                         |
| 5/5      | Code quality                               | ООП. Основные функции в классе  My_Classifier_Model                                                                                                                                                              |
| 5/5      | Poetry or UV usage | Использовал Poetry  |
| 5/5      | Logging                                    | Логирование по пути ./data/log_file.log                                                                                    |
| 5/15     | ClearML usage                              | Использовал WanDb. https://wandb.ai/exorcist-tsu/prediction-of-cirrhosis |
| 10/10     | Optuna usage                               | Использовал Optuna в качестве помощника для нахождения гиперпараметров для Catboost. |
| 5/5      | Log Final Train / Test dataset  | Загрузил датасет на WanDb     |
| 5/5      | Log Best Performance Model      | Загрузил модель на WanDb                                                              |
| 1/5      | Git workflow                               | Поскольку вся подготовительная работа была завершена в kaggle блокноте, то вся работа сделана оперативно и коммитов много не потребовалось. Однако сам подход к ведению git правильный - вся основная работа ведется в ветке dev, которая уже вдальнейшем вливается в main             |
| 56/70     | All                                 | Сделано  


**Total: 56 points**

**All: 86 points**

---

