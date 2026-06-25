FROM python:3.9-slim

WORKDIR /app

# Устанавливаем Poetry
RUN pip install poetry

# Копируем файлы проекта
COPY pyproject.toml poetry.lock ./
COPY src/ ./src/

# Устанавливаем зависимости
RUN poetry config virtualenvs.create false && poetry install --no-dev

# Создаем необходимые директории
RUN mkdir -p /app/data /app/models

# Точка входа
ENTRYPOINT ["python", "-m", "prediction_of_cirrhosis.model"]
CMD ["--help"]