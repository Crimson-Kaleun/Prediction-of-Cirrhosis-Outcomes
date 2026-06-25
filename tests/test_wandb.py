# test_wandb.py
"""
Тестовый скрипт для проверки подключения к WandB.
Запустите его, чтобы убедиться, что WandB работает корректно.
"""

import wandb
import random
import time
import os
from dotenv import load_dotenv

# Загружаем переменные окружения
load_dotenv()

def test_wandb_connection():
    """
    Тестирование подключения к WandB с созданием простого эксперимента.
    """
    print("🔍 Проверяем подключение к WandB...")
    
    # Проверяем наличие API ключа
    api_key = os.getenv("WANDB_API_KEY")
    if not api_key:
        print("❌ WANDB_API_KEY не найден в .env файле!")
        print("📝 Создайте файл .env с содержимым:")
        print("WANDB_API_KEY=your_api_key_here")
        print("WANDB_ENTITY=your_username")
        print("WANDB_PROJECT=test-project")
        return False
    
    print(f"✅ API ключ найден (первые 10 символов: {api_key[:10]}...)")
    
    # Получаем настройки
    entity = os.getenv("WANDB_ENTITY", "exorcist")
    project = os.getenv("WANDB_PROJECT", "test-project")
    
    print(f"📊 Будет использован проект: {entity}/{project}")
    
    try:
        # Инициализируем WandB
        print("🔄 Инициализация WandB...")
        
        run = wandb.init(
            project=project,
            name=f"test_run_{int(time.time())}",
            config={
                "test_param_1": 42,
                "test_param_2": "hello_world",
                "test_param_3": 3.14
            },
            tags=["test", "connection-check"]
        )
        
        print(f"✅ WandB инициализирован! Run ID: {run.id}")
        print(f"🔗 Ссылка: {run.get_url()}")
        
        # Логируем тестовые метрики
        print("📈 Логируем тестовые метрики...")
        for step in range(10):
            # Симулируем обучение
            loss = 1.0 / (step + 1) + random.random() * 0.1
            accuracy = 0.5 + (step / 20) + random.random() * 0.05
            
            wandb.log({
                "loss": loss,
                "accuracy": accuracy,
                "step": step
            })
            
            time.sleep(0.5)
            print(f"  Шаг {step}: loss={loss:.4f}, accuracy={accuracy:.4f}")
        
        # Логируем простой график
        print("📊 Логируем тестовый график...")
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(8, 4))
        plt.plot(range(10), [1.0/(i+1) for i in range(10)], 'r-', label='loss')
        plt.plot(range(10), [0.5 + i/20 for i in range(10)], 'b-', label='accuracy')
        plt.xlabel('Step')
        plt.ylabel('Value')
        plt.legend()
        plt.title('Test Metrics')
        
        wandb.log({"test_plot": wandb.Image(plt)})
        plt.close()
        
        # Логируем простую таблицу
        print("📊 Логируем тестовую таблицу...")
        table_data = [
            ["param", "value"],
            ["learning_rate", 0.01],
            ["batch_size", 32],
            ["epochs", 100]
        ]
        table = wandb.Table(data=table_data, columns=["Parameter", "Value"])
        wandb.log({"test_table": table})
        
        # Завершаем run
        wandb.finish()
        
        print("\n✅ Тест успешно завершен!")
        print(f"🔗 Проверьте результаты в браузере: {run.get_url()}")
        print("⏳ Данные могут появиться на сайте через 1-2 минуты")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка при работе с WandB: {e}")
        print("\n💡 Возможные решения:")
        print("1. Проверьте корректность WANDB_API_KEY")
        print("2. Убедитесь, что у вас есть интернет-соединение")
        print("3. Проверьте, что вы зарегистрированы на wandb.ai")
        return False


def test_wandb_artifact():
    """
    Тестирование логирования артефактов в WandB.
    """
    print("\n📦 Тестируем логирование артефактов...")
    
    try:
        # Создаем временный файл для логирования
        test_file = "test_artifact.txt"
        with open(test_file, "w") as f:
            f.write("Тестовый артефакт для проверки WandB\n")
            f.write(f"Время создания: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("Этот файл был загружен для теста подключения.")
        
        # Инициализируем WandB
        with wandb.init(
            project=os.getenv("WANDB_PROJECT", "test-project"),
            entity=os.getenv("WANDB_ENTITY", "anonymous"),
            name=f"test_artifact_{int(time.time())}",
            tags=["test", "artifact"]
        ) as run:
            
            # Логируем артефакт
            artifact = wandb.Artifact(
                name="test_artifact",
                type="test_data"
            )
            
            artifact.add_file(test_file)
            run.log_artifact(artifact)
            
            print(f"✅ Артефакт залогирован! Run ID: {run.id}")
            print(f"🔗 Ссылка: {run.get_url()}")
        
        # Удаляем временный файл
        os.remove(test_file)
        print("🧹 Временный файл удален")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка при логировании артефакта: {e}")
        return False


if __name__ == "__main__":
    print("🚀 Запуск теста WandB\n")
    print("=" * 50)
    
    # Тест 1: Подключение и логирование
    success = test_wandb_connection()
    
    if success:
        # Тест 2: Логирование артефактов
        test_wandb_artifact()
    
    print("\n" + "=" * 50)
    print("✅ Все тесты завершены!")
    print("\n📝 Советы:")
    print("1. Перейдите на сайт wandb.ai и войдите в свой аккаунт")
    print("2. Найдите проект с именем test-project")
    print("3. Там должны появиться два запуска: test_run_* и test_artifact_*")
    print("4. Если ничего не видно, обновите страницу через 1-2 минуты")