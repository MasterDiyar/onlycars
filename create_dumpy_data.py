import os
import numpy as np
import pandas as pd
from PIL import Image

# --- Конфигурация ---
NUM_IMAGES = 200
IMG_SIZE = (224, 224)
DATA_DIR = "data"
IMAGE_DIR = os.path.join(DATA_DIR, "images")
ANNOTATIONS_FILE = os.path.join(DATA_DIR, "annotations.csv")


def create_dummy_data():
    """Создает набор данных с имитацией чистых/грязных и целых/битых машин."""
    print("Создание тестовых данных...")

    # Создаем папки, если их нет
    os.makedirs(IMAGE_DIR, exist_ok=True)

    metadata = []

    for i in range(NUM_IMAGES):
        filename = f"car_{i}.png"
        filepath = os.path.join(IMAGE_DIR, filename)

        # Генерируем случайные метки
        is_dirty = np.random.choice([0, 1])
        is_damaged = np.random.choice([0, 1])

        # Создаем базовое изображение (серая машина)
        base_color = np.array([128, 128, 128], dtype=np.uint8)
        image_array = np.full((IMG_SIZE[1], IMG_SIZE[0], 3), base_color, dtype=np.uint8)

        # Добавляем "эффекты"
        if is_dirty:
            # "Грязь" - коричневатый шум
            noise = np.random.randint(0, 40, size=image_array.shape, dtype=np.uint8)
            dirt_color = np.array([90, 70, 50], dtype=np.uint8)
            image_array = np.clip(image_array + noise + dirt_color - 60, 0, 255).astype(np.uint8)

        if is_damaged:
            # "Царапина" - черная диагональная линия
            start_y = np.random.randint(20, IMG_SIZE[1] - 80)
            end_y = start_y + np.random.randint(40, 60)
            for y in range(start_y, end_y):
                x = int((y / IMG_SIZE[1]) * IMG_SIZE[0]) + np.random.randint(-5, 5)
                if 0 <= x < IMG_SIZE[0]:
                    image_array[y:y + 2, x:x + 2] = [10, 10, 10]  # Черный цвет

        img = Image.fromarray(image_array)
        img.save(filepath)

        metadata.append([filename, is_dirty, is_damaged])

    # Сохраняем CSV файл с разметкой
    df = pd.DataFrame(metadata, columns=["image_path", "is_dirty", "is_damaged"])
    df.to_csv(ANNOTATIONS_FILE, index=False)

    print(f"Данные успешно созданы! {NUM_IMAGES} изображений в папке '{IMAGE_DIR}'")
    print(f"Файл с разметкой сохранен: '{ANNOTATIONS_FILE}'")


if __name__ == "__main__":
    create_dummy_data()