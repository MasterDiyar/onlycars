import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import torch.optim as optim
from sklearn.metrics import f1_score

# Импортируем наши модули
from src.model import CarConditionClassifier
from src.dataset import CarDataset
from src.config import *


def main():
    print("--- Начало процесса обучения ---")

    # 1. Подготовка данных
    df = pd.read_csv(ANNOTATIONS_FILE)
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = CarDataset(train_df, DATA_DIR, transform=transform)
    val_dataset = CarDataset(val_df, DATA_DIR, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Размер обучающей выборки: {len(train_dataset)}")
    print(f"Размер валидационной выборки: {len(val_dataset)}")

    # 2. Инициализация модели, лосса и оптимизатора
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Используемое устройство: {device}")

    model = CarConditionClassifier().to(device)
    loss_fn_clean = torch.nn.BCELoss()
    loss_fn_damage = torch.nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_f1 = 0.0

    # 3. Цикл обучения
    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0
        for images, labels_clean, labels_damage in train_loader:
            images, labels_clean, labels_damage = images.to(device), labels_clean.to(device), labels_damage.to(device)

            optimizer.zero_grad()

            pred_clean, pred_damage = model(images)

            loss_clean = loss_fn_clean(pred_clean, labels_clean)
            loss_damage = loss_fn_damage(pred_damage, labels_damage)
            total_loss = loss_clean + loss_damage

            total_loss.backward()
            optimizer.step()

            total_train_loss += total_loss.item()

        # Валидация
        model.eval()
        all_preds_clean, all_labels_clean = [], []
        all_preds_damage, all_labels_damage = [], []

        with torch.no_grad():
            for images, labels_clean, labels_damage in val_loader:
                images, labels_clean, labels_damage = images.to(device), labels_clean.to(device), labels_damage.to(
                    device)
                pred_clean, pred_damage = model(images)

                all_preds_clean.extend((pred_clean > 0.5).cpu().numpy())
                all_labels_clean.extend(labels_clean.cpu().numpy())
                all_preds_damage.extend((pred_damage > 0.5).cpu().numpy())
                all_labels_damage.extend(labels_damage.cpu().numpy())

        f1_clean = f1_score(all_labels_clean, all_preds_clean)
        f1_damage = f1_score(all_labels_damage, all_preds_damage)
        avg_f1 = (f1_clean + f1_damage) / 2

        print(
            f"Эпоха {epoch + 1}/{EPOCHS} | Train Loss: {total_train_loss / len(train_loader):.4f} | F1 Clean: {f1_clean:.4f} | F1 Damage: {f1_damage:.4f}")

        if avg_f1 > best_f1:
            best_f1 = avg_f1
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"Модель сохранена! Лучший средний F1-score: {best_f1:.4f}")

    print("--- Обучение завершено ---")


if __name__ == "__main__":
    main()