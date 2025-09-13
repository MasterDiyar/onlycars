import streamlit as st
from PIL import Image
import torch
import torchvision.transforms as transforms
import os

from src.model import CarConditionClassifier
from src.config import MODEL_PATH


# --- Загрузка модели ---
@st.cache_resource
def load_model():
    """Загружает обученную модель."""
    model = CarConditionClassifier()
    if not os.path.exists(MODEL_PATH):
        return None  # Возвращаем None, если файл не найден
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu'))
    model.eval()
    return model


model = load_model()

# --- Трансформации для изображения ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# --- Интерфейс приложения ---
st.set_page_config(page_title="Анализатор состояния авто", layout="wide")
st.title("🚗 Определитель состояния автомобиля")

if model is None:
    st.error(
        f"**Файл модели не найден!** "
        f"Пожалуйста, сначала запустите обучение с помощью команды: `python train.py`"
    )
else:
    st.write("Загрузите фотографию автомобиля, чтобы получить предсказание.")

    uploaded_file = st.file_uploader("Выберите изображение...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')

        st.image(image, caption='Загруженное изображение', use_column_width=True)
        st.write("")
        st.write("Анализируем...")

        # --- Предсказание ---
        img_tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            prob_dirty, prob_damaged = model(img_tensor)

        prob_dirty = prob_dirty.item()
        prob_damaged = prob_damaged.item()

        # --- Вывод результата ---
        st.subheader("Результаты анализа:")

        col1, col2 = st.columns(2)

        with col1:
            clean_status = "Грязный" if prob_dirty > 0.5 else "Чистый"
            st.metric(
                label="Состояние чистоты",
                value=clean_status,
                delta=f"{prob_dirty:.1%} вероятность 'грязный'",
                delta_color="inverse" if clean_status == "Грязный" else "normal"
            )

        with col2:
            damage_status = "Поврежденный" if prob_damaged > 0.5 else "Целый"
            st.metric(
                label="Состояние целостности",
                value=damage_status,
                delta=f"{prob_damaged:.1%} вероятность 'поврежденный'",
                delta_color="inverse" if damage_status == "Поврежденный" else "normal"
            )