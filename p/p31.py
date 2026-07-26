# -*- coding: utf-8 -*-
"""
P30_full: ТЕКСТОВЫЙ КЛАССИФИКАТОР + ИНФЕРЕНС
===============================================

Используем предобученный SentenceTransformer для эмбеддингов,
PopulationLayer для преобразования в состояние,
и линейный readout для классификации.

После обучения можно подавать новые вопросы и получать категорию и State.
"""

import subprocess
import sys
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import json

# ============================================================
# 1. УСТАНОВКА sentence-transformers (если отсутствует)
# ============================================================
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("Устанавливаем sentence-transformers...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "sentence-transformers"])
    from sentence_transformers import SentenceTransformer

# ============================================================
# 2. ГЛОБАЛЬНЫЕ НАСТРОЙКИ
# ============================================================
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

EMBEDDING_DIM = 384   # all-MiniLM-L6-v2
N_NODES = 64
N_CLASSES = 6
EPOCHS = 200
LR = 0.01
BATCH_SIZE = 32
MODEL_PATH = "text_classifier_population.pt"

# ============================================================
# 3. ДАННЫЕ: ВОПРОСЫ И КАТЕГОРИИ
# ============================================================
questions = [
    # Категория 0: личные
    "Как дела?", "Что нового?", "Как настроение?", "Как твои дела?",
    # Категория 1: погода
    "Какая погода сегодня?", "Будет ли дождь?", "Сколько градусов на улице?",
    "Когда будет тепло?",
    # Категория 2: время
    "Который час?", "Сколько времени?", "Во сколько начало?",
    "Когда закончится?",
    # Категория 3: местоположение
    "Где находится музей?", "Как пройти к вокзалу?", "Где ближайшая аптека?",
    "Как добраться до центра?",
    # Категория 4: наука
    "Что такое ИИ?", "Как работает нейросеть?", "Что такое глубокое обучение?",
    "Объясни квантовую физику",
    # Категория 5: новости
    "Что случилось сегодня?", "Главные новости дня?", "Что произошло в мире?",
    "Расскажи последние события"
]
categories = [
    0,0,0,0,
    1,1,1,1,
    2,2,2,2,
    3,3,3,3,
    4,4,4,4,
    5,5,5,5
]

# Имена категорий для вывода
CAT_NAMES = {
    0: "Личные вопросы",
    1: "Погода",
    2: "Время",
    3: "Местоположение",
    4: "Наука",
    5: "Новости"
}

# ============================================================
# 4. ЗАГРУЗКА ЭМБЕДДИНГОВ
# ============================================================
print("Загрузка модели эмбеддингов...")
encoder = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = encoder.encode(questions, convert_to_numpy=True, show_progress_bar=True)
X = torch.tensor(embeddings, dtype=torch.float32)
y = torch.tensor(categories, dtype=torch.long)

print(f"Форма эмбеддингов: {X.shape}")
print(f"Метки: {y.shape}")

# Разделим на train / test (80/20)
n = len(X)
indices = torch.randperm(n)
train_idx = indices[:int(0.8*n)]
test_idx = indices[int(0.8*n):]

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

# ============================================================
# 5. ОПРЕДЕЛЕНИЕ МОДЕЛИ (PopulationLayer + классификатор)
# ============================================================
class PopulationLayer(nn.Module):
    def __init__(self, input_dim, n_nodes, init_centers=None):
        super().__init__()
        self.input_dim = input_dim
        self.n_nodes = n_nodes
        if init_centers is not None:
            if isinstance(init_centers, torch.Tensor):
                centers_data = init_centers.detach().clone().float()
            else:
                centers_data = torch.tensor(init_centers, dtype=torch.float32)
            self.centers = nn.Parameter(centers_data)
        else:
            self.centers = nn.Parameter(torch.randn(n_nodes, input_dim) * 0.3)
        self.log_sigma = nn.Parameter(torch.zeros(n_nodes))

    def forward(self, z):
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)  # (B, N, D)
        dist_sq = (diff ** 2).sum(dim=2)                   # (B, N)
        sigma = torch.exp(self.log_sigma).unsqueeze(0) + 1e-6
        response = torch.exp(-dist_sq / (2 * sigma ** 2))
        return response


class TextClassifier(nn.Module):
    def __init__(self, embedding_dim, n_nodes, n_classes):
        super().__init__()
        self.population = PopulationLayer(embedding_dim, n_nodes)
        self.dropout = nn.Dropout(0.1)
        self.fc = nn.Linear(n_nodes, n_classes)

    def forward(self, x):
        state = self.population(x)       # (B, n_nodes)
        state = self.dropout(state)
        logits = self.fc(state)
        return logits, state


# ============================================================
# 6. ОБУЧЕНИЕ
# ============================================================
def train():
    model = TextClassifier(EMBEDDING_DIM, N_NODES, N_CLASSES).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0

    print("\nНачало обучения...")
    for epoch in range(1, EPOCHS+1):
        model.train()
        total_loss = 0
        correct_train = 0
        total_train = 0

        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            logits, _ = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x_batch.size(0)
            _, pred = logits.max(1)
            correct_train += (pred == y_batch).sum().item()
            total_train += y_batch.size(0)

        train_acc = correct_train / total_train
        train_loss = total_loss / total_train

        # Валидация
        model.eval()
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for x_batch, y_batch in test_loader:
                x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
                logits, _ = model(x_batch)
                _, pred = logits.max(1)
                correct_val += (pred == y_batch).sum().item()
                total_val += y_batch.size(0)
        val_acc = correct_val / total_val

        if (epoch) % 20 == 0:
            print(f"Epoch {epoch:3d}/{EPOCHS} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  -> Модель сохранена (val_acc={val_acc:.4f})")

    print(f"\nОбучение завершено. Лучшая точность на валидации: {best_val_acc:.4f}")
    return model


# ============================================================
# 7. ЗАГРУЗКА МОДЕЛИ ДЛЯ ИНФЕРЕНСА
# ============================================================
def load_model(path=MODEL_PATH):
    model = TextClassifier(EMBEDDING_DIM, N_NODES, N_CLASSES).to(DEVICE)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        print(f"Модель загружена из {path}")
    else:
        print("Файл модели не найден. Нужно сначала обучить.")
        model = None
    return model


# ============================================================
# 8. ИНФЕРЕНС (подача нового вопроса)
# ============================================================
def predict_question(question, model, encoder):
    model.eval()
    # Получаем эмбеддинг
    emb = encoder.encode([question], convert_to_numpy=True)
    x = torch.tensor(emb, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        logits, state = model(x)
        pred_class = logits.argmax(dim=1).item()

    return pred_class, state.cpu().numpy()[0]


def print_inference(question, pred_class, state_vector):
    print(f"\nВопрос: {question}")
    print(f"  Категория: {CAT_NAMES.get(pred_class, 'Неизвестно')} (класс {pred_class})")
    print(f"  State (первые 5 значений): {state_vector[:5].round(3)}")


# ============================================================
# 9. ОСНОВНАЯ ПРОГРАММА
# ============================================================
if __name__ == "__main__":
    # Если модель уже сохранена, загружаем, иначе обучаем
    if os.path.exists(MODEL_PATH):
        print(f"Найден файл {MODEL_PATH}, загружаем модель...")
        model = load_model(MODEL_PATH)
    else:
        print("Модель не найдена. Начинаем обучение...")
        model = train()

    # Если модель всё ещё None (что-то пошло не так), обучаем заново
    if model is None:
        print("Обучаем модель заново...")
        model = train()

    # ========================================================
    # ТЕСТОВЫЙ ИНФЕРЕНС НА НОВЫХ ВОПРОСАХ
    # ========================================================
    print("\n" + "="*70)
    print("ИНФЕРЕНС: ПРИМЕРЫ НОВЫХ ВОПРОСОВ")
    print("="*70)

    test_questions = [
        "Какая сегодня температура?",
        "Объясни что такое искусственный интеллект",
        "Как пройти к метро?",
        "Который час?",
        "Что нового в мире?"
    ]

    for q in test_questions:
        cls, state = predict_question(q, model, encoder)
        print_inference(q, cls, state)

    # ========================================================
    # ДОПОЛНИТЕЛЬНО: показать State для одного вопроса в деталях
    # ========================================================
    sample_q = "Как дела?"
    cls, state = predict_question(sample_q, model, encoder)
    print("\n" + "="*70)
    print("ДЕТАЛЬНЫЙ ВЕКТОР STATE (первые 10 элементов):")
    print(f"Вопрос: {sample_q}")
    print(f"Категория: {CAT_NAMES[cls]}")
    print(f"State (длина {len(state)}):")
    print(state[:10].round(4))
    print("... (остальные опущены)")

    print("\n" + "="*70)
    print("ГОТОВО. Модель может классифицировать любые вопросы.")
    print("Для генерации ответов нужно добавить декодер.")