# -*- coding: utf-8 -*-
"""
P29: ТЕКСТОВЫЙ КЛАССИФИКАТОР С POPULATIONLAYER (реальные эмбеддинги)
===================================================================

Цель: показать, как PopulationLayer работает с текстом.
Используем предобученный SentenceTransformer для эмбеддингов.
"""

import subprocess
import sys
import importlib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# ============================================================
# 1. УСТАНОВКА sentence-transformers (если не установлен)
# ============================================================
def install_package(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])

try:
    import sentence_transformers
    from sentence_transformers import SentenceTransformer
    HAS_ST = True
except ImportError:
    print("Устанавливаем sentence-transformers...")
    install_package("sentence-transformers")
    import sentence_transformers
    from sentence_transformers import SentenceTransformer
    HAS_ST = True

# ============================================================
# 2. ГЛОБАЛЬНЫЕ НАСТРОЙКИ
# ============================================================
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {DEVICE}")

EMBEDDING_DIM = 384   # размерность выхода модели all-MiniLM-L6-v2
N_NODES = 64
N_CLASSES = 6         # количество категорий
EPOCHS = 200
LR = 0.01
BATCH_SIZE = 32

# ============================================================
# 3. ДАННЫЕ: ВОПРОСЫ И КАТЕГОРИИ (реальные, осмысленные)
# ============================================================
questions = [
    # Категория 0: личные вопросы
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

# ============================================================
# 4. ПОЛУЧЕНИЕ ЭМБЕДДИНГОВ
# ============================================================
print("Загрузка модели эмбеддингов...")
encoder = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = encoder.encode(questions, convert_to_numpy=True, show_progress_bar=True)
X = torch.tensor(embeddings, dtype=torch.float32)
y = torch.tensor(categories, dtype=torch.long)

print(f"Форма эмбеддингов: {X.shape}")
print(f"Метки: {y.shape}")

# Разделим на train/test (80/20)
n = len(X)
indices = torch.randperm(n)
train_idx = indices[:int(0.8*n)]
test_idx = indices[int(0.8*n):]

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

# ============================================================
# 5. POPULATION LAYER (такой же, как в P27)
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
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)
        dist_sq = (diff ** 2).sum(dim=2)
        sigma = torch.exp(self.log_sigma).unsqueeze(0) + 1e-6
        response = torch.exp(-dist_sq / (2 * sigma ** 2))
        return response

# ============================================================
# 6. КЛАССИФИКАТОР
# ============================================================
class TextClassifier(nn.Module):
    def __init__(self, embedding_dim, n_nodes, n_classes):
        super().__init__()
        self.population = PopulationLayer(embedding_dim, n_nodes)
        self.fc = nn.Linear(n_nodes, n_classes)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        state = self.population(x)
        state = self.dropout(state)
        logits = self.fc(state)
        return logits, state

# ============================================================
# 7. ОБУЧЕНИЕ
# ============================================================
model = TextClassifier(EMBEDDING_DIM, N_NODES, N_CLASSES).to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
criterion = nn.CrossEntropyLoss()

print("\nНачало обучения...")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for x_batch, y_batch in train_loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        logits, _ = model(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x_batch.size(0)
        _, pred = logits.max(1)
        correct += (pred == y_batch).sum().item()
        total += y_batch.size(0)
    train_acc = correct / total
    train_loss = total_loss / total

    # Валидация
    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
            logits, _ = model(x_batch)
            _, pred = logits.max(1)
            val_correct += (pred == y_batch).sum().item()
            val_total += y_batch.size(0)
    val_acc = val_correct / val_total

    if (epoch+1) % 20 == 0:
        print(f"Epoch {epoch+1:3d}/{EPOCHS} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

# ============================================================
# 8. ОЦЕНКА
# ============================================================
model.eval()
with torch.no_grad():
    logits, states = model(X_test.to(DEVICE))
    preds = logits.argmax(dim=1)
    test_acc = (preds == y_test.to(DEVICE)).float().mean().item()
print(f"\nИтоговая точность на тесте: {test_acc:.4f}")

# Посмотрим на одно состояние (для примера)
sample_state = states[0].cpu().numpy()
print(f"\nПример State для первого вопроса '{questions[test_idx[0].item()]}':")
print(f"Длина вектора: {len(sample_state)}, первые 5 значений: {sample_state[:5].round(3)}")

# ============================================================
# 9. ВЫВОД И ПОЯСНЕНИЕ
# ============================================================
print("\n" + "="*70)
print("Этот код показывает, как PopulationLayer может работать с текстом.")
print("Мы получили осмысленные эмбеддинги с помощью SentenceTransformer и обучили классификатор.")
print("State (вектор длины N_NODES) является нелинейным представлением вопроса.")
print("Этот State можно было бы передать в декодер для генерации ответа.")
print("Таким образом, мы приближаемся к архитектуре LLM: энкодер -> популяция -> декодер.")
print("="*70)