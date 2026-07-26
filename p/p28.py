# -*- coding: utf-8 -*-
"""
Упрощённая обучающая версия PopulationModel на MNIST.
Здесь только обучение одной модели (population trainable) с логированием.
"""

import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

# ============================================================
# CONFIG
# ============================================================
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {DEVICE}")

BATCH_SIZE = 128
EPOCHS = 20
LR = 1e-3
INPUT_DIM = 784
ENCODER_DIM = 64
N_NODES = 120
N_CLASSES = 10

# ============================================================
# DATA
# ============================================================
transform = transforms.Compose([transforms.ToTensor()])
train_set = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_set = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# split train/val
n_total = len(train_set)
n_val = int(0.15 * n_total)
n_train = n_total - n_val
train_set, val_set = torch.utils.data.random_split(
    train_set, [n_train, n_val],
    generator=torch.Generator().manual_seed(SEED)
)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)

print(f"Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")

# ============================================================
# POPULATION LAYER (такой же, как в P27)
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
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)       # (B, N, D)
        dist_sq = (diff ** 2).sum(dim=2)                       # (B, N)
        sigma = torch.exp(self.log_sigma).unsqueeze(0) + 1e-6  # (1, N)
        response = torch.exp(-dist_sq / (2 * sigma ** 2))      # (B, N)
        return response

# ============================================================
# POPULATION MODEL
# ============================================================
class PopulationModel(nn.Module):
    def __init__(self, input_dim=784, encoder_dim=64, n_nodes=120, n_classes=10, init_centers=None):
        super().__init__()
        self.flatten = nn.Flatten()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, encoder_dim),
            nn.ReLU()
        )
        self.population = PopulationLayer(encoder_dim, n_nodes, init_centers=init_centers)
        self.readout = nn.Linear(n_nodes, n_classes)

    def forward(self, x):
        x = self.flatten(x)
        z = self.encoder(x)
        state = self.population(z)
        logits = self.readout(state)
        return logits, state, z

# ============================================================
# EVOLVED CENTERS (k-means на энкодерных признаках)
# ============================================================
def get_evolved_centers(model, loader, n_clusters, device='cpu', max_samples=3000, seed=42):
    model.eval()
    features = []
    n = 0
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            x_flat = x.view(x.size(0), -1)
            z = model.encoder(x_flat)
            features.append(z.cpu())
            n += x.size(0)
            if n >= max_samples:
                break
    features = torch.cat(features, dim=0)[:max_samples]
    return kmeans_centers(features, n_clusters, seed=seed)

def kmeans_centers(data, n_clusters, n_iter=30, seed=42):
    torch.manual_seed(seed)
    N, D = data.shape
    n_clusters = min(n_clusters, N)
    idx = [torch.randint(N, (1,)).item()]
    centers = [data[idx[0]].clone()]
    for _ in range(1, n_clusters):
        dists = torch.stack([((data - c) ** 2).sum(dim=1) for c in centers])
        min_dists = dists.min(dim=0)[0]
        probs = min_dists / (min_dists.sum() + 1e-8)
        new_idx = torch.multinomial(probs, 1).item()
        idx.append(new_idx)
        centers.append(data[new_idx].clone())
    centers = torch.stack(centers)

    for _ in range(n_iter):
        dists = ((data.unsqueeze(1) - centers.unsqueeze(0)) ** 2).sum(dim=2)
        labels = dists.argmin(dim=1)
        new_centers = torch.zeros_like(centers)
        for k in range(n_clusters):
            mask = labels == k
            if mask.sum() > 0:
                new_centers[k] = data[mask].mean(dim=0)
            else:
                new_centers[k] = centers[k]
        if torch.allclose(centers, new_centers, atol=1e-5):
            break
        centers = new_centers
    return centers

# ============================================================
# TRAINING LOOP
# ============================================================
def train_model(model, train_loader, val_loader, epochs, lr, device):
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = {'train_acc': [], 'val_acc': [], 'train_loss': [], 'val_loss': []}

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _, _ = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            _, pred = logits.max(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
        train_acc = correct / total
        train_loss = total_loss / total
        history['train_acc'].append(train_acc)
        history['train_loss'].append(train_loss)

        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits, _, _ = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * x.size(0)
                _, pred = logits.max(1)
                val_correct += (pred == y).sum().item()
                val_total += y.size(0)
        val_acc = val_correct / val_total
        val_loss = val_loss / val_total
        history['val_acc'].append(val_acc)
        history['val_loss'].append(val_loss)

        print(f"Epoch {epoch+1:2d}/{epochs} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    return history

def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _, _ = model(x)
            _, pred = logits.max(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total

# ============================================================
# MAIN
# ============================================================
print("\n" + "="*70)
print("Обучение PopulationModel (Evolved init, trainable)")
print("="*70)

# 1. Создаём временную модель для получения evolved центров
print("Предобучение энкодера для эволюционированной инициализации...")
temp_model = PopulationModel(input_dim=INPUT_DIM, encoder_dim=ENCODER_DIM,
                             n_nodes=N_NODES, n_classes=N_CLASSES).to(DEVICE)
# Быстрое предобучение энкодера (2 эпохи)
temp_optim = optim.Adam(temp_model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()
for epoch in range(2):
    temp_model.train()
    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        temp_optim.zero_grad()
        logits, _, _ = temp_model(x)
        loss = criterion(logits, y)
        loss.backward()
        temp_optim.step()

# 2. Получаем evolved центры в пространстве энкодера
evolved_centers = get_evolved_centers(temp_model, train_loader, N_NODES, device=DEVICE, max_samples=3000)
print(f"Evolved centers shape: {evolved_centers.shape}")
del temp_model

# 3. Основная модель с evolved инициализацией (обучаемая)
model = PopulationModel(input_dim=INPUT_DIM, encoder_dim=ENCODER_DIM,
                        n_nodes=N_NODES, n_classes=N_CLASSES,
                        init_centers=evolved_centers).to(DEVICE)

# 4. Обучение
print("\nНачало обучения...")
start = time.time()
history = train_model(model, train_loader, val_loader, epochs=EPOCHS, lr=LR, device=DEVICE)
train_time = time.time() - start
print(f"\nОбучение завершено за {train_time:.2f} сек.")

# 5. Тест
test_acc = evaluate(model, test_loader, DEVICE)
print(f"\nТочность на тесте: {test_acc:.4f}")

# 6. Дополнительно: можно вывести график (опционально)
try:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(history['train_acc'], label='Train')
    plt.plot(history['val_acc'], label='Val')
    plt.title('Accuracy')
    plt.legend()
    plt.subplot(1,2,2)
    plt.plot(history['train_loss'], label='Train')
    plt.plot(history['val_loss'], label='Val')
    plt.title('Loss')
    plt.legend()
    plt.show()
except:
    print("Matplotlib не установлен, графики не отображаются.")

print("\n" + "="*70)
print("Готово.")