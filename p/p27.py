# -*- coding: utf-8 -*-
"""
P27: REAL LEARNING TEST — ПОПУЛЯЦИЯ КАК ОБУЧАЕМОЕ ПРЕДСТАВЛЕНИЕ
================================================================

ЦЕЛЬ:
Проверить, может ли распределённое состояние популяции узлов
быть настоящим обучаемым представлением для реальной задачи ML.

СРАВНИВАЕМ:
1. Standard NN (baseline)
2. Population (random init, frozen) + trainable readout
3. Population (random init, trainable) + trainable readout
4. Population (evolved init, frozen) + trainable readout
5. Population (evolved init, trainable) + trainable readout

ДОПОЛНИТЕЛЬНО:
- Reconstruction task: State -> Decoder -> input
- Ablation: 10 / 50 / 120 / 500 узлов
- Noisy inputs: устойчивость к возмущениям
- Честное сравнение: считаем число параметров
"""

import sys
import time
import numpy as np

# ============================================================
# IMPORTS
# ============================================================
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    print("=" * 70)
    print("PyTorch не установлен.")
    print("Установите:")
    print("  pip install torch torchvision")
    print("=" * 70)
    sys.exit(1)

try:
    import torchvision
    import torchvision.transforms as transforms
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False
    print("[WARN] torchvision не установлен. Используем синтетический датасет.")

# ============================================================
# GLOBAL CONFIG
# ============================================================
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"[INFO] Device: {DEVICE}")

# ============================================================
# 1. DATASET LOADING
# ============================================================
def load_mnist(batch_size=128):
    """Загрузка MNIST. Возвращает train_loader, val_loader, test_loader."""
    if not HAS_TORCHVISION:
        return None, None, None, None

    try:
        transform = transforms.Compose([transforms.ToTensor()])

        train_full = torchvision.datasets.MNIST(
            root='./data', train=True, download=True, transform=transform
        )
        test_set = torchvision.datasets.MNIST(
            root='./data', train=False, download=True, transform=transform
        )

        n_total = len(train_full)
        n_val = int(0.15 * n_total)
        n_train = n_total - n_val

        train_set, val_set = torch.utils.data.random_split(
            train_full, [n_train, n_val],
            generator=torch.Generator().manual_seed(SEED)
        )

        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

        return train_loader, val_loader, test_loader, 'MNIST'
    except Exception as e:
        print(f"[WARN] Не удалось загрузить MNIST: {e}")
        return None, None, None, None


def create_synthetic_dataset(n_samples=12000, input_dim=784, n_classes=10,
                             batch_size=128, seed=42):
    """
    Синтетический датасет с ПЕРЕКРЫВАЮЩИМИСЯ классами.
    Каждый класс имеет свой паттерн + значительный шум,
    чтобы задача не была тривиальной.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    samples_per_class = n_samples // n_classes
    X_list = []
    y_list = []

    # Базовые паттерны — случайные векторы для каждого класса
    # (имитация "прототипов" классов)
    rng = torch.Generator().manual_seed(seed)
    prototypes = torch.randn(n_classes, input_dim, generator=rng) * 0.5

    for c in range(n_classes):
        center = prototypes[c]

        for _ in range(samples_per_class):
            # Большой шум — классы перекрываются
            noise = torch.randn(input_dim, generator=rng) * 0.9
            x = center + noise
            x = torch.clamp(x, -3, 3)
            # Нормализация в [0, 1] для стабильности
            x = (x - x.min()) / (x.max() - x.min() + 1e-8)
            X_list.append(x)
            y_list.append(c)

    X = torch.stack(X_list)
    y = torch.tensor(y_list, dtype=torch.long)

    X = X.view(-1, 1, 28, 28)

    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))
    X = X[perm]
    y = y[perm]

    n_train = int(0.70 * len(X))
    n_val = int(0.15 * len(X))

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train + n_val], y[n_train:n_train + n_val]
    X_test, y_test = X[n_train + n_val:], y[n_train + n_val:]

    train_loader = DataLoader(
        TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False
    )

    return train_loader, val_loader, test_loader, 'Synthetic'


def get_dataset(batch_size=128):
    """Получить датасет: MNIST если возможно, иначе synthetic."""
    train_loader, val_loader, test_loader, name = load_mnist(batch_size)
    if train_loader is None:
        print("[INFO] Используем синтетический датасет.")
        train_loader, val_loader, test_loader, name = create_synthetic_dataset(
            batch_size=batch_size
        )
    return train_loader, val_loader, test_loader, name


def collect_train_data(loader, max_samples=5000):
    """Собрать часть train data."""
    X_list = []
    n = 0
    for x, _ in loader:
        X_list.append(x.view(x.size(0), -1))
        n += x.size(0)
        if n >= max_samples:
            break
    X = torch.cat(X_list, dim=0)[:max_samples]
    return X


# ============================================================
# 2. POPULATION LAYER
# ============================================================
class PopulationLayer(nn.Module):
    """
    Слой популяции узлов.

    Каждый узел i имеет:
      - center_i ∈ R^D  (центр в пространстве признаков)
      - sigma_i ∈ R     (ширина отклика, скаляр)

    Отклик узла на вход z:
      response_i = exp( -||z - center_i||² / (2 * sigma_i²) )

    Возвращает State(z) ∈ R^N.
    """
    def __init__(self, input_dim, n_nodes, init_centers=None):
        super().__init__()
        self.input_dim = input_dim
        self.n_nodes = n_nodes

        if init_centers is not None:
            # Корректная обработка: если уже тензор — detach+clone
            if isinstance(init_centers, torch.Tensor):
                centers_data = init_centers.detach().clone().float()
            else:
                centers_data = torch.tensor(init_centers, dtype=torch.float32)

            # Проверка размерности
            if centers_data.shape != (n_nodes, input_dim):
                raise ValueError(
                    f"init_centers shape {centers_data.shape} не соответствует "
                    f"ожидаемой ({n_nodes}, {input_dim})"
                )
            self.centers = nn.Parameter(centers_data)
        else:
            self.centers = nn.Parameter(torch.randn(n_nodes, input_dim) * 0.3)

        self.log_sigma = nn.Parameter(torch.zeros(n_nodes))

        self._frozen = False

    def freeze(self):
        self._frozen = True
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze(self):
        self._frozen = False
        for p in self.parameters():
            p.requires_grad = True

    def forward(self, z):
        # z: (B, D), centers: (N, D)
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)  # (B, N, D)
        dist_sq = (diff ** 2).sum(dim=2)                    # (B, N)
        sigma = torch.exp(self.log_sigma).unsqueeze(0) + 1e-6  # (1, N)
        response = torch.exp(-dist_sq / (2 * sigma ** 2))   # (B, N)
        return response


# ============================================================
# 3. MODELS
# ============================================================
class BaselineNN(nn.Module):
    """Обычная нейросеть: Flatten -> Linear -> ReLU -> Linear."""
    def __init__(self, input_dim=784, hidden=64, n_classes=10):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden, n_classes)

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


class PopulationModel(nn.Module):
    """
    Популяционная модель:
      input -> encoder -> z -> population -> State -> readout -> logits
    """
    def __init__(self, input_dim=784, encoder_dim=64, n_nodes=120,
                 n_classes=10, init_centers=None):
        super().__init__()
        self.flatten = nn.Flatten()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, encoder_dim),
            nn.ReLU()
        )
        self.population = PopulationLayer(
            encoder_dim, n_nodes, init_centers=init_centers
        )
        self.readout = nn.Linear(n_nodes, n_classes)

    def forward(self, x):
        x = self.flatten(x)
        z = self.encoder(x)
        state = self.population(z)
        logits = self.readout(state)
        return logits, state, z

    def freeze_population(self):
        self.population.freeze()

    def unfreeze_population(self):
        self.population.unfreeze()


class ReconstructionDecoder(nn.Module):
    """Декодер для auxiliary reconstruction task: State -> input."""
    def __init__(self, state_dim, encoder_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, encoder_dim),
            nn.ReLU(),
            nn.Linear(encoder_dim, output_dim),
            nn.Sigmoid()
        )

    def forward(self, state):
        return self.net(state)


# ============================================================
# 4. EVOLVED POPULATION (K-MEANS + DIVERSITY SELECTION)
# ============================================================
def kmeans_centers(data, n_clusters, n_iter=30, seed=42):
    """K-means для инициализации центров популяции."""
    torch.manual_seed(seed)
    N, D = data.shape
    n_clusters = min(n_clusters, N)

    # K-means++ init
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


def get_evolved_centers_in_encoder_space(model, loader, n_clusters,
                                         device='cpu', max_samples=3000,
                                         seed=42):
    """
    Получаем evolved центры УЖЕ в пространстве encoder.
    Прогоняем train data через encoder и запускаем k-means.
    """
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
    return kmeans_centers(features, n_clusters=n_clusters, seed=seed)


# ============================================================
# 5. TRAINING
# ============================================================
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(model, train_loader, val_loader, epochs=8, lr=1e-3,
                device='cpu', recon_decoder=None, recon_weight=0.0,
                input_dim=784):
    """Обучение модели с опциональной reconstruction task."""
    params = [p for p in model.parameters() if p.requires_grad]
    if recon_decoder is not None:
        params += list(recon_decoder.parameters())

    optimizer = optim.Adam(params, lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'recon_loss': []
    }

    for epoch in range(epochs):
        model.train()
        if recon_decoder is not None:
            recon_decoder.train()

        total_loss = 0
        total_recon = 0
        correct = 0
        total = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            if isinstance(model, PopulationModel):
                logits, state, z = model(x)
            else:
                logits = model(x)
                state = None

            loss = criterion(logits, y)

            if recon_decoder is not None and state is not None:
                recon = recon_decoder(state)
                target = x.view(x.size(0), -1)
                r_loss = nn.functional.mse_loss(recon, target)
                total_recon += r_loss.item() * x.size(0)
                loss = loss + recon_weight * r_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            _, pred = logits.max(1)
            correct += (pred == y).sum().item()
            total += y.size(0)

        history['train_loss'].append(total_loss / total)
        history['train_acc'].append(correct / total)
        history['recon_loss'].append(total_recon / total if total > 0 else 0)

        # Validation
        model.eval()
        if recon_decoder is not None:
            recon_decoder.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                if isinstance(model, PopulationModel):
                    logits, _, _ = model(x)
                else:
                    logits = model(x)
                loss = criterion(logits, y)
                val_loss += loss.item() * x.size(0)
                _, pred = logits.max(1)
                val_correct += (pred == y).sum().item()
                val_total += y.size(0)

        history['val_loss'].append(val_loss / max(val_total, 1))
        history['val_acc'].append(val_correct / max(val_total, 1))

    return history


def evaluate(model, loader, device='cpu', noise_std=0.0):
    """Оценка модели на датасете (с опциональным шумом)."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            if noise_std > 0:
                x = x + torch.randn_like(x) * noise_std
                x = torch.clamp(x, 0, 1)
            x, y = x.to(device), y.to(device)
            if isinstance(model, PopulationModel):
                logits, _, _ = model(x)
            else:
                logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * x.size(0)
            _, pred = logits.max(1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    return {
        'loss': total_loss / max(total, 1),
        'accuracy': correct / max(total, 1)
    }


def evaluate_reconstruction(model, decoder, loader, device='cpu'):
    """Оценка reconstruction error."""
    model.eval()
    decoder.eval()
    total_mse = 0
    total = 0

    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            if isinstance(model, PopulationModel):
                _, state, _ = model(x)
                recon = decoder(state)
                target = x.view(x.size(0), -1)
                mse = ((recon - target) ** 2).mean(dim=1).sum().item()
                total_mse += mse
                total += x.size(0)

    return total_mse / max(total, 1)


# ============================================================
# 6. MAIN EXPERIMENT
# ============================================================
def run_main_experiment():
    print()
    print("=" * 80)
    print("P27: REAL LEARNING TEST")
    print("=" * 80)

    # --------------------------------------------------------
    # DATA
    # --------------------------------------------------------
    print()
    print("[1/6] Загрузка данных...")
    train_loader, val_loader, test_loader, dataset_name = get_dataset(batch_size=128)
    print(f"  Dataset: {dataset_name}")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")
    print(f"  Test batches:  {len(test_loader)}")

    input_dim = 784
    n_classes = 10
    encoder_dim = 64
    n_nodes = 120

    # --------------------------------------------------------
    # MODELS
    # --------------------------------------------------------
    print()
    print("[2/6] Создание моделей...")

    models = {}

    # (A) Baseline
    baseline = BaselineNN(input_dim=input_dim, hidden=encoder_dim, n_classes=n_classes)
    models['Baseline NN'] = baseline

    # (B) Population: random init, frozen
    pop_random_frozen = PopulationModel(
        input_dim=input_dim, encoder_dim=encoder_dim,
        n_nodes=n_nodes, n_classes=n_classes, init_centers=None
    )
    pop_random_frozen.freeze_population()
    models['Pop Random Frozen'] = pop_random_frozen

    # (C) Population: random init, trainable
    pop_random_train = PopulationModel(
        input_dim=input_dim, encoder_dim=encoder_dim,
        n_nodes=n_nodes, n_classes=n_classes, init_centers=None
    )
    models['Pop Random Train'] = pop_random_train

    # (D) Population: evolved init, frozen
    # Для evolved init нужно получить центры в encoder space.
    # Используем предварительно обученный encoder-прототип.
    print()
    print("  Подготовка evolved centers...")
    # Создаём временный encoder и обучаем его кратко
    temp_model = PopulationModel(
        input_dim=input_dim, encoder_dim=encoder_dim,
        n_nodes=n_nodes, n_classes=n_classes, init_centers=None
    ).to(DEVICE)
    print("  Краткое предобучение encoder для evolved centers...")
    train_model(
        temp_model, train_loader, val_loader,
        epochs=2, lr=1e-3, device=DEVICE
    )
    evolved_centers = get_evolved_centers_in_encoder_space(
        temp_model, train_loader, n_clusters=n_nodes,
        device=DEVICE, max_samples=3000, seed=SEED
    )
    print(f"  Evolved centers shape: {evolved_centers.shape}")
    del temp_model

    pop_evolved_frozen = PopulationModel(
        input_dim=input_dim, encoder_dim=encoder_dim,
        n_nodes=n_nodes, n_classes=n_classes, init_centers=evolved_centers
    )
    pop_evolved_frozen.freeze_population()
    models['Pop Evolved Frozen'] = pop_evolved_frozen

    # (E) Population: evolved init, trainable
    pop_evolved_train = PopulationModel(
        input_dim=input_dim, encoder_dim=encoder_dim,
        n_nodes=n_nodes, n_classes=n_classes, init_centers=evolved_centers
    )
    models['Pop Evolved Train'] = pop_evolved_train

    # Print parameter counts
    print()
    print("  Число обучаемых параметров:")
    for name, m in models.items():
        print(f"    {name:<25}: {count_parameters(m):>8}")

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------
    print()
    print("[3/6] Обучение моделей...")
    epochs = 8
    lr = 1e-3
    results = {}

    for name, model in models.items():
        model = model.to(DEVICE)
        print(f"\n  Обучение: {name}")
        t0 = time.time()

        recon_decoder = None
        recon_weight = 0.0
        if isinstance(model, PopulationModel):
            recon_decoder = ReconstructionDecoder(
                state_dim=n_nodes, encoder_dim=encoder_dim, output_dim=input_dim
            ).to(DEVICE)
            recon_weight = 0.1

        history = train_model(
            model, train_loader, val_loader,
            epochs=epochs, lr=lr, device=DEVICE,
            recon_decoder=recon_decoder, recon_weight=recon_weight,
            input_dim=input_dim
        )

        train_time = time.time() - t0

        clean_test = evaluate(model, test_loader, device=DEVICE, noise_std=0.0)
        noisy_test = evaluate(model, test_loader, device=DEVICE, noise_std=0.1)

        recon_error = 0.0
        if recon_decoder is not None:
            recon_error = evaluate_reconstruction(
                model, recon_decoder, test_loader, device=DEVICE
            )

        results[name] = {
            'params': count_parameters(model),
            'train_acc': history['train_acc'][-1],
            'val_acc': history['val_acc'][-1],
            'test_acc': clean_test['accuracy'],
            'test_loss': clean_test['loss'],
            'noisy_acc': noisy_test['accuracy'],
            'recon_error': recon_error,
            'time': train_time,
            'history': history
        }

        print(f"    Train acc: {history['train_acc'][-1]:.4f}")
        print(f"    Val acc:   {history['val_acc'][-1]:.4f}")
        print(f"    Test acc:  {clean_test['accuracy']:.4f}")
        print(f"    Noisy acc: {noisy_test['accuracy']:.4f}")
        print(f"    Recon MSE: {recon_error:.4f}")
        print(f"    Time:      {train_time:.2f}s")

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------
    print()
    print("=" * 80)
    print("ИТОГОВАЯ ТАБЛИЦА")
    print("=" * 80)
    header = (
        f"{'MODEL':<25}"
        f"{'PARAMS':>8}"
        f"{'TRAIN':>8}"
        f"{'VAL':>8}"
        f"{'TEST':>8}"
        f"{'NOISY':>8}"
        f"{'RECON':>8}"
        f"{'TIME':>7}"
    )
    print(header)
    print("-" * 80)
    for name, r in results.items():
        print(
            f"{name:<25}"
            f"{r['params']:>8}"
            f"{r['train_acc']:>8.4f}"
            f"{r['val_acc']:>8.4f}"
            f"{r['test_acc']:>8.4f}"
            f"{r['noisy_acc']:>8.4f}"
            f"{r['recon_error']:>8.4f}"
            f"{r['time']:>7.1f}"
        )

    return results, models


# ============================================================
# 7. ABLATION: POPULATION SIZE
# ============================================================
def run_ablation_population_size():
    print()
    print("=" * 80)
    print("ABLATION: POPULATION SIZE")
    print("=" * 80)

    train_loader, val_loader, test_loader, _ = get_dataset(batch_size=128)
    input_dim = 784
    encoder_dim = 64
    n_classes = 10

    sizes = [10, 50, 120, 500]
    results = {}

    for n_nodes in sizes:
        print(f"\n  Population size: {n_nodes}")

        # Для evolved centers: обучаем временный encoder
        temp_model = PopulationModel(
            input_dim=input_dim, encoder_dim=encoder_dim,
            n_nodes=n_nodes, n_classes=n_classes, init_centers=None
        ).to(DEVICE)
        train_model(
            temp_model, train_loader, val_loader,
            epochs=2, lr=1e-3, device=DEVICE
        )
        centers = get_evolved_centers_in_encoder_space(
            temp_model, train_loader, n_clusters=n_nodes,
            device=DEVICE, max_samples=2000, seed=SEED
        )
        del temp_model

        model = PopulationModel(
            input_dim=input_dim, encoder_dim=encoder_dim,
            n_nodes=n_nodes, n_classes=n_classes, init_centers=centers
        ).to(DEVICE)

        t0 = time.time()
        history = train_model(
            model, train_loader, val_loader,
            epochs=6, lr=1e-3, device=DEVICE
        )
        train_time = time.time() - t0

        test_res = evaluate(model, test_loader, device=DEVICE)

        results[n_nodes] = {
            'params': count_parameters(model),
            'test_acc': test_res['accuracy'],
            'time': train_time
        }
        print(f"    Params: {count_parameters(model)}, "
              f"Test acc: {test_res['accuracy']:.4f}, "
              f"Time: {train_time:.2f}s")

    print()
    print("  SIZE  |  PARAMS  |  TEST ACC  |  TIME")
    print("  " + "-" * 50)
    for n_nodes, r in results.items():
        print(f"  {n_nodes:<6}| {r['params']:<9}| {r['test_acc']:<11.4f}| {r['time']:.2f}")

    return results


# ============================================================
# 8. ABLATION: RANDOM vs EVOLVED vs TRAINED
# ============================================================
def run_ablation_init_mode():
    print()
    print("=" * 80)
    print("ABLATION: RANDOM vs EVOLVED vs TRAINED")
    print("=" * 80)

    train_loader, val_loader, test_loader, _ = get_dataset(batch_size=128)
    input_dim = 784
    encoder_dim = 64
    n_classes = 10
    n_nodes = 120

    # Для evolved centers
    temp_model = PopulationModel(
        input_dim=input_dim, encoder_dim=encoder_dim,
        n_nodes=n_nodes, n_classes=n_classes, init_centers=None
    ).to(DEVICE)
    train_model(
        temp_model, train_loader, val_loader,
        epochs=2, lr=1e-3, device=DEVICE
    )
    evolved_centers = get_evolved_centers_in_encoder_space(
        temp_model, train_loader, n_clusters=n_nodes,
        device=DEVICE, max_samples=3000, seed=SEED
    )
    del temp_model

    modes = {
        'Random (frozen)':   ('random',  True),
        'Random (trained)':  ('random',  False),
        'Evolved (frozen)':  ('evolved', True),
        'Evolved (trained)': ('evolved', False),
    }

    results = {}
    for mode_name, (init_mode, frozen) in modes.items():
        print(f"\n  {mode_name}")

        if init_mode == 'random':
            model = PopulationModel(
                input_dim=input_dim, encoder_dim=encoder_dim,
                n_nodes=n_nodes, n_classes=n_classes, init_centers=None
            )
        else:
            model = PopulationModel(
                input_dim=input_dim, encoder_dim=encoder_dim,
                n_nodes=n_nodes, n_classes=n_classes,
                init_centers=evolved_centers
            )

        if frozen:
            model.freeze_population()

        model = model.to(DEVICE)

        t0 = time.time()
        history = train_model(
            model, train_loader, val_loader,
            epochs=6, lr=1e-3, device=DEVICE
        )
        train_time = time.time() - t0

        test_res = evaluate(model, test_loader, device=DEVICE)

        results[mode_name] = {
            'params': count_parameters(model),
            'test_acc': test_res['accuracy'],
            'time': train_time
        }
        print(f"    Params: {count_parameters(model)}, "
              f"Test acc: {test_res['accuracy']:.4f}")

    print()
    print("  MODE                  |  PARAMS  |  TEST ACC")
    print("  " + "-" * 50)
    for mode_name, r in results.items():
        print(f"  {mode_name:<23}| {r['params']:<9}| {r['test_acc']:.4f}")

    return results


# ============================================================
# 9. FINAL VERDICT
# ============================================================
def final_verdict(main_results):
    print()
    print("=" * 80)
    print("ФИНАЛЬНЫЙ ВЕРДИКТ P27")
    print("=" * 80)

    baseline_acc = main_results['Baseline NN']['test_acc']
    pop_random_frozen_acc = main_results['Pop Random Frozen']['test_acc']
    pop_random_train_acc = main_results['Pop Random Train']['test_acc']
    pop_evolved_frozen_acc = main_results['Pop Evolved Frozen']['test_acc']
    pop_evolved_train_acc = main_results['Pop Evolved Train']['test_acc']

    print()
    print("  Ответы на ключевые вопросы:")
    print()
    print(f"  1. Содержит ли State полезную информацию?")
    if pop_random_frozen_acc > 0.3:
        print(f"     ДА (frozen random pop test acc = {pop_random_frozen_acc:.4f})")
        q1 = True
    else:
        print(f"     СЛАБО (frozen random pop test acc = {pop_random_frozen_acc:.4f})")
        q1 = False

    print()
    print(f"  2. Может ли readout обучаться на State?")
    if pop_random_train_acc > pop_random_frozen_acc + 0.05:
        print(f"     ДА (trained {pop_random_train_acc:.4f} > frozen {pop_random_frozen_acc:.4f})")
        q2 = True
    else:
        print(f"     СЛАБО (trained {pop_random_train_acc:.4f} vs frozen {pop_random_frozen_acc:.4f})")
        q2 = False

    print()
    print(f"  3. Улучшает ли обучение параметры популяции?")
    if pop_evolved_train_acc > pop_evolved_frozen_acc + 0.02:
        print(f"     ДА (trained {pop_evolved_train_acc:.4f} > frozen {pop_evolved_frozen_acc:.4f})")
        q3 = True
    else:
        print(f"     НЕ ОЧЕНЬ (trained {pop_evolved_train_acc:.4f} vs frozen {pop_evolved_frozen_acc:.4f})")
        q3 = False

    print()
    print(f"  4. Лучше ли evolved population случайной?")
    if pop_evolved_frozen_acc > pop_random_frozen_acc + 0.02:
        print(f"     ДА (evolved {pop_evolved_frozen_acc:.4f} > random {pop_random_frozen_acc:.4f})")
        q4 = True
    else:
        print(f"     НЕТ/СЛАБО (evolved {pop_evolved_frozen_acc:.4f} vs random {pop_random_frozen_acc:.4f})")
        q4 = False

    print()
    print(f"  5. Лучше ли population architecture обычной нейросети?")
    best_pop = max(pop_random_train_acc, pop_evolved_train_acc)
    if best_pop > baseline_acc + 0.02:
        print(f"     ДА (best pop {best_pop:.4f} > baseline {baseline_acc:.4f})")
        q5 = True
    elif best_pop > baseline_acc - 0.05:
        print(f"     СОПОСТАВИМО (best pop {best_pop:.4f} vs baseline {baseline_acc:.4f})")
        q5 = None
    else:
        print(f"     НЕТ (best pop {best_pop:.4f} < baseline {baseline_acc:.4f})")
        q5 = False

    print()
    print("  6. При каких условиях population architecture полезна?")
    if q1 and q2:
        print("     - Когда State содержит информацию (frozen pop работает)")
        print("     - Когда readout может обучаться на State")
    if q4:
        print("     - Когда популяция инициализируется под данные (evolved)")
    if q3:
        print("     - Когда параметры популяции дообучаются")

    print()
    print("  7. Есть ли основание продолжать исследование?")

    positive_signals = sum([q1, q2, q3, q4])
    if q5 is True:
        verdict = "SUPPORTED BY EXPERIMENT"
        print()
        print("  >>> " + verdict)
        print("  Популяционная архитектура показала преимущество")
        print("  над стандартной нейросетью на реальной задаче.")
    elif positive_signals >= 3:
        verdict = "PARTIALLY CONFIRMED"
        print()
        print("  >>> " + verdict)
        print("  Часть гипотез подтверждена. Архитектура работает,")
        print("  но требует дальнейших улучшений.")
    elif positive_signals >= 1:
        verdict = "WEAKLY CONFIRMED"
        print()
        print("  >>> " + verdict)
        print("  Есть отдельные положительные сигналы,")
        print("  но устойчивого преимущества нет.")
    else:
        verdict = "HYPOTHESIS NOT CONFIRMED"
        print()
        print("  >>> " + verdict)
        print("  В текущем виде популяционная архитектура")
        print("  не даёт преимущества на реальной задаче.")

    print()
    print("=" * 80)
    return verdict


# ============================================================
# 10. MAIN
# ============================================================
if __name__ == "__main__":
    print()
    print("=" * 80)
    print("P27: REAL LEARNING TEST")
    print("=" * 80)

    # Main experiment
    main_results, models = run_main_experiment()

    # Ablation: population size
    ablation_size = run_ablation_population_size()

    # Ablation: init mode
    ablation_init = run_ablation_init_mode()

    # Final verdict
    verdict = final_verdict(main_results)

    print()
    print("=" * 80)
    print("P27 ЗАВЕРШЁН")
    print(f"Вердикт: {verdict}")
    print("=" * 80)