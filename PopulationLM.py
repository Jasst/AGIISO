#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dynamic_population.py
======================

Динамический populaton-слой: центры узлов не только обучаются
градиентом (как в обычном PopulationLayer), но и:

  1. РАСТУТ  — если новый вход не похож ни на один существующий
     центр (максимальный отклик ниже novelty_threshold), в этой
     точке рождается новый узел.
  2. ПРУНЯТСЯ — узлы, которые почти никогда не оказываются
     "победителем" (redko активируются сильнее всех), со временем
     удаляются, чтобы не раздувать сеть бесполезными нейронами.
  3. Конкурентное обучение (SOM-style) — помимо backprop, после
     каждого шага "победивший" узел и его окрестность по индексу
     дополнительно подтягиваются к входу явным правилом обновления,
     как в Self-Organizing Maps. Это даёт более осмысленную
     топологию центров, чем чистый градиент.

Главная техническая сложность динамических сетей — не сама логика
роста/прунинга, а то, что PyTorch-параметры (nn.Parameter) имеют
фиксированный размер. Как только меняется число узлов, старые
tensor-объекты уже не совпадают с тем, что видел оптимизатор.
Поэтому здесь используется два приёма:

  - GrowingLinear — линейный слой, который умеет добавлять/удалять
    ВХОДНЫЕ признаки (колонки весов) на лету, сохраняя уже
    обученные веса для узлов, которые не менялись.
  - rebuild_optimizer() — после любого структурного изменения сети
    оптимизатор нужно пересоздать (state Adam для новых/удалённых
    параметров всё равно не имеет смысла переносить).

Запуск демо:
    python dynamic_population.py
"""

import torch
import torch.nn as nn
import torch.optim as optim


# ============================================================
# 1. Динамический population-слой
# ============================================================
class DynamicPopulationLayer(nn.Module):
    def __init__(self, in_dim: int, n_nodes_init: int = 16, max_nodes: int = 128,
                 min_nodes: int = 4, init_scale: float = 0.3,
                 novelty_threshold: float = 0.15, usage_decay: float = 0.95):
        super().__init__()
        self.in_dim = in_dim
        self.max_nodes = max_nodes
        self.min_nodes = min_nodes
        self.novelty_threshold = novelty_threshold
        self.usage_decay = usage_decay

        self.centers = nn.Parameter(torch.randn(n_nodes_init, in_dim) * init_scale)
        self.log_sigma = nn.Parameter(torch.zeros(n_nodes_init))
        # usage — не параметр, обычный буфер: EMA того, как часто узел
        # оказывается "победителем" (нужен только для прунинга).
        self.register_buffer('usage', torch.ones(n_nodes_init) * 0.5)

    @property
    def n_nodes(self) -> int:
        return self.centers.shape[0]

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, in_dim) -> response: (B, n_nodes)
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)
        dist_sq = (diff ** 2).sum(dim=2)
        sigma = torch.exp(self.log_sigma).unsqueeze(0) + 1e-6
        response = torch.exp(-dist_sq / (2 * sigma ** 2))

        with torch.no_grad():
            winner_idx = response.argmax(dim=1)               # (B,)
            win_count = torch.bincount(winner_idx, minlength=self.n_nodes).float()
            win_rate = win_count / max(1, z.size(0))
            self.usage.mul_(self.usage_decay).add_(win_rate * (1 - self.usage_decay))

        return response

    # --------------------------------------------------------
    # Конкурентное (SOM-style) обновление — вызывается ПОСЛЕ
    # обычного backward/optimizer.step(), напрямую двигает
    # центры к недавним входам, не через autograd.
    # --------------------------------------------------------
    @torch.no_grad()
    def competitive_update(self, z: torch.Tensor, lr: float = 0.02, neighborhood: int = 1):
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)
        dist_sq = (diff ** 2).sum(dim=2)
        winners = dist_sq.argmin(dim=1)  # (B,) ближайший центр к каждому входу
        for b in range(z.size(0)):
            w = winners[b].item()
            lo = max(0, w - neighborhood)
            hi = min(self.n_nodes, w + neighborhood + 1)
            for idx in range(lo, hi):
                # чем дальше от "победителя" по индексу, тем слабее обновление
                falloff = 1.0 / (1 + abs(idx - w))
                self.centers[idx] += lr * falloff * (z[b] - self.centers[idx])

    # --------------------------------------------------------
    # Рост: если вход не похож ни на один центр — рождаем новый узел
    # ровно в этой точке. Возвращает True, если узел добавлен.
    # --------------------------------------------------------
    @torch.no_grad()
    def maybe_grow(self, z: torch.Tensor) -> bool:
        if self.n_nodes >= self.max_nodes:
            return False
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)
        dist_sq = (diff ** 2).sum(dim=2)
        sigma = torch.exp(self.log_sigma).unsqueeze(0) + 1e-6
        response = torch.exp(-dist_sq / (2 * sigma ** 2))
        max_resp, _ = response.max(dim=1)  # (B,) — насколько похож на лучший существующий центр

        worst_idx = max_resp.argmin().item()
        if max_resp[worst_idx].item() < self.novelty_threshold:
            new_center = z[worst_idx].detach().clone().unsqueeze(0)
            new_sigma = self.log_sigma.mean().detach().clone().unsqueeze(0)
            self.centers = nn.Parameter(torch.cat([self.centers.data, new_center], dim=0))
            self.log_sigma = nn.Parameter(torch.cat([self.log_sigma.data, new_sigma], dim=0))
            self.usage = torch.cat([self.usage, torch.tensor([0.5], device=self.usage.device)])
            return True
        return False

    # --------------------------------------------------------
    # Прунинг: убираем редко "побеждающие" узлы (usage близко к 0),
    # но никогда не опускаемся ниже min_nodes.
    # --------------------------------------------------------
    @torch.no_grad()
    def prune(self, usage_threshold: float = 0.01):
        if self.n_nodes <= self.min_nodes:
            return []
        keep_mask = self.usage > usage_threshold
        n_keep = int(keep_mask.sum().item())
        if n_keep < self.min_nodes:
            # оставляем самые "полезные" узлы, чтобы не уйти ниже минимума
            keep_idx = torch.topk(self.usage, self.min_nodes).indices
            keep_mask = torch.zeros_like(self.usage, dtype=torch.bool)
            keep_mask[keep_idx] = True
        removed_idx = (~keep_mask).nonzero(as_tuple=True)[0].tolist()
        if not removed_idx:
            return []
        self.centers = nn.Parameter(self.centers.data[keep_mask])
        self.log_sigma = nn.Parameter(self.log_sigma.data[keep_mask])
        self.usage = self.usage[keep_mask]
        return removed_idx


# ============================================================
# 2. Линейный слой, который умеет расти/сжиматься по входу
#    синхронно с DynamicPopulationLayer (иначе state_proj
#    сломается при первом же изменении числа узлов).
# ============================================================
class GrowingLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, init_scale: float = 0.1):
        super().__init__()
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * init_scale)
        self.bias = nn.Parameter(torch.zeros(out_features))

    @property
    def in_features(self) -> int:
        return self.weight.shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.t() + self.bias

    @torch.no_grad()
    def add_input(self, n_new: int = 1, init_scale: float = 0.1):
        new_cols = torch.randn(self.out_features, n_new, device=self.weight.device) * init_scale
        self.weight = nn.Parameter(torch.cat([self.weight.data, new_cols], dim=1))

    @torch.no_grad()
    def remove_inputs(self, idx_list):
        if not idx_list:
            return
        keep_mask = torch.ones(self.in_features, dtype=torch.bool, device=self.weight.device)
        keep_mask[idx_list] = False
        self.weight = nn.Parameter(self.weight.data[:, keep_mask])


# ============================================================
# 3. Небольшая модель поверх динамического слоя (как p31, но живая)
# ============================================================
class DynamicTextClassifier(nn.Module):
    def __init__(self, embed_dim: int, n_nodes_init: int, n_classes: int,
                 max_nodes: int = 128, min_nodes: int = 4):
        super().__init__()
        self.population = DynamicPopulationLayer(embed_dim, n_nodes_init, max_nodes, min_nodes)
        self.readout = GrowingLinear(n_nodes_init, n_classes)

    def forward(self, x: torch.Tensor):
        state = self.population(x)
        logits = self.readout(state)
        return logits, state

    def grow_and_sync(self, x_batch: torch.Tensor) -> bool:
        grew = self.population.maybe_grow(x_batch)
        if grew:
            self.readout.add_input(n_new=1)
        return grew

    def prune_and_sync(self, usage_threshold: float = 0.01):
        removed = self.population.prune(usage_threshold)
        if removed:
            self.readout.remove_inputs(removed)
        return removed


def rebuild_optimizer(model: nn.Module, lr: float) -> optim.Optimizer:
    """Оптимизатор нужно пересоздавать после КАЖДОГО роста/прунинга —
    старые Parameter-объекты в его state больше не существуют."""
    return optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)


# ============================================================
# 4. Самотестирующееся демо (без сети/интернета): синтетические
#    "кластеры" эмбеддингов, которые появляются по очереди —
#    сеть должна вырастить под них узлы, потом лишнее спилить.
# ============================================================
def _demo():
    torch.manual_seed(0)
    EMBED_DIM = 32
    N_CLASSES = 4

    model = DynamicTextClassifier(EMBED_DIM, n_nodes_init=4, n_classes=N_CLASSES,
                                   max_nodes=40, min_nodes=4)
    optimizer = rebuild_optimizer(model, lr=0.01)
    criterion = nn.CrossEntropyLoss()

    # 4 "истинных" смысловых кластера с разными центрами
    true_centers = torch.randn(N_CLASSES, EMBED_DIM) * 2.0

    def sample_batch(active_classes, batch_size=8):
        cls = torch.tensor([active_classes[i % len(active_classes)] for i in range(batch_size)])
        x = true_centers[cls] + torch.randn(batch_size, EMBED_DIM) * 0.3
        return x, cls

    print(f"Старт: узлов в популяции = {model.population.n_nodes}")

    # Фаза 1: сеть видит только классы 0 и 1 -> должна расти под них
    for step in range(1, 61):
        x, y = sample_batch([0, 1])
        grew = model.grow_and_sync(x)
        if grew:
            optimizer = rebuild_optimizer(model, lr=0.01)
            print(f"  [шаг {step}] вырос новый узел -> всего {model.population.n_nodes}")

        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        model.population.competitive_update(x, lr=0.03)

        if step % 20 == 0:
            print(f"  шаг {step}: loss={loss.item():.4f}, узлов={model.population.n_nodes}")

    print(f"\nПосле фазы 1 (классы 0,1): узлов = {model.population.n_nodes}")

    # Фаза 2: появляются НОВЫЕ классы 2 и 3 -> сеть должна вырасти под них тоже
    for step in range(1, 61):
        x, y = sample_batch([0, 1, 2, 3])
        grew = model.grow_and_sync(x)
        if grew:
            optimizer = rebuild_optimizer(model, lr=0.01)
            print(f"  [шаг {step}] вырос новый узел -> всего {model.population.n_nodes}")

        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        model.population.competitive_update(x, lr=0.03)

        if step % 20 == 0:
            print(f"  шаг {step}: loss={loss.item():.4f}, узлов={model.population.n_nodes}")

    print(f"\nПосле фазы 2 (классы 0,1,2,3): узлов = {model.population.n_nodes}")

    # Фаза 3: только класс 0 -> редко используемые узлы должны спилиться
    for step in range(1, 151):
        x, y = sample_batch([0])
        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        model.population.competitive_update(x, lr=0.03)

    removed = model.prune_and_sync(usage_threshold=0.05)
    if removed:
        optimizer = rebuild_optimizer(model, lr=0.01)
    print(f"\nПосле прунинга: удалено {len(removed)} узлов, осталось = {model.population.n_nodes}")

    # финальная проверка, что модель всё ещё работает (размерности согласованы)
    x, y = sample_batch([0, 1, 2, 3], batch_size=4)
    logits, state = model(x)
    print(f"\nФинальная проверка forward: logits.shape={tuple(logits.shape)}, "
          f"state.shape={tuple(state.shape)} (должно совпадать с числом узлов={model.population.n_nodes})")
    assert logits.shape == (4, N_CLASSES)
    assert state.shape[1] == model.population.n_nodes
    assert model.readout.in_features == model.population.n_nodes
    print("OK: размерности согласованы после всех рос+прунингов.")


if __name__ == "__main__":
    _demo()