#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
model.py
========

Архитектура модели, собранная из ваших PopulationLM.py / PopulationLMA.py /
dialog_learner.py в одну согласованную версию:

  - DynamicPopulationLayer — population-слой, который растёт под новые
    непохожие входы, спиливает редко используемые узлы и дополнительно
    подтягивается конкурентным (SOM-style) правилом поверх backprop.
    Взято из PopulationLMA.py (самая полная версия, а не фиксированная
    из dialog_learner.py).
  - GrowingLinear — линейный слой, синхронно растущий/сжимающийся с
    числом узлов популяции.
  - TransformerDecoder(Layer) — декодер ответа поверх "состояния" популяции.
  - PopulationLM — модель целиком: embed_proj -> population -> state_proj
    -> Transformer-decoder -> логиты по словарю.
  - ReplayBuffer — буфер обучающих пар (вопрос-эмбеддинг, токены ответа)
    с сохранением/загрузкой на диск.

Здесь нет argparse, чтения gguf-учителя и диалогового цикла — это вынесено
в runtime.py / train.py / chat.py, чтобы модуль можно было переиспользовать
и тестировать отдельно.
"""

from collections import deque
from typing import List, Tuple

import torch
import torch.nn as nn


# ============================================================
# 1. Динамический population-слой
# ============================================================
class DynamicPopulationLayer(nn.Module):
    def __init__(self, in_dim: int, n_nodes_init: int, max_nodes: int, min_nodes: int,
                 init_scale: float = 0.3, novelty_threshold: float = 0.15,
                 usage_decay: float = 0.97):
        super().__init__()
        self.in_dim = in_dim
        self.max_nodes = max_nodes
        self.min_nodes = min_nodes
        self.novelty_threshold = novelty_threshold
        self.usage_decay = usage_decay

        self.centers = nn.Parameter(torch.randn(n_nodes_init, in_dim) * init_scale)
        self.log_sigma = nn.Parameter(torch.zeros(n_nodes_init))
        # usage — EMA того, как часто узел оказывается "победителем" (для прунинга)
        self.register_buffer('usage', torch.ones(n_nodes_init) * 0.5)

    @property
    def n_nodes(self) -> int:
        return self.centers.shape[0]

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)
        dist_sq = (diff ** 2).sum(dim=2)
        sigma = torch.exp(self.log_sigma).unsqueeze(0) + 1e-6
        response = torch.exp(-dist_sq / (2 * sigma ** 2))

        with torch.no_grad():
            winner_idx = response.argmax(dim=1)
            win_count = torch.bincount(winner_idx, minlength=self.n_nodes).float()
            win_rate = win_count / max(1, z.size(0))
            self.usage.mul_(self.usage_decay).add_(win_rate * (1 - self.usage_decay))

        return response

    @torch.no_grad()
    def competitive_update(self, z: torch.Tensor, lr: float = 0.02, neighborhood: int = 1):
        """SOM-style подтягивание центров к недавним входам, вне backprop."""
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)
        dist_sq = (diff ** 2).sum(dim=2)
        winners = dist_sq.argmin(dim=1)
        for b in range(z.size(0)):
            w = winners[b].item()
            lo, hi = max(0, w - neighborhood), min(self.n_nodes, w + neighborhood + 1)
            for idx in range(lo, hi):
                falloff = 1.0 / (1 + abs(idx - w))
                self.centers[idx] += lr * falloff * (z[b] - self.centers[idx])

    @torch.no_grad()
    def maybe_grow(self, z: torch.Tensor) -> bool:
        """Если вход не похож ни на один центр — родить новый узел. True, если добавлен."""
        if self.n_nodes >= self.max_nodes:
            return False
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)
        dist_sq = (diff ** 2).sum(dim=2)
        sigma = torch.exp(self.log_sigma).unsqueeze(0) + 1e-6
        response = torch.exp(-dist_sq / (2 * sigma ** 2))
        max_resp, _ = response.max(dim=1)
        worst_idx = max_resp.argmin().item()
        if max_resp[worst_idx].item() < self.novelty_threshold:
            new_center = z[worst_idx].detach().clone().unsqueeze(0)
            new_sigma = self.log_sigma.mean().detach().clone().unsqueeze(0)
            self.centers = nn.Parameter(torch.cat([self.centers.data, new_center], dim=0))
            self.log_sigma = nn.Parameter(torch.cat([self.log_sigma.data, new_sigma], dim=0))
            self.usage = torch.cat([self.usage, torch.tensor([0.5], device=self.usage.device)])
            return True
        return False

    @torch.no_grad()
    def prune(self, usage_threshold: float = 0.02) -> List[int]:
        """Удалить редко "побеждающие" узлы, но не ниже min_nodes."""
        if self.n_nodes <= self.min_nodes:
            return []
        keep_mask = self.usage > usage_threshold
        n_keep = int(keep_mask.sum().item())
        if n_keep < self.min_nodes:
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
# 2. Линейный слой, растущий/сжимающийся по входу синхронно с
#    DynamicPopulationLayer (иначе state_proj сломается при первом
#    же изменении числа узлов).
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
    def remove_inputs(self, idx_list: List[int]):
        if not idx_list:
            return
        keep_mask = torch.ones(self.in_features, dtype=torch.bool, device=self.weight.device)
        keep_mask[idx_list] = False
        self.weight = nn.Parameter(self.weight.data[:, keep_mask])


# ============================================================
# 3. Transformer-декодер ответа
# ============================================================
class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, tgt, memory, tgt_mask=None):
        attn_out, _ = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask)
        tgt = self.norm1(tgt + self.dropout(attn_out))
        cross_out, _ = self.cross_attn(tgt, memory, memory)
        tgt = self.norm2(tgt + self.dropout(cross_out))
        ff_out = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        return self.norm3(tgt + self.dropout(ff_out))


class TransformerDecoder(nn.Module):
    def __init__(self, d_model, nhead, num_layers, dim_feedforward, vocab_size, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)])
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, tgt, memory, tgt_mask=None):
        for layer in self.layers:
            tgt = layer(tgt, memory, tgt_mask)
        return self.fc_out(tgt)


# ============================================================
# 4. Итоговая модель
# ============================================================
class PopulationLM(nn.Module):
    def __init__(self, embed_dim, pop_dim, n_nodes_init, max_nodes, min_nodes,
                 hidden_dim, num_decoder_layers, num_heads, vocab_size, max_len,
                 novelty_threshold=0.15, dropout=0.1):
        super().__init__()
        # pop_dim — ФИКСИРОВАННАЯ размерность признакового пространства центров.
        # n_nodes — КОЛИЧЕСТВО центров, оно и меняется во время работы.
        self.embed_proj = nn.Linear(embed_dim, pop_dim)
        self.population = DynamicPopulationLayer(pop_dim, n_nodes_init, max_nodes, min_nodes,
                                                  novelty_threshold=novelty_threshold)
        self.state_proj = GrowingLinear(n_nodes_init, hidden_dim)
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.pos_encoding = nn.Embedding(max_len, hidden_dim)
        self.decoder = TransformerDecoder(d_model=hidden_dim, nhead=num_heads, num_layers=num_decoder_layers,
                                           dim_feedforward=4 * hidden_dim, vocab_size=vocab_size, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.max_len = max_len

    def forward(self, question_emb: torch.Tensor, answer_tokens: torch.Tensor) -> torch.Tensor:
        x = self.embed_proj(question_emb)
        state = self.population(x)
        memory = self.state_proj(state).unsqueeze(1)
        token_emb = self.token_embedding(answer_tokens)
        positions = torch.arange(answer_tokens.size(1), device=answer_tokens.device).unsqueeze(0)
        tgt = self.dropout(token_emb + self.pos_encoding(positions))
        tgt_mask = torch.triu(torch.ones(answer_tokens.size(1), answer_tokens.size(1),
                                          device=answer_tokens.device), diagonal=1).bool()
        return self.decoder(tgt, memory, tgt_mask)

    @torch.no_grad()
    def generate(self, question_emb: torch.Tensor, start_token: int, end_token: int, max_len: int) -> List[int]:
        was_training = self.training
        self.eval()
        x = self.embed_proj(question_emb)
        state = self.population(x)
        memory = self.state_proj(state).unsqueeze(1)
        generated = [start_token]
        for _ in range(max_len):
            tgt_tokens = torch.tensor([generated], device=question_emb.device)
            token_emb = self.token_embedding(tgt_tokens)
            positions = torch.arange(tgt_tokens.size(1), device=question_emb.device).unsqueeze(0)
            tgt = self.dropout(token_emb + self.pos_encoding(positions))
            tgt_mask = torch.triu(torch.ones(tgt.size(1), tgt.size(1), device=question_emb.device),
                                   diagonal=1).bool()
            logits = self.decoder(tgt, memory, tgt_mask)
            next_token = logits[:, -1, :].argmax(dim=-1).item()
            generated.append(next_token)
            if next_token == end_token:
                break
        if was_training:
            self.train()
        return generated

    def observe_and_grow(self, question_emb_batch: torch.Tensor) -> bool:
        """Проверить, не пора ли вырастить новый узел под этот батч эмбеддингов,
        и синхронно расширить state_proj. Возвращает True, если узел добавлен."""
        with torch.no_grad():
            x = self.embed_proj(question_emb_batch)
        grew = self.population.maybe_grow(x)
        if grew:
            self.state_proj.add_input(1)
        return grew

    def competitive_update(self, question_emb_batch: torch.Tensor, lr: float = 0.02):
        with torch.no_grad():
            x = self.embed_proj(question_emb_batch)
        self.population.competitive_update(x, lr=lr)

    def prune(self, usage_threshold: float = 0.02) -> List[int]:
        """Удалить редко используемые узлы, синхронно сжав state_proj."""
        removed = self.population.prune(usage_threshold)
        if removed:
            self.state_proj.remove_inputs(removed)
        return removed


# ============================================================
# 5. Replay buffer (обучающие пары, с сохранением на диск)
# ============================================================
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def add(self, question_emb: torch.Tensor, answer_tokens: torch.Tensor):
        self.buffer.append((question_emb.cpu(), answer_tokens.cpu()))

    def sample(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        import random
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        q_embs = torch.stack([b[0] for b in batch]).to(device)
        ans = torch.stack([b[1] for b in batch]).to(device)
        return q_embs, ans

    def __len__(self):
        return len(self.buffer)

    def save(self, path: str):
        torch.save(list(self.buffer), path)

    def load(self, path: str):
        import os
        if os.path.exists(path):
            data = torch.load(path, weights_only=False)
            self.buffer = deque(data, maxlen=self.buffer.maxlen)
