
code = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dialog_agi_trainer.py
======================

Диалоговая модель с динамической популяцией нейронов, онлайн-дистилляцией
и контекстной памятью.

Возможности:
  • Динамический PopulationLayer: рост под новые темы, прунинг редких,
    SOM-подтягивание центров.
  • Дистилляция от учителя (Qwen2.5 GGUF через llama-cpp) на лету.
  • Обучение на ответах пользователя (ручная коррекция через /correct).
  • Контекст диалога: модель видит историю последних реплик.
  • Адаптивная температура генерации и top-p сэмплирование.
  • Полное сохранение состояния: веса, оптимизатор, буфер, история, топология.

Запуск:
    python dialog_agi_trainer.py --teacher_model /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf

Без учителя модель тоже работает — обучается на твоих репликах и коррекциях.
"""

import os
import json
import logging
import argparse
from collections import deque
from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.amp import autocast, GradScaler

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============================================================
# Аргументы
# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument('--teacher_model', type=str, default='qwen2.5-1.5b-instruct-q4_k_m.gguf',
                    help='Путь к GGUF-модели учителя. Если нет — обучение только на пользователе.')
parser.add_argument('--save_dir', type=str, default='./checkpoints/dialog_agi')
parser.add_argument('--n_nodes', type=int, default=128)
parser.add_argument('--pop_dim', type=int, default=128,
                    help='Фиксированная размерность проекции эмбеддинга (ширина центров)')
parser.add_argument('--hidden_dim', type=int, default=256)
parser.add_argument('--num_decoder_layers', type=int, default=4)
parser.add_argument('--num_heads', type=int, default=8)
parser.add_argument('--max_ans_len', type=int, default=48)
parser.add_argument('--max_context_len', type=int, default=3,
                    help='Сколько последних пар вопрос-ответ учитывать как контекст')
parser.add_argument('--lr', type=float, default=8e-5)
parser.add_argument('--batch_size', type=int, default=4)
parser.add_argument('--replay_size', type=int, default=800)
parser.add_argument('--train_steps_per_turn', type=int, default=2)
parser.add_argument('--save_every', type=int, default=10)
parser.add_argument('--warmup_pairs', type=int, default=200)
parser.add_argument('--warmup_steps', type=int, default=2000)
parser.add_argument('--skip_warmup', action='store_true')
parser.add_argument('--max_nodes', type=int, default=512)
parser.add_argument('--min_nodes', type=int, default=32)
parser.add_argument('--novelty_threshold', type=float, default=0.12)
parser.add_argument('--competitive_lr', type=float, default=0.015)
parser.add_argument('--prune_every', type=int, default=150)
parser.add_argument('--prune_usage_threshold', type=float, default=0.015)
parser.add_argument('--disable_dynamic', action='store_true')
parser.add_argument('--temperature', type=float, default=0.7)
parser.add_argument('--top_p', type=float, default=0.92)
args = parser.parse_args()

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Устройство: {DEVICE}")

os.makedirs(args.save_dir, exist_ok=True)
CKPT_PATH = os.path.join(args.save_dir, 'model_last.pt')
BUFFER_PATH = os.path.join(args.save_dir, 'replay_buffer.pt')
HISTORY_PATH = os.path.join(args.save_dir, 'dialogue_history.json')
CONFIG_PATH = os.path.join(args.save_dir, 'config.json')

# ============================================================
# Учитель (опционально)
# ============================================================
teacher = None
if os.path.exists(args.teacher_model):
    try:
        from llama_cpp import Llama
        teacher = Llama(model_path=args.teacher_model, n_ctx=2048, n_threads=4, verbose=False)
        logger.info(f"Учитель загружен: {args.teacher_model}")
    except Exception as e:
        logger.warning(f"Не удалось загрузить учителя ({e}). Работаю без него.")
else:
    logger.warning(f"Файл учителя не найден. Обучение только на пользовательских репликах.")


def teacher_answer(user_text: str, context: str = "", max_tokens: int = 70) -> Optional[str]:
    """Спросить учителя с учётом контекста диалога."""
    if teacher is None:
        return None
    prompt = (
        "Ты дружелюбный ассистент. Отвечай кратко, по делу, учитывая контекст разговора.\n"
    )
    if context:
        prompt += f"Контекст:\n{context}\n"
    prompt += f"Пользователь: {user_text}\nАссистент:"
    try:
        resp = teacher.create_completion(prompt, max_tokens=max_tokens, temperature=0.5, stop=["Пользователь:"])
        text = resp['choices'][0]['text'].strip()
        return text if len(text) > 1 else None
    except Exception as e:
        logger.warning(f"Учитель не ответил: {e}")
        return None


# ============================================================
# Токенизатор и энкодер
# ============================================================
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer

student_tokenizer = AutoTokenizer.from_pretrained('gpt2')
student_tokenizer.add_special_tokens({
    'bos_token': '<START>', 'eos_token': '<END>', 'pad_token': '<PAD>',
    'sep_token': '<SEP>', 'additional_special_tokens': ['<USER>', '<BOT>']
})
student_tokenizer.pad_token_id = 0
VOCAB_SIZE = len(student_tokenizer)

logger.info("Загрузка sentence-encoder (all-MiniLM-L6-v2)...")
sentence_encoder = SentenceTransformer('all-MiniLM-L6-v2')
EMBED_DIM = 384

# ============================================================
# Динамический Population-слой + GrowingLinear
# ============================================================
class DynamicPopulationLayer(nn.Module):
    def __init__(self, in_dim: int, n_nodes_init: int, max_nodes: int, min_nodes: int,
                 init_scale: float = 0.3, novelty_threshold: float = 0.15, usage_decay: float = 0.97):
        super().__init__()
        self.in_dim = in_dim
        self.max_nodes = max_nodes
        self.min_nodes = min_nodes
        self.novelty_threshold = novelty_threshold
        self.usage_decay = usage_decay
        self.centers = nn.Parameter(torch.randn(n_nodes_init, in_dim) * init_scale)
        self.log_sigma = nn.Parameter(torch.zeros(n_nodes_init))
        self.register_buffer('usage', torch.ones(n_nodes_init) * 0.5)
        self.register_buffer('age', torch.zeros(n_nodes_init))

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
            self.age += 1
            self.age[winner_idx] = 0
        return response

    @torch.no_grad()
    def competitive_update(self, z: torch.Tensor, lr: float = 0.02, neighborhood: int = 2):
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)
        dist_sq = (diff ** 2).sum(dim=2)
        winners = dist_sq.argmin(dim=1)
        for b in range(z.size(0)):
            w = winners[b].item()
            lo, hi = max(0, w - neighborhood), min(self.n_nodes, w + neighborhood + 1)
            for idx in range(lo, hi):
                falloff = 1.0 / (1.0 + abs(idx - w))
                self.centers[idx] += lr * falloff * (z[b] - self.centers[idx])

    @torch.no_grad()
    def maybe_grow(self, z: torch.Tensor) -> bool:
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
            self.age = torch.cat([self.age, torch.tensor([0.0], device=self.age.device)])
            return True
        return False

    @torch.no_grad()
    def prune(self, usage_threshold: float = 0.015) -> List[int]:
        if self.n_nodes <= self.min_nodes:
            return []
        # Удаляем старые И редко используемые (возраст > 100 и usage низкий)
        old_and_unused = (self.age > 100) & (self.usage < usage_threshold * 2)
        keep_mask = (self.usage > usage_threshold) | (~old_and_unused)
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
        self.age = self.age[keep_mask]
        return removed_idx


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
        keep_mask[torch.tensor(idx_list, device=self.weight.device)] = False
        self.weight = nn.Parameter(self.weight.data[:, keep_mask])


# ============================================================
# Transformer Decoder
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
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)
        ])
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, tgt, memory, tgt_mask=None):
        for layer in self.layers:
            tgt = layer(tgt, memory, tgt_mask)
        return self.fc_out(tgt)


# ============================================================
# Основная модель с контекстом
# ============================================================
class PopulationLM(nn.Module):
    def __init__(self, embed_dim, pop_dim, n_nodes_init, max_nodes, min_nodes,
                 hidden_dim, num_decoder_layers, num_heads, vocab_size, max_len,
                 novelty_threshold=0.15, dropout=0.1):
        super().__init__()
        self.embed_proj = nn.Linear(embed_dim, pop_dim)
        self.population = DynamicPopulationLayer(pop_dim, n_nodes_init, max_nodes, min_nodes,
                                                  novelty_threshold=novelty_threshold)
        self.state_proj = GrowingLinear(n_nodes_init, hidden_dim)
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.pos_encoding = nn.Embedding(max_len, hidden_dim)
        self.context_proj = nn.Linear(hidden_dim, hidden_dim)
        self.decoder = TransformerDecoder(
            d_model=hidden_dim, nhead=num_heads, num_layers=num_decoder_layers,
            dim_feedforward=4 * hidden_dim, vocab_size=vocab_size, dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)
        self.max_len = max_len

    def encode_context(self, question_emb: torch.Tensor, prev_memory: Optional[torch.Tensor] = None):
        """Кодируем текущий вопрос + необязательное предыдущее состояние."""
        x = self.embed_proj(question_emb)
        state = self.population(x)
        memory = self.state_proj(state).unsqueeze(1)
        if prev_memory is not None:
            # Простое смешивание: текущее состояние + контекст
            memory = memory + 0.3 * self.context_proj(prev_memory)
        return memory

    def forward(self, question_emb, answer_tokens, prev_memory=None):
        memory = self.encode_context(question_emb, prev_memory)
        token_emb = self.token_embedding(answer_tokens)
        positions = torch.arange(answer_tokens.size(1), device=answer_tokens.device).unsqueeze(0)
        tgt = self.dropout(token_emb + self.pos_encoding(positions))
        tgt_mask = torch.triu(torch.ones(answer_tokens.size(1), answer_tokens.size(1),
                                          device=answer_tokens.device), diagonal=1).bool()
        return self.decoder(tgt, memory, tgt_mask)

    @torch.no_grad()
    def generate(self, question_emb, start_token, end_token, max_len, temperature=0.7, top_p=0.92,
                 prev_memory=None):
        self.eval()
        memory = self.encode_context(question_emb, prev_memory)
        generated = [start_token]
        for _ in range(max_len):
            tgt_tokens = torch.tensor([generated], device=question_emb.device)
            token_emb = self.token_embedding(tgt_tokens)
            positions = torch.arange(tgt_tokens.size(1), device=question_emb.device).unsqueeze(0)
            tgt = self.dropout(token_emb + self.pos_encoding(positions))
            tgt_mask = torch.triu(torch.ones(tgt.size(1), tgt.size(1), device=question_emb.device),
                                  diagonal=1).bool()
            logits = self.decoder(tgt, memory, tgt_mask)[:, -1, :] / temperature

            # Top-p (nucleus) filtering
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()
            generated.append(next_token)
            if next_token == end_token:
                break
        return generated, memory

    def observe_and_grow(self, question_emb_batch: torch.Tensor) -> bool:
        x = self.embed_proj(question_emb_batch)
        grew = self.population.maybe_grow(x)
        if grew:
            self.state_proj.add_input(1)
        return grew

    def competitive_update(self, question_emb_batch: torch.Tensor, lr: float = 0.02):
        with torch.no_grad():
            x = self.embed_proj(question_emb_batch)
        self.population.competitive_update(x, lr=lr)

    def prune(self, usage_threshold: float = 0.015) -> List[int]:
        removed = self.population.prune(usage_threshold)
        if removed:
            self.state_proj.remove_inputs(removed)
        return removed


# ============================================================
# Replay Buffer с приоритетом на свежие примеры
# ============================================================
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
        self.weights = deque(maxlen=capacity)

    def add(self, question_emb: torch.Tensor, answer_tokens: torch.Tensor, weight: float = 1.0):
        self.buffer.append((question_emb.cpu(), answer_tokens.cpu()))
        self.weights.append(weight)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        import random
        # Чем свежее — тем выше шанс (экспоненциальное сглаживание)
        probs = np.array(self.weights) * np.linspace(0.5, 1.5, len(self.weights))
        probs = probs / probs.sum()
        idxs = np.random.choice(len(self.buffer), size=min(batch_size, len(self.buffer)),
                                replace=False, p=probs)
        batch = [self.buffer[i] for i in idxs]
        q_embs = torch.stack([b[0] for b in batch]).to(DEVICE)
        ans = torch.stack([b[1] for b in batch]).to(DEVICE)
        w = torch.tensor([self.weights[i] for i in idxs], device=DEVICE)
        return q_embs, ans, w

    def __len__(self):
        return len(self.buffer)

    def save(self, path):
        torch.save({'buffer': list(self.buffer), 'weights': list(self.weights)}, path)

    def load(self, path):
        if os.path.exists(path):
            data = torch.load(path, weights_only=False)
            self.buffer = deque(data['buffer'], maxlen=self.buffer.maxlen)
            self.weights = deque(data['weights'], maxlen=self.weights.maxlen)
            logger.info(f"Replay buffer загружен: {len(self.buffer)} примеров")


# ============================================================
# История диалога
# ============================================================
class DialogueHistory:
    def __init__(self, max_turns: int = 6):
        self.turns = deque(maxlen=max_turns)
        self.last_memory = None

    def add(self, user: str, bot: str):
        self.turns.append((user, bot))

    def get_context_text(self) -> str:
        lines = []
        for u, b in self.turns:
            lines.append(f"Пользователь: {u}")
            lines.append(f"Ассистент: {b}")
        return "\n".join(lines)

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(list(self.turns), f, ensure_ascii=False, indent=2)

    def load(self, path):
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.turns = deque(data, maxlen=self.turns.maxlen)


# ============================================================
# Инициализация / загрузка
# ============================================================
resume_ckpt = None
pop_dim = args.pop_dim
n_nodes_init = args.n_nodes
if os.path.exists(CKPT_PATH):
    resume_ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    pop_dim = resume_ckpt.get('pop_dim', pop_dim)
    n_nodes_init = resume_ckpt.get('n_nodes', n_nodes_init)
    logger.info(f"Найден чекпоинт: pop_dim={pop_dim}, узлов={n_nodes_init}")
else:
    logger.info("Чекпоинт не найден, начинаю с нуля")

config = {
    'embed_dim': EMBED_DIM,
    'pop_dim': pop_dim,
    'n_nodes_init': n_nodes_init,
    'max_nodes': args.max_nodes,
    'min_nodes': args.min_nodes,
    'hidden_dim': args.hidden_dim,
    'num_decoder_layers': args.num_decoder_layers,
    'num_heads': args.num_heads,
    'vocab_size': VOCAB_SIZE,
    'max_len': args.max_ans_len,
    'novelty_threshold': args.novelty_threshold,
}
with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
    json.dump(config, f, indent=2, ensure_ascii=False)
student_tokenizer.save_pretrained(args.save_dir)

model = PopulationLM(**config, dropout=0.1).to(DEVICE)


def rebuild_optimizer() -> optim.Optimizer:
    return optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)


optimizer = rebuild_optimizer()
scaler = GradScaler(device=DEVICE.type, enabled=(DEVICE.type == 'cuda'))
replay = ReplayBuffer(capacity=args.replay_size)
replay.load(BUFFER_PATH)
history = DialogueHistory(max_turns=args.max_context_len * 2)
history.load(HISTORY_PATH)

global_step = 0
if resume_ckpt is not None:
    model.load_state_dict(resume_ckpt['model_state_dict'])
    optimizer.load_state_dict(resume_ckpt['optimizer_state_dict'])
    global_step = resume_ckpt.get('step', 0)
    history.last_memory = resume_ckpt.get('last_memory', None)
    if history.last_memory is not None:
        history.last_memory = history.last_memory.to(DEVICE)
    logger.info(f"Чекпоинт загружен, шаг {global_step}")


def save_checkpoint():
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'step': global_step,
        'pop_dim': pop_dim,
        'n_nodes': model.population.n_nodes,
        'last_memory': history.last_memory.cpu() if history.last_memory is not None else None,
    }, CKPT_PATH)
    replay.save(BUFFER_PATH)
    history.save(HISTORY_PATH)
    logger.info(f"Сохранено: шаг {global_step}, узлов={model.population.n_nodes}")


# ============================================================
# Утилиты
# ============================================================
START_ID = student_tokenizer.bos_token_id
END_ID = student_tokenizer.eos_token_id


def encode_text(text: str) -> torch.Tensor:
    emb = sentence_encoder.encode([text], convert_to_numpy=True)[0]
    return torch.tensor(emb, dtype=torch.float32, device=DEVICE).unsqueeze(0)


def student_generate(user_text: str) -> str:
    context = history.get_context_text()
    full_input = context + "\nПользователь: " + user_text if context else user_text
    emb = encode_text(full_input)

    ids, mem = model.generate(
        emb, START_ID, END_ID, args.max_ans_len,
        temperature=args.temperature, top_p=args.top_p,
        prev_memory=history.last_memory
    )
    history.last_memory = mem.detach()

    if END_ID in ids:
        ids = ids[1:ids.index(END_ID)]
    else:
        ids = ids[1:]
    text = student_tokenizer.decode(ids, skip_special_tokens=True).strip()
    return text if text else "(думаю...)"


def add_training_pair(question_text: str, answer_text: str, weight: float = 1.0):
    global optimizer
    context = history.get_context_text()
    full_input = context + "\nПользователь: " + question_text if context else question_text
    q_emb = sentence_encoder.encode([full_input], convert_to_numpy=True)[0]
    q_emb_t = torch.tensor(q_emb, dtype=torch.float32)

    if not args.disable_dynamic:
        q_batch_dev = q_emb_t.unsqueeze(0).to(DEVICE)
        grew = model.observe_and_grow(q_batch_dev)
        if grew:
            optimizer = rebuild_optimizer()
            logger.info(f"[рост] узел под '{question_text[:40]}', всего: {model.population.n_nodes}")
        model.competitive_update(q_batch_dev, lr=args.competitive_lr)

    tokenized = student_tokenizer(
        '<START> ' + answer_text + ' <END>',
        padding='max_length', max_length=args.max_ans_len,
        truncation=True, return_tensors='pt'
    )
    ans_tokens = tokenized['input_ids'][0]
    ans_tokens[ans_tokens == student_tokenizer.pad_token_id] = 0
    replay.add(q_emb_t, ans_tokens, weight=weight)


def train_one_step() -> Optional[float]:
    global global_step, optimizer
    if len(replay) < 1:
        return None
    model.train()
    q_batch, a_batch, w_batch = replay.sample(args.batch_size)
    optimizer.zero_grad()
    with autocast(device_type=DEVICE.type, enabled=(DEVICE.type == 'cuda')):
        logits = model(q_batch, a_batch, prev_memory=None)
        loss = nn.CrossEntropyLoss(ignore_index=0)(logits.reshape(-1, logits.size(-1)), a_batch.reshape(-1))
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    global_step += 1

    if not args.disable_dynamic and args.prune_every > 0 and global_step % args.prune_every == 0:
        removed = model.prune(args.prune_usage_threshold)
        if removed:
            optimizer = rebuild_optimizer()
            logger.info(f"[прунинг] удалено {len(removed)} узлов, осталось: {model.population.n_nodes}")

    return loss.item()


# ============================================================
# Warmup
# ============================================================
SEED_QUESTIONS = [
    "Привет", "Как дела?", "Как тебя зовут?", "Что ты умеешь?",
    "Расскажи о себе", "Какая сегодня погода?", "Сколько времени?",
    "Что такое искусственный интеллект?", "Как работает нейросеть?",
    "Что такое машинное обучение?", "Расскажи анекдот",
    "Помоги мне с python", "Что ты думаешь о жизни?",
    "Какой твой любимый цвет?", "Сколько будет 2+2?",
    "Объясни квантовую физику простыми словами",
    "Что нового в мире?", "Какие книги ты посоветуешь?",
    "Как приготовить яичницу?", "Что такое любовь?",
    "Где находится Эйфелева башня?", "Кто написал Войну и мир?",
    "Как выучить английский язык?", "Что такое блокчейн?",
    "Посоветуй фильм на вечер", "Как побороть лень?",
    "Что делать, если скучно?", "Расскажи интересный факт",
    "Как работает интернет?", "Что такое чёрная дыра?",
    "Спокойной ночи", "Доброе утро", "Пока", "Спасибо",
    "Извини, не понял", "Повтори, пожалуйста",
]


def run_warmup():
    if args.skip_warmup or teacher is None or args.warmup_pairs <= 0:
        if teacher is None:
            logger.warning("Учитель не загружен — разогрев пропущен.")
        return
    logger.info(f"Разогрев: собираю {args.warmup_pairs} пар...")
    collected = 0
    i = 0
    while collected < args.warmup_pairs:
        q = SEED_QUESTIONS[i % len(SEED_QUESTIONS)]
        i += 1
        a = teacher_answer(q)
        if a:
            add_training_pair(q, a, weight=1.0)
            collected += 1
        if collected % 20 == 0:
            logger.info(f"  собрано {collected}/{args.warmup_pairs}")

    logger.info(f"Разогрев: {args.warmup_steps} шагов...")
    for step in range(1, args.warmup_steps + 1):
        loss = train_one_step()
        if step % 100 == 0:
            logger.info(f"  шаг {step}/{args.warmup_steps}, loss={loss:.4f}")
    save_checkpoint()
    logger.info(f"Разогрев завершён. Узлов: {model.population.n_nodes}")
    logger.info(f"  'Привет' -> {student_generate('Привет')}")


# ============================================================
# Диалоговый цикл
# ============================================================
def main():
    run_warmup()
    print("=" * 70)
    print("Диалог с обучением на лету.")
    print("Команды:")
    print("  /exit        — выйти и сохранить")
    print("  /save        — сохранить чекпоинт")
    print("  /correct X   — сказать, что правильный ответ был X (обучение)")
    print("  /temp X      — установить температуру генерации (0.1–1.5)")
    print("  /status      — показать статус модели (узлы, шаги, буфер)")
    print("=" * 70)

    try:
        while True:
            user_text = input("\nВы: ").strip()
            if not user_text:
                continue

            # Команды
            if user_text in ('/exit', '/quit'):
                save_checkpoint()
                print("Сохранено. Пока!")
                break
            if user_text == '/save':
                save_checkpoint()
                continue
            if user_text.startswith('/temp '):
                try:
                    args.temperature = float(user_text.split()[1])
                    print(f"Температура: {args.temperature}")
                except:
                    print("Использование: /temp 0.7")
                continue
            if user_text == '/status':
                print(f"Узлов: {model.population.n_nodes} | Шагов: {global_step} | Буфер: {len(replay)} | Temp: {args.temperature}")
                continue
            if user_text.startswith('/correct '):
                correct_answer = user_text[9:].strip()
                if correct_answer and history.turns:
                    last_q = history.turns[-1][0]
                    add_training_pair(last_q, correct_answer, weight=2.0)
                    for _ in range(args.train_steps_per_turn * 2):
                        train_one_step()
                    print(f"[обучение на коррекции] вес 2.0, шаг {global_step}")
                continue

            # 1. Генерация ответа студента
            student_reply = student_generate(user_text)
            print(f"Модель: {student_reply}")
            history.add(user_text, student_reply)

            # 2. Получаем целевой ответ для обучения
            target = teacher_answer(user_text, context=history.get_context_text())
            source = "учитель"

            if target is None:
                print("(учитель недоступен — введите правильный ответ или Enter)")
                manual = input("Правильный ответ: ").strip()
                if manual:
                    target = manual
                    source = "пользователь"
                else:
                    target = None

            # 3. Обучение
            if target:
                weight = 1.5 if source == "пользователь" else 1.0
                add_training_pair(user_text, target, weight=weight)
                for _ in range(args.train_steps_per_turn):
                    loss = train_one_step()
                if loss is not None:
                    print(f"[обучение] источник={source}, шаг {global_step}, loss={loss:.4f}, буфер={len(replay)}")
                if global_step % args.save_every == 0:
                    save_checkpoint()

    except KeyboardInterrupt:
        print("\nПрервано — сохраняю...")
        save_checkpoint()


if __name__ == "__main__":
    main()
'''

with open('/mnt/agents/output/dialog_agi_trainer.py', 'w', encoding='utf-8') as f:
    f.write(code)

print("Файл сохранён.")
