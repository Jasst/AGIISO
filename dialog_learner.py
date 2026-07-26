#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dialog_learner.py
==================

Прототип: диалоговая модель на PopulationLayer + Transformer-декодер,
которая обучается ОНЛАЙН, прямо во время разговора.

Идея:
  - Вы пишете реплику.
  - Модель сразу генерирует свой ответ (student, PopulationLM).
  - Параллельно локальный "учитель" (Qwen2.5 GGUF, llama-cpp) даёт
    эталонный ответ на ту же реплику.
  - Пара (ваша реплика -> ответ учителя) кладётся в replay buffer
    и используется как обучающий пример — модель тут же делает
    градиентный шаг (дистилляция знаний "на лету").
  - Каждые N шагов сохраняется чекпоинт (веса, оптимизатор, буфер),
    поэтому модель продолжает учиться между запусками, а не с нуля.

Это НЕ "AGI" и не растущая/меняющая топологию сеть — количество узлов
PopulationLayer фиксировано и обучается градиентом, как обычный слой.
Но это рабочий цикл "говорю -> учится -> в следующий раз отвечает лучше".

Запуск:
    python dialog_learner.py --teacher_model /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf

Требования: torch, transformers, sentence-transformers, llama-cpp-python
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
from torch.amp import autocast, GradScaler

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============================================================
# Аргументы
# ============================================================
parser = argparse.ArgumentParser()
parser.add_argument('--teacher_model', type=str, default='qwen2.5-1.5b-instruct-q4_k_m.gguf',
                     help='Путь к GGUF-модели учителя. Если файла нет — обучение будет идти '
                          'только на ваших собственных репликах как ответах (без учителя).')
parser.add_argument('--save_dir', type=str, default='./checkpoints/dialog_learner')
parser.add_argument('--n_nodes', type=int, default=128)
parser.add_argument('--hidden_dim', type=int, default=256)
parser.add_argument('--num_decoder_layers', type=int, default=4)
parser.add_argument('--num_heads', type=int, default=8)
parser.add_argument('--max_ans_len', type=int, default=40)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--batch_size', type=int, default=4)
parser.add_argument('--replay_size', type=int, default=500)
parser.add_argument('--train_steps_per_turn', type=int, default=1)
parser.add_argument('--save_every', type=int, default=10, help='Сохранять чекпоинт каждые N обучающих шагов')
parser.add_argument('--warmup_pairs', type=int, default=200,
                     help='Сколько QA-пар сгенерировать учителем автоматически перед стартом чата')
parser.add_argument('--warmup_steps', type=int, default=2000,
                     help='Сколько градиентных шагов сделать на этих парах перед стартом чата')
parser.add_argument('--skip_warmup', action='store_true', help='Пропустить разогрев и сразу начать чат')
args = parser.parse_args()

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Устройство: {DEVICE}")

os.makedirs(args.save_dir, exist_ok=True)
CKPT_PATH = os.path.join(args.save_dir, 'model_last.pt')
BUFFER_PATH = os.path.join(args.save_dir, 'replay_buffer.pt')
CONFIG_PATH = os.path.join(args.save_dir, 'config.json')

# ============================================================
# Учитель (опционально)
# ============================================================
teacher = None
if os.path.exists(args.teacher_model):
    try:
        from llama_cpp import Llama
        teacher = Llama(model_path=args.teacher_model, n_ctx=1024, n_threads=4, verbose=False)
        logger.info(f"Учитель загружен: {args.teacher_model}")
    except Exception as e:
        logger.warning(f"Не удалось загрузить учителя ({e}). Продолжаю без него.")
else:
    logger.warning(f"Файл учителя {args.teacher_model} не найден. "
                    f"Обучение будет идти на ваших собственных репликах как ответах.")


def teacher_answer(user_text: str, max_tokens: int = 60) -> Optional[str]:
    """Спросить учителя, что бы он ответил на реплику пользователя."""
    if teacher is None:
        return None
    prompt = (
        "Ты дружелюбный ассистент. Ответь кратко и по делу на реплику пользователя.\n"
        f"Пользователь: {user_text}\nАссистент:"
    )
    try:
        resp = teacher.create_completion(prompt, max_tokens=max_tokens, temperature=0.6, stop=["Пользователь:"])
        text = resp['choices'][0]['text'].strip()
        return text if len(text) > 1 else None
    except Exception as e:
        logger.warning(f"Учитель не смог ответить: {e}")
        return None


# ============================================================
# Токенизатор и энкодер вопросов
# ============================================================
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer

student_tokenizer = AutoTokenizer.from_pretrained('gpt2')
student_tokenizer.add_special_tokens({'bos_token': '<START>', 'eos_token': '<END>', 'pad_token': '<PAD>'})
student_tokenizer.pad_token_id = 0
VOCAB_SIZE = len(student_tokenizer)

logger.info("Загрузка sentence-encoder (all-MiniLM-L6-v2)...")
sentence_encoder = SentenceTransformer('all-MiniLM-L6-v2')
EMBED_DIM = 384

# ============================================================
# Модель: PopulationLayer + Transformer-декодер
# (архитектура как в ваших AGI1/AGI2, вынесена без изменений сути)
# ============================================================
class PopulationLayer(nn.Module):
    def __init__(self, in_dim: int, n_nodes: int, init_scale: float = 0.1):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(n_nodes, in_dim) * init_scale)
        self.log_sigma = nn.Parameter(torch.zeros(n_nodes))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)
        dist_sq = (diff ** 2).sum(dim=2)
        sigma = torch.exp(self.log_sigma).unsqueeze(0) + 1e-6
        return torch.exp(-dist_sq / (2 * sigma ** 2))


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


class PopulationLM(nn.Module):
    def __init__(self, embed_dim, n_nodes, hidden_dim, num_decoder_layers, num_heads,
                 vocab_size, max_len, dropout=0.1):
        super().__init__()
        self.embed_proj = nn.Linear(embed_dim, n_nodes)
        self.population = PopulationLayer(n_nodes, n_nodes)
        self.state_proj = nn.Linear(n_nodes, hidden_dim)
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.pos_encoding = nn.Embedding(max_len, hidden_dim)
        self.decoder = TransformerDecoder(d_model=hidden_dim, nhead=num_heads, num_layers=num_decoder_layers,
                                          dim_feedforward=4 * hidden_dim, vocab_size=vocab_size, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.max_len = max_len

    def forward(self, question_emb, answer_tokens):
        x = self.embed_proj(question_emb)
        state = self.population(x)
        memory = self.state_proj(state).unsqueeze(1)
        token_emb = self.token_embedding(answer_tokens)
        positions = torch.arange(answer_tokens.size(1), device=answer_tokens.device).unsqueeze(0)
        tgt = self.dropout(token_emb + self.pos_encoding(positions))
        tgt_mask = torch.triu(torch.ones(answer_tokens.size(1), answer_tokens.size(1),
                                          device=answer_tokens.device), diagonal=1).bool()
        return self.decoder(tgt, memory, tgt_mask)

    def generate(self, question_emb, start_token, end_token, max_len):
        self.eval()
        with torch.no_grad():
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
            return generated


# ============================================================
# Replay buffer (с сохранением на диск)
# ============================================================
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def add(self, question_emb: torch.Tensor, answer_tokens: torch.Tensor):
        self.buffer.append((question_emb.cpu(), answer_tokens.cpu()))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        import random
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        q_embs = torch.stack([b[0] for b in batch]).to(DEVICE)
        ans = torch.stack([b[1] for b in batch]).to(DEVICE)
        return q_embs, ans

    def __len__(self):
        return len(self.buffer)

    def save(self, path):
        torch.save(list(self.buffer), path)

    def load(self, path):
        if os.path.exists(path):
            data = torch.load(path, weights_only=False)
            self.buffer = deque(data, maxlen=self.buffer.maxlen)
            logger.info(f"Replay buffer загружен: {len(self.buffer)} примеров")


# ============================================================
# Инициализация модели / загрузка чекпоинта
# ============================================================
config = {
    'embed_dim': EMBED_DIM,
    'n_nodes': args.n_nodes,
    'hidden_dim': args.hidden_dim,
    'num_decoder_layers': args.num_decoder_layers,
    'num_heads': args.num_heads,
    'vocab_size': VOCAB_SIZE,
    'max_len': args.max_ans_len,
}
with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
    json.dump(config, f, indent=2, ensure_ascii=False)
student_tokenizer.save_pretrained(args.save_dir)

model = PopulationLM(**config, dropout=0.1).to(DEVICE)
optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
scaler = GradScaler(device=DEVICE.type, enabled=(DEVICE.type == 'cuda'))
replay = ReplayBuffer(capacity=args.replay_size)
replay.load(BUFFER_PATH)

global_step = 0
if os.path.exists(CKPT_PATH):
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    global_step = ckpt.get('step', 0)
    logger.info(f"Чекпоинт загружен, продолжаю с шага {global_step}")
else:
    logger.info("Чекпоинт не найден, начинаю с нуля")


def save_checkpoint():
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'step': global_step,
    }, CKPT_PATH)
    replay.save(BUFFER_PATH)
    logger.info(f"Чекпоинт сохранён (шаг {global_step})")


# ============================================================
# Утилиты: генерация ответа студентом, обучающий шаг
# ============================================================
START_ID = student_tokenizer.bos_token_id
END_ID = student_tokenizer.eos_token_id


def student_generate(user_text: str) -> str:
    emb = sentence_encoder.encode([user_text], convert_to_numpy=True)[0]
    emb_t = torch.tensor(emb, dtype=torch.float32, device=DEVICE).unsqueeze(0)
    ids = model.generate(emb_t, START_ID, END_ID, args.max_ans_len)
    if END_ID in ids:
        ids = ids[1:ids.index(END_ID)]
    else:
        ids = ids[1:]
    text = student_tokenizer.decode(ids, skip_special_tokens=True).strip()
    return text if text else "(пока не знаю, что ответить)"


def add_training_pair(question_text: str, answer_text: str):
    q_emb = sentence_encoder.encode([question_text], convert_to_numpy=True)[0]
    q_emb_t = torch.tensor(q_emb, dtype=torch.float32)
    tokenized = student_tokenizer('<START> ' + answer_text + ' <END>', padding='max_length',
                                   max_length=args.max_ans_len, truncation=True, return_tensors='pt')
    ans_tokens = tokenized['input_ids'][0]
    ans_tokens[ans_tokens == student_tokenizer.pad_token_id] = 0
    replay.add(q_emb_t, ans_tokens)


def train_one_step() -> Optional[float]:
    global global_step
    if len(replay) < 1:
        return None
    model.train()
    q_batch, a_batch = replay.sample(args.batch_size)
    optimizer.zero_grad()
    with autocast(device_type=DEVICE.type, enabled=(DEVICE.type == 'cuda')):
        logits = model(q_batch, a_batch)
        loss = nn.CrossEntropyLoss(ignore_index=0)(logits.reshape(-1, logits.size(-1)), a_batch.reshape(-1))
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    global_step += 1
    return loss.item()


# ============================================================
# Разогрев (warm-up): учитель сам отвечает на пул затравочных
# вопросов, модель делает много градиентных шагов ДО того, как
# вы начнёте общаться вживую. Без этого шага декодер, обученный
# с нуля, будет выдавать случайные токены (как в первых репликах).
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
            logger.warning("Учитель не загружен — разогрев пропущен, отвечать сначала будет хаотично.")
        return
    logger.info(f"Разогрев: собираю {args.warmup_pairs} пар через учителя...")
    collected = 0
    i = 0
    while collected < args.warmup_pairs:
        q = SEED_QUESTIONS[i % len(SEED_QUESTIONS)]
        i += 1
        a = teacher_answer(q)
        if a:
            add_training_pair(q, a)
            collected += 1
        if collected % 20 == 0:
            logger.info(f"  собрано {collected}/{args.warmup_pairs}")

    logger.info(f"Разогрев: делаю {args.warmup_steps} градиентных шагов...")
    for step in range(1, args.warmup_steps + 1):
        loss = train_one_step()
        if step % 100 == 0:
            logger.info(f"  warmup шаг {step}/{args.warmup_steps}, loss={loss:.4f}")
    save_checkpoint()
    logger.info("Разогрев завершён. Проверка на тестовом вопросе:")
    logger.info(f"  'Привет' -> {student_generate('Привет')}")


# ============================================================
# Диалоговый цикл
# ============================================================
def main():
    run_warmup()
    print("=" * 70)
    print("Диалог с обучением на лету. Команды: /exit — выйти и сохранить, /save — сохранить сейчас")
    print("=" * 70)
    try:
        while True:
            user_text = input("\nВы: ").strip()
            if not user_text:
                continue
            if user_text in ('/exit', '/quit'):
                save_checkpoint()
                print("Сохранено. Пока!")
                break
            if user_text == '/save':
                save_checkpoint()
                continue

            # 1. Ответ студента (что модель думает сейчас)
            student_reply = student_generate(user_text)
            print(f"Модель: {student_reply}")

            # 2. Целевой ответ для обучения: сначала пробуем учителя,
            #    если его нет — используем то, что вы напишете дальше вручную.
            target = teacher_answer(user_text)
            if target is None:
                print("(учитель недоступен — введите, что модель ДОЛЖНА была ответить, "
                      "или Enter чтобы пропустить обучение на этом шаге)")
                manual = input("Правильный ответ: ").strip()
                target = manual if manual else None

            # 3. Обучающий шаг
            if target:
                add_training_pair(user_text, target)
                for _ in range(args.train_steps_per_turn):
                    loss = train_one_step()
                if loss is not None:
                    print(f"[обучение] шаг {global_step}, loss={loss:.4f}, буфер={len(replay)}")
                if global_step % args.save_every == 0:
                    save_checkpoint()
    except KeyboardInterrupt:
        print("\nПрервано — сохраняю...")
        save_checkpoint()


if __name__ == "__main__":
    main()