#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Файл: train.py

import os
import json
import logging
import argparse
from collections import deque
from typing import List, Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import random
from datasets import load_dataset
from llama_cpp import Llama

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Аргументы ---
parser = argparse.ArgumentParser()
parser.add_argument('--teacher_model', type=str, default='qwen2.5-1.5b-instruct-q4_k_m.gguf')
parser.add_argument('--dataset', type=str, default='Skylion007/openwebtext')
parser.add_argument('--max_docs', type=int, default=100)  # Увеличил для теста, можно 500+
parser.add_argument('--batch_size', type=int, default=8)
parser.add_argument('--replay_size', type=int, default=300)
parser.add_argument('--epochs_per_doc', type=int, default=1)
parser.add_argument('--max_ans_len', type=int, default=25)
parser.add_argument('--n_nodes', type=int, default=128)
parser.add_argument('--hidden_dim', type=int, default=256)
parser.add_argument('--num_decoder_layers', type=int, default=4)
parser.add_argument('--num_heads', type=int, default=8)
parser.add_argument('--lr', type=float, default=1e-4)
parser.add_argument('--save_dir', type=str, default='./checkpoints/population_lm')
args = parser.parse_args()

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {DEVICE}")


# --- Загрузка учителя (упрощенная) ---
def load_teacher(model_path: str) -> Llama:
    if not os.path.exists(model_path):
        logger.warning(f"Модель {model_path} не найдена. Убедитесь, что она скачана.")
        # Для примера инференса можно закомментировать обучение и использовать заглушку,
        # но здесь предполагаем, что файл есть.
    return Llama(model_path=model_path, n_ctx=512, n_threads=4, verbose=False)


teacher = load_teacher(args.teacher_model)

# --- Токенизатор ---
student_tokenizer = AutoTokenizer.from_pretrained('gpt2')
special_tokens = {'bos_token': '<START>', 'eos_token': '<END>', 'pad_token': '<PAD>'}
student_tokenizer.add_special_tokens(special_tokens)
student_tokenizer.pad_token_id = 0
VOCAB_SIZE = len(student_tokenizer)

# --- Sentence Encoder ---
sentence_encoder = SentenceTransformer('all-MiniLM-L6-v2')


# --- Классы модели (PopulationLayer, TransformerDecoderLayer, TransformerDecoder, PopulationLM) ---
# (Вставьте сюда классы PopulationLayer, TransformerDecoderLayer, TransformerDecoder, PopulationLM из вашего исходного кода)
# Для краткости я предполагаю, что они идентичны вашему исходному сообщению.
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

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, tgt_mask: torch.Tensor = None):
        attn_out, _ = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask)
        tgt = self.norm1(tgt + self.dropout(attn_out))
        cross_out, _ = self.cross_attn(tgt, memory, memory)
        tgt = self.norm2(tgt + self.dropout(cross_out))
        ff_out = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        return self.norm3(tgt + self.dropout(ff_out))


class TransformerDecoder(nn.Module):
    def __init__(self, d_model: int, nhead: int, num_layers: int, dim_feedforward: int, vocab_size: int,
                 dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)])
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, tgt_mask: torch.Tensor = None):
        for layer in self.layers:
            tgt = layer(tgt, memory, tgt_mask)
        return self.fc_out(tgt)


class PopulationLM(nn.Module):
    def __init__(self, embed_dim: int, n_nodes: int, hidden_dim: int, num_decoder_layers: int, num_heads: int,
                 vocab_size: int, max_len: int, dropout: float = 0.1):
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

    def forward(self, question_emb: torch.Tensor, answer_tokens: torch.Tensor):
        x = self.embed_proj(question_emb)
        state = self.population(x)
        memory = self.state_proj(state).unsqueeze(1)
        token_emb = self.token_embedding(answer_tokens)
        positions = torch.arange(answer_tokens.size(1), device=answer_tokens.device).unsqueeze(0)
        tgt = self.dropout(token_emb + self.pos_encoding(positions))
        tgt_mask = torch.triu(torch.ones(answer_tokens.size(1), answer_tokens.size(1), device=answer_tokens.device),
                              diagonal=1).bool()
        return self.decoder(tgt, memory, tgt_mask)

    def generate(self, question_emb: torch.Tensor, start_token: int, end_token: int, max_len: int):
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


# --- Генерация данных и Replay Buffer ---
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def add(self, question_emb: torch.Tensor, answer_tokens: torch.Tensor):
        self.buffer.append((question_emb.cpu(), answer_tokens.cpu()))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        q_embs = torch.stack([item[0] for item in batch]).to(DEVICE)
        ans = torch.stack([item[1] for item in batch]).to(DEVICE)
        return q_embs, ans

    def __len__(self): return len(self.buffer)


def generate_qa_from_text(text: str, teacher_model: Llama, max_len: int = 30) -> List[Dict[str, str]]:
    # Упрощенная версия для стабильности
    prompt = f"Текст: {text[:300]}\n\nВопрос: О чем этот текст? Ответ:"
    try:
        response = teacher_model.create_completion(prompt, max_tokens=40, temperature=0.5, echo=False)
        answer = response['choices'][0]['text'].strip()
        return [{'question': "О чем текст?", 'answer': answer}] if len(answer) > 5 else []
    except Exception:
        return []


# --- Главный цикл обучения ---
def main():
    os.makedirs(args.save_dir, exist_ok=True)

    # 1. СОХРАНЯЕМ КОНФИГУРАЦИЮ И ТОКЕНИЗАТОР (Критически важно для инференса!)
    config = {
        'embed_dim': 384,
        'n_nodes': args.n_nodes,
        'hidden_dim': args.hidden_dim,
        'num_decoder_layers': args.num_decoder_layers,
        'num_heads': args.num_heads,
        'vocab_size': VOCAB_SIZE,
        'max_len': args.max_ans_len
    }
    with open(os.path.join(args.save_dir, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4)
    student_tokenizer.save_pretrained(args.save_dir)
    logger.info(f"Конфигурация и токенизатор сохранены в {args.save_dir}")

    # 2. Инициализация модели
    model = PopulationLM(**config, dropout=0.1).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scaler = GradScaler(device=DEVICE.type, enabled=(DEVICE.type == 'cuda'))
    replay = ReplayBuffer(capacity=args.replay_size)

    # 3. Имитация потока данных (для примера)
    logger.info("Начало обучения...")
    dummy_texts = [
                      "Машинное обучение это подраздел искусственного интеллекта, изучающий методы построения алгоритмов, способных обучаться.",
                      "Нейронные сети вдохновлены биологическими нейронными сетями, состоящими из реальных или смоделированных нейронов.",
                      "Python является популярным языком программирования для анализа данных и машинного обучения благодаря своим библиотекам."
                  ] * (args.max_docs // 3 + 1)

    total_updates = 0
    for doc_text in tqdm(dummy_texts[:args.max_docs], desc="Training"):
        examples = generate_qa_from_text(doc_text, teacher)
        for ex in examples:
            q_emb = torch.tensor(sentence_encoder.encode([ex['question']])[0], dtype=torch.float32)
            tokenized = student_tokenizer('<START> ' + ex['answer'] + ' <END>', padding='max_length',
                                          max_length=args.max_ans_len, truncation=True, return_tensors='pt')
            ans_tokens = tokenized['input_ids'][0]
            ans_tokens[ans_tokens == student_tokenizer.pad_token_id] = 0
            replay.add(q_emb, ans_tokens)

        if len(replay) >= args.batch_size:
            for _ in range(args.epochs_per_doc):
                q_batch, a_batch = replay.sample(args.batch_size)
                optimizer.zero_grad()
                with autocast(device_type=DEVICE.type, enabled=(DEVICE.type == 'cuda')):
                    logits = model(q_batch, a_batch)
                    loss = nn.CrossEntropyLoss(ignore_index=0)(logits.reshape(-1, logits.size(-1)), a_batch.reshape(-1))
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_updates += 1

    # 4. Сохранение весов модели
    final_ckpt = os.path.join(args.save_dir, "model_final.pt")
    torch.save(model.state_dict(), final_ckpt)
    logger.info(f"✅ Обучение завершено. Модель сохранена в {args.save_dir}")


if __name__ == "__main__":
    main()