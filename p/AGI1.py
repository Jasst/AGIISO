#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Online Distillation with Population Network and Streaming Data
--------------------------------------------------------------
- Teacher: Qwen2.5-1.5B-Instruct (GGUF) via llama-cpp-python
- Student: PopulationLM (PopulationLayer + TransformerDecoder)
- Streaming data from HuggingFace Datasets (openwebtext, bookcorpus, c4, wikitext)
- Online training with Replay Buffer
- GPU support, mixed precision, gradient accumulation
"""

import os
import sys
import json
import logging
import argparse
from collections import deque
from typing import List, Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
# ИСПРАВЛЕНИЕ 1: Современный импорт для autocast и GradScaler
from torch.amp import autocast, GradScaler
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import random

# ---------- Настройка логирования ----------
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ---------- Аргументы командной строки ----------
parser = argparse.ArgumentParser(description="Online Distillation with Population Network")
parser.add_argument('--teacher_model', type=str,
                    default='qwen2.5-1.5b-instruct-q4_k_m.gguf',
                    help='Path to GGUF model file for teacher')
parser.add_argument('--dataset', type=str, default='Skylion007/openwebtext',
                    help='HuggingFace dataset name (streaming) with namespace')
parser.add_argument('--dataset_config', type=str, default='',
                    help='Dataset configuration (if needed)')
parser.add_argument('--dataset_split', type=str, default='train',
                    help='Dataset split')
parser.add_argument('--max_docs', type=int, default=500,
                    help='Maximum number of documents to process')
parser.add_argument('--batch_size', type=int, default=8,
                    help='Training batch size')
parser.add_argument('--grad_accum', type=int, default=2,
                    help='Gradient accumulation steps')
parser.add_argument('--replay_size', type=int, default=300,
                    help='Replay buffer size')
parser.add_argument('--epochs_per_doc', type=int, default=1,
                    help='Training updates per document')
parser.add_argument('--max_ans_len', type=int, default=25,
                    help='Maximum answer length')
parser.add_argument('--n_nodes', type=int, default=128,
                    help='Number of population nodes')
parser.add_argument('--hidden_dim', type=int, default=256,
                    help='Decoder hidden dimension')
parser.add_argument('--num_decoder_layers', type=int, default=4,
                    help='Number of transformer decoder layers')
parser.add_argument('--num_heads', type=int, default=8,
                    help='Number of attention heads')
parser.add_argument('--lr', type=float, default=1e-4,
                    help='Learning rate')
parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                    help='Directory to save checkpoints')
parser.add_argument('--log_dir', type=str, default='./logs',
                    help='Directory for TensorBoard logs')
args = parser.parse_args()

# ---------- Устройство ----------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DEVICE.type == 'cpu':
    logger.warning("CUDA is not available. Running on CPU, which may be slow.")
else:
    logger.info(f"Using device: {DEVICE} ({torch.cuda.get_device_name(0)})")

# ---------- Загрузка учителя (Qwen GGUF) ----------
from llama_cpp import Llama


def load_teacher(model_path: str) -> Llama:
    if not os.path.exists(model_path):
        logger.warning(f"Model {model_path} not found. Downloading from HuggingFace...")
        import requests
        url = f"https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/{os.path.basename(model_path)}"
        response = requests.get(url, stream=True)
        if response.status_code != 200:
            raise RuntimeError(f"Failed to download model: {url}")
        total_size = int(response.headers.get('content-length', 0))
        with open(model_path, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc=os.path.basename(model_path)) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))
        logger.info("Download finished.")
    return Llama(model_path=model_path, n_ctx=1024, n_threads=4, verbose=False)


teacher = load_teacher(args.teacher_model)

# ---------- Токенизатор для ученика (с добавлением специальных токенов) ----------
logger.info("Loading tokenizer for student...")
student_tokenizer = AutoTokenizer.from_pretrained('gpt2')
# Добавляем специальные токены
special_tokens = {
    'bos_token': '<START>',
    'eos_token': '<END>',
    'pad_token': '<PAD>',
    'unk_token': '<UNK>'
}
student_tokenizer.add_special_tokens(special_tokens)
# Устанавливаем pad_token_id = 0 для игнорирования в loss
student_tokenizer.pad_token_id = 0

# ИСПРАВЛЕНИЕ 2: Используем len(), чтобы получить реальный размер с учётом новых токенов
VOCAB_SIZE = len(student_tokenizer)
logger.info(f"Vocabulary size: {VOCAB_SIZE}")

# ---------- Sentence Encoder ----------
logger.info("Loading SentenceTransformer encoder...")
sentence_encoder = SentenceTransformer('all-MiniLM-L6-v2')

# ---------- Потоковый датасет ----------
from datasets import load_dataset


def stream_dataset(dataset_name: str, config: str, split: str, max_docs: int = None):
    """
    Загружает датасет в потоковом режиме.
    Поддерживает корректные идентификаторы с namespace.
    """
    candidates = [
        (dataset_name, config if config else None),
        ('Skylion007/openwebtext', None),
        ('bookcorpus/bookcorpus', None),
        ('allenai/c4', 'en'),
        ('Salesforce/wikitext', 'wikitext-2-raw-v1'),
    ]
    seen = set()
    unique_candidates = []
    for name, cfg in candidates:
        key = (name, cfg)
        if key not in seen:
            seen.add(key)
            unique_candidates.append(key)

    for name, cfg in unique_candidates:
        try:
            logger.info(f"Attempting to load {name} (config: {cfg})")
            if cfg:
                ds = load_dataset(name, cfg, split=split, streaming=True)
            else:
                ds = load_dataset(name, split=split, streaming=True)
            for sample in ds:
                text = sample.get('text', sample.get('content', ''))
                if text and len(text.strip()) > 30:
                    break
            logger.info(f"Successfully loaded {name}")
            break
        except Exception as e:
            logger.warning(f"Failed to load {name}: {e}")
            continue
    else:
        logger.error("All dataset attempts failed. Using synthetic data.")
        docs = [f"Synthetic text {i} about AI and machine learning." for i in range(max_docs or 50)]

        def gen():
            for d in docs:
                yield d

        return gen()

    count = 0
    for sample in ds:
        text = sample.get('text', sample.get('content', ''))
        if text and len(text.strip()) > 30:
            yield text
            count += 1
            if max_docs and count >= max_docs:
                break


# ---------- Генерация примеров учителем ----------
def generate_qa_from_text(text: str, teacher_model: Llama, max_len: int = 30) -> List[Dict[str, str]]:
    examples = []
    if len(text) > 512:
        text = text[:512]
    prompts = [
        f"Прочитай текст:\n{text}\n\nСформулируй один вопрос по этому тексту и дай краткий ответ (не более {max_len} слов).\nВопрос:",
        f"Прочитай текст:\n{text}\n\nОбъясни основную идею текста простыми словами (не более {max_len} слов).\nОбъяснение:",
        f"Прочитай текст:\n{text}\n\nСформулируй инструкцию или задание на основе текста и дай ответ.\nИнструкция:",
    ]
    for prompt in prompts:
        try:
            response = teacher_model.create_completion(prompt, max_tokens=80, temperature=0.7, echo=False)
            answer = response['choices'][0]['text'].strip()
            if len(answer) > 5:
                if '?' in answer:
                    parts = answer.split('?', 1)
                    if len(parts) == 2:
                        q = parts[0] + '?'
                        a = parts[1].strip()
                        if q and a:
                            examples.append({'question': q, 'answer': a})
                    else:
                        examples.append({'question': 'Что говорится в тексте?', 'answer': answer})
                else:
                    examples.append({'question': 'О чём этот текст?', 'answer': answer})
        except Exception as e:
            logger.warning(f"Teacher generation failed: {e}")
            continue
    return examples


# ---------- Replay Buffer ----------
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def add(self, question_emb: torch.Tensor, answer_tokens: torch.Tensor):
        self.buffer.append((question_emb.cpu(), answer_tokens.cpu()))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(self.buffer) < batch_size:
            batch = list(self.buffer)
        else:
            batch = random.sample(self.buffer, batch_size)
        q_embs = torch.stack([item[0] for item in batch]).to(DEVICE)
        ans = torch.stack([item[1] for item in batch]).to(DEVICE)
        return q_embs, ans

    def __len__(self):
        return len(self.buffer)


# ---------- Population Layer ----------
class PopulationLayer(nn.Module):
    def __init__(self, in_dim: int, n_nodes: int, init_scale: float = 0.1):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(n_nodes, in_dim) * init_scale)
        self.log_sigma = nn.Parameter(torch.zeros(n_nodes))
        self.register_buffer('usage', torch.zeros(n_nodes))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)
        dist_sq = (diff ** 2).sum(dim=2)
        sigma = torch.exp(self.log_sigma).unsqueeze(0) + 1e-6
        response = torch.exp(-dist_sq / (2 * sigma ** 2))
        with torch.no_grad():
            self.usage = 0.99 * self.usage + 0.01 * response.mean(dim=0)
        return response


# ---------- Модель ученика (PopulationLM) ----------
class PopulationLM(nn.Module):
    def __init__(self,
                 embed_dim: int,
                 n_nodes: int,
                 hidden_dim: int,
                 num_decoder_layers: int,
                 num_heads: int,
                 vocab_size: int,
                 max_len: int,
                 dropout: float = 0.1):
        super().__init__()
        self.embed_proj = nn.Linear(embed_dim, n_nodes)
        self.population = PopulationLayer(n_nodes, n_nodes)
        self.state_proj = nn.Linear(n_nodes, hidden_dim)
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.pos_encoding = nn.Embedding(max_len, hidden_dim)
        self.decoder = TransformerDecoder(
            d_model=hidden_dim,
            nhead=num_heads,
            num_layers=num_decoder_layers,
            dim_feedforward=4 * hidden_dim,
            vocab_size=vocab_size,
            dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)
        self.max_len = max_len

    def forward(self, question_emb: torch.Tensor, answer_tokens: torch.Tensor):
        x = self.embed_proj(question_emb)
        state = self.population(x)
        state = self.state_proj(state)
        memory = state.unsqueeze(1)

        token_emb = self.token_embedding(answer_tokens)
        positions = torch.arange(answer_tokens.size(1), device=answer_tokens.device).unsqueeze(0)
        pos_emb = self.pos_encoding(positions)
        tgt = self.dropout(token_emb + pos_emb)

        tgt_mask = torch.triu(torch.ones(answer_tokens.size(1), answer_tokens.size(1),
                                         device=answer_tokens.device), diagonal=1).bool()
        logits = self.decoder(tgt, memory, tgt_mask)
        return logits

    def generate(self, question_emb: torch.Tensor, start_token: int, end_token: int, max_len: int):
        self.eval()
        with torch.no_grad():
            x = self.embed_proj(question_emb)
            state = self.population(x)
            state = self.state_proj(state)
            memory = state.unsqueeze(1)

            generated = [start_token]
            for _ in range(max_len):
                tgt_tokens = torch.tensor([generated], device=question_emb.device)
                token_emb = self.token_embedding(tgt_tokens)
                positions = torch.arange(tgt_tokens.size(1), device=question_emb.device).unsqueeze(0)
                pos_emb = self.pos_encoding(positions)
                tgt = self.dropout(token_emb + pos_emb)

                tgt_mask = torch.triu(torch.ones(tgt.size(1), tgt.size(1),
                                                 device=question_emb.device), diagonal=1).bool()
                logits = self.decoder(tgt, memory, tgt_mask)
                next_token = logits[:, -1, :].argmax(dim=-1).item()
                generated.append(next_token)
                if next_token == end_token:
                    break
            return generated


# ---------- Transformer Decoder ----------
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

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, tgt_mask: Optional[torch.Tensor] = None):
        attn_out, _ = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask)
        tgt = tgt + self.dropout(attn_out)
        tgt = self.norm1(tgt)
        cross_out, _ = self.cross_attn(tgt, memory, memory)
        tgt = tgt + self.dropout(cross_out)
        tgt = self.norm2(tgt)
        ff_out = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout(ff_out)
        tgt = self.norm3(tgt)
        return tgt


class TransformerDecoder(nn.Module):
    def __init__(self, d_model: int, nhead: int, num_layers: int, dim_feedforward: int, vocab_size: int,
                 dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, tgt_mask: Optional[torch.Tensor] = None):
        for layer in self.layers:
            tgt = layer(tgt, memory, tgt_mask)
        return self.fc_out(tgt)


# ---------- Обучение ----------
def train_step(model: PopulationLM,
               optimizer: optim.Optimizer,
               scaler: GradScaler,
               q_embs: torch.Tensor,
               ans_tokens: torch.Tensor,
               use_amp: bool = False,
               grad_accum: int = 1) -> float:
    model.train()
    loss = 0.0
    batch_size = q_embs.size(0)
    for i in range(0, batch_size, grad_accum):
        start = i
        end = min(i + grad_accum, batch_size)
        q_sub = q_embs[start:end]
        ans_sub = ans_tokens[start:end]

        optimizer.zero_grad()
        # ИСПРАВЛЕНИЕ 3: Явное указание device_type для autocast
        with autocast(device_type=DEVICE.type, enabled=use_amp):
            logits = model(q_sub, ans_sub)
            loss_sub = nn.CrossEntropyLoss(ignore_index=0)(logits.reshape(-1, logits.size(-1)),
                                                           ans_sub.reshape(-1))
        if use_amp:
            scaler.scale(loss_sub).backward()
        else:
            loss_sub.backward()
        loss += loss_sub.item()

        if use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

    return loss / max(1, batch_size // grad_accum)


# ---------- Главный цикл ----------
def main():
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    model = PopulationLM(
        embed_dim=384,
        n_nodes=args.n_nodes,
        hidden_dim=args.hidden_dim,
        num_decoder_layers=args.num_decoder_layers,
        num_heads=args.num_heads,
        vocab_size=VOCAB_SIZE,
        max_len=args.max_ans_len,
        dropout=0.1
    ).to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    use_amp = (DEVICE.type == 'cuda')
    # ИСПРАВЛЕНИЕ 4: Явное указание device для GradScaler
    scaler = GradScaler(device=DEVICE.type, enabled=use_amp)

    replay = ReplayBuffer(capacity=args.replay_size)

    logger.info(f"Streaming dataset {args.dataset} (config: {args.dataset_config}, split: {args.dataset_split})")
    doc_stream = stream_dataset(args.dataset, args.dataset_config, args.dataset_split, max_docs=args.max_docs)

    total_updates = 0
    doc_count = 0
    losses = []

    for doc_text in tqdm(doc_stream, desc="Processing documents"):
        doc_count += 1
        try:
            examples = generate_qa_from_text(doc_text, teacher)
        except Exception as e:
            logger.warning(f"Teacher generation failed for doc {doc_count}: {e}")
            continue
        if not examples:
            continue

        for ex in examples:
            q = ex['question']
            a = ex['answer']
            q_emb = sentence_encoder.encode([q], convert_to_numpy=True)[0]
            q_emb_t = torch.tensor(q_emb, dtype=torch.float32)

            tokenized = student_tokenizer(
                '<START> ' + a + ' <END>',
                padding='max_length',
                max_length=args.max_ans_len,
                truncation=True,
                return_tensors='pt'
            )
            ans_tokens = tokenized['input_ids'][0]
            ans_tokens[ans_tokens == student_tokenizer.pad_token_id] = 0
            replay.add(q_emb_t, ans_tokens)

        if len(replay) >= args.batch_size:
            for _ in range(args.epochs_per_doc):
                q_batch, a_batch = replay.sample(args.batch_size)
                loss_val = train_step(model, optimizer, scaler, q_batch, a_batch,
                                      use_amp=use_amp, grad_accum=args.grad_accum)
                losses.append(loss_val)
                total_updates += 1

                if total_updates % 10 == 0:
                    avg_loss = np.mean(losses[-10:]) if len(losses) >= 10 else np.mean(losses)
                    logger.info(f"Step {total_updates}, avg_loss: {avg_loss:.4f}, buffer_size: {len(replay)}")

                if total_updates % 50 == 0:
                    ckpt_path = os.path.join(args.checkpoint_dir, f"model_step_{total_updates}.pt")
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scaler_state_dict': scaler.state_dict() if scaler else None,
                        'step': total_updates
                    }, ckpt_path)
                    logger.info(f"Checkpoint saved to {ckpt_path}")

    final_ckpt = os.path.join(args.checkpoint_dir, "model_final.pt")
    torch.save(model.state_dict(), final_ckpt)
    logger.info(f"Final model saved to {final_ckpt}")

    test_q = "What is artificial intelligence?"
    logger.info(f"Test question: {test_q}")
    q_emb = sentence_encoder.encode([test_q], convert_to_numpy=True)[0]
    q_emb_t = torch.tensor(q_emb, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    start_token = student_tokenizer.bos_token_id
    end_token = student_tokenizer.eos_token_id
    try:
        generated_ids = model.generate(q_emb_t, start_token, end_token, args.max_ans_len)
        if end_token in generated_ids:
            end_idx = generated_ids.index(end_token)
            generated_ids = generated_ids[1:end_idx]
        else:
            generated_ids = generated_ids[1:]
        answer = student_tokenizer.decode(generated_ids, skip_special_tokens=True)
        logger.info(f"Generated answer: {answer}")
    except Exception as e:
        logger.error(f"Generation failed: {e}")


if __name__ == "__main__":
    main()