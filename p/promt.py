#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Файл: inference.py

import os
import json
import torch
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer


# Импортируем те же классы модели, что и в train.py
# (В реальном проекте их лучше вынести в отдельный файл model.py и делать from model import PopulationLM)
class PopulationLayer(torch.nn.Module):
    def __init__(self, in_dim: int, n_nodes: int, init_scale: float = 0.1):
        super().__init__()
        self.centers = torch.nn.Parameter(torch.randn(n_nodes, in_dim) * init_scale)
        self.log_sigma = torch.nn.Parameter(torch.zeros(n_nodes))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)
        dist_sq = (diff ** 2).sum(dim=2)
        sigma = torch.exp(self.log_sigma).unsqueeze(0) + 1e-6
        return torch.exp(-dist_sq / (2 * sigma ** 2))


class TransformerDecoderLayer(torch.nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.self_attn = torch.nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = torch.nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = torch.nn.Linear(d_model, dim_feedforward)
        self.linear2 = torch.nn.Linear(dim_feedforward, d_model)
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.norm2 = torch.nn.LayerNorm(d_model)
        self.norm3 = torch.nn.LayerNorm(d_model)
        self.dropout = torch.nn.Dropout(dropout)
        self.activation = torch.nn.GELU()

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, tgt_mask: torch.Tensor = None):
        attn_out, _ = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask)
        tgt = self.norm1(tgt + self.dropout(attn_out))
        cross_out, _ = self.cross_attn(tgt, memory, memory)
        tgt = self.norm2(tgt + self.dropout(cross_out))
        ff_out = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        return self.norm3(tgt + self.dropout(ff_out))


class TransformerDecoder(torch.nn.Module):
    def __init__(self, d_model: int, nhead: int, num_layers: int, dim_feedforward: int, vocab_size: int,
                 dropout: float = 0.1):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout) for _ in range(num_layers)])
        self.fc_out = torch.nn.Linear(d_model, vocab_size)

    def forward(self, tgt: torch.Tensor, memory: torch.Tensor, tgt_mask: torch.Tensor = None):
        for layer in self.layers:
            tgt = layer(tgt, memory, tgt_mask)
        return self.fc_out(tgt)


class PopulationLM(torch.nn.Module):
    def __init__(self, embed_dim: int, n_nodes: int, hidden_dim: int, num_decoder_layers: int, num_heads: int,
                 vocab_size: int, max_len: int, dropout: float = 0.1):
        super().__init__()
        self.embed_proj = torch.nn.Linear(embed_dim, n_nodes)
        self.population = PopulationLayer(n_nodes, n_nodes)
        self.state_proj = torch.nn.Linear(n_nodes, hidden_dim)
        self.token_embedding = torch.nn.Embedding(vocab_size, hidden_dim)
        self.pos_encoding = torch.nn.Embedding(max_len, hidden_dim)
        self.decoder = TransformerDecoder(d_model=hidden_dim, nhead=num_heads, num_layers=num_decoder_layers,
                                          dim_feedforward=4 * hidden_dim, vocab_size=vocab_size, dropout=dropout)
        self.dropout = torch.nn.Dropout(dropout)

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


# --- СКРИПТ ИНФЕРЕНСА ---
def main():
    save_dir = './checkpoints/population_lm'

    # 1. Проверяем наличие файлов
    if not os.path.exists(os.path.join(save_dir, 'config.json')):
        raise FileNotFoundError(f"Не найдена конфигурация в {save_dir}. Сначала запустите train.py!")

    # 2. Загружаем конфигурацию и токенизатор (ИМЕННО ТАК, КАК ОНИ БЫЛИ СОХРАНЕНЫ)
    with open(os.path.join(save_dir, 'config.json'), 'r', encoding='utf-8') as f:
        config = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(save_dir)
    logger = lambda msg: print(f"[INFO] {msg}")
    logger(f"Загружен токенизатор. Размер словаря: {len(tokenizer)} (должно совпадать с {config['vocab_size']})")

    # 3. Загружаем энкодер предложений
    sentence_encoder = SentenceTransformer('all-MiniLM-L6-v2')

    # 4. Воссоздаем модель с теми же гиперпараметрами
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PopulationLM(**config, dropout=0.0).to(device)  # dropout=0.0 для инференса

    # 5. Загружаем веса
    weights_path = os.path.join(save_dir, 'model_final.pt')
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    logger("Модель успешно загружена и готова к инференсу.")

    # 6. Цикл общения
    print("\n" + "=" * 50)
    print("ИНФЕРЕНС МОДЕЛИ УЧЕНИКА (PopulationLM)")
    print("Введите вопрос или 'выход' для завершения.")
    print("=" * 50)

    start_token = tokenizer.bos_token_id
    end_token = tokenizer.eos_token_id

    while True:
        user_question = input("\nВы: ").strip()
        if user_question.lower() in ['выход', 'exit', 'quit']:
            break
        if not user_question:
            continue

        # Кодирование вопроса в вектор (384 dim)
        q_emb = sentence_encoder.encode([user_question], convert_to_numpy=True)[0]
        q_emb_t = torch.tensor(q_emb, dtype=torch.float32).unsqueeze(0).to(device)

        # Генерация
        try:
            generated_ids = model.generate(q_emb_t, start_token, end_token, max_len=config['max_len'])

            # Декодирование
            if end_token in generated_ids:
                end_idx = generated_ids.index(end_token)
                generated_ids = generated_ids[1:end_idx]  # Убираем start_token и всё после end_token
            else:
                generated_ids = generated_ids[1:]  # Убираем только start_token

            answer = tokenizer.decode(generated_ids, skip_special_tokens=True)
            print(f"Ученик: {answer}")
        except Exception as e:
            print(f"Ошибка генерации: {e}")


if __name__ == "__main__":
    main()