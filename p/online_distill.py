import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
import numpy as np
import logging
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# ---------- НАСТРОЙКА ЛОГИРОВАНИЯ ----------
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ---------- АВТОМАТИЧЕСКИЙ ВЫБОР УСТРОЙСТВА ----------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f"Using device: {DEVICE}")

# ---------- ГИПЕРПАРАМЕТРЫ ----------
EMBED_DIM = 384              # размер эмбеддинга от SentenceTransformer
N_NODES = [128, 64]          # два слоя популяции
HIDDEN_DIM = 256             # размерность TransformerDecoder
NUM_LAYERS = 4               # число слоёв декодера
NUM_HEADS = 8
MAX_ANS_LEN = 30
BATCH_SIZE = 32              # для GPU можно увеличить до 64–128
EPOCHS = 10
LR = 1e-4
WEIGHT_DECAY = 0.01
DROPOUT = 0.1

# ---------- ТОКЕНИЗАТОР ----------
logger.info("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token

# ---------- ФУНКЦИЯ COLLATE (НЕ ЛЯМБДА) ----------
def my_collate(batch, tokenizer, max_len, encoder):
    questions, answers = zip(*batch)
    # Эмбеддинги вопросов через SentenceTransformer
    q_embs = encoder.encode(list(questions), convert_to_numpy=True)
    q_embs = torch.tensor(q_embs, dtype=torch.float32)
    # Токенизация ответов
    tokenized = tokenizer(list(answers), padding='max_length', max_length=max_len,
                          truncation=True, return_tensors='pt')
    ans_tokens = tokenized['input_ids']
    ans_tokens[ans_tokens == tokenizer.pad_token_id] = 0  # ignore_index в loss
    return q_embs, ans_tokens

# ---------- ДАТАСЕТ ----------
class QADataset(Dataset):
    def __init__(self, file_path):
        self.pairs = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                self.pairs.append((data['question'], data['answer']))
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, idx):
        return self.pairs[idx]

# ---------- POPULATION LAYER (МНОГОСЛОЙНАЯ) ----------
class PopulationLayer(nn.Module):
    def __init__(self, in_dim, n_nodes):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(n_nodes, in_dim) * 0.1)
        self.log_sigma = nn.Parameter(torch.zeros(n_nodes))
    def forward(self, z):
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)  # (B, N, D)
        dist_sq = (diff ** 2).sum(dim=2)
        sigma = torch.exp(self.log_sigma).unsqueeze(0) + 1e-6
        return torch.exp(-dist_sq / (2 * sigma ** 2))

class MultiPopulation(nn.Module):
    def __init__(self, dims, n_nodes_list):
        super().__init__()
        self.layers = nn.ModuleList()
        for i, n_nodes in enumerate(n_nodes_list):
            in_dim = dims[i] if i < len(dims) else n_nodes_list[i-1]
            self.layers.append(PopulationLayer(in_dim, n_nodes))
        self.norms = nn.ModuleList([nn.LayerNorm(n_nodes_list[i]) for i in range(len(n_nodes_list))])
        self.dropouts = nn.ModuleList([nn.Dropout(0.1) for _ in range(len(n_nodes_list))])
    def forward(self, x):
        for layer, norm, drop in zip(self.layers, self.norms, self.dropouts):
            state = layer(x)
            state = norm(state)
            state = drop(state)
            x = state
        return x

# ---------- TRANSFORMER DECODER (С CROSS-ATTENTION) ----------
class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1):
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
        # Self‑attention
        attn_out, _ = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask)
        tgt = tgt + self.dropout(attn_out)
        tgt = self.norm1(tgt)
        # Cross‑attention (запросы – tgt, ключи/значения – memory)
        cross_out, _ = self.cross_attn(tgt, memory, memory)
        tgt = tgt + self.dropout(cross_out)
        tgt = self.norm2(tgt)
        # Feed‑forward
        ff_out = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout(ff_out)
        tgt = self.norm3(tgt)
        return tgt

class TransformerDecoder(nn.Module):
    def __init__(self, d_model, nhead, num_layers, dim_feedforward, vocab_size, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])
        self.fc_out = nn.Linear(d_model, vocab_size)
    def forward(self, tgt, memory, tgt_mask=None):
        for layer in self.layers:
            tgt = layer(tgt, memory, tgt_mask)
        return self.fc_out(tgt)

# ---------- ПОЛНАЯ МОДЕЛЬ POPULATIONLM ----------
class PopulationLM(nn.Module):
    def __init__(self, embed_dim, n_nodes_list, hidden_dim, num_layers, num_heads,
                 vocab_size, max_len, dropout=0.1):
        super().__init__()
        self.population = MultiPopulation([embed_dim] + n_nodes_list[:-1], n_nodes_list)
        # ПРОЕКТОР: State → hidden_dim (исправление ошибки размерности)
        self.state_proj = nn.Linear(n_nodes_list[-1], hidden_dim)
        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)
        self.pos_encoding = nn.Embedding(max_len, hidden_dim)
        self.decoder = TransformerDecoder(
            d_model=hidden_dim,
            nhead=num_heads,
            num_layers=num_layers,
            dim_feedforward=4 * hidden_dim,
            vocab_size=vocab_size,
            dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)
        self.max_len = max_len

    def forward(self, question_emb, answer_tokens):
        state = self.population(question_emb)          # (B, last_n_nodes)
        state = self.state_proj(state)                # (B, hidden_dim)
        memory = state.unsqueeze(1)                   # (B, 1, hidden_dim)

        token_emb = self.token_embedding(answer_tokens)
        positions = torch.arange(answer_tokens.size(1), device=answer_tokens.device).unsqueeze(0)
        pos_emb = self.pos_encoding(positions)
        tgt = self.dropout(token_emb + pos_emb)

        # Маска для запрета подсматривания в будущее
        tgt_mask = torch.triu(torch.ones(answer_tokens.size(1), answer_tokens.size(1),
                                         device=answer_tokens.device), diagonal=1).bool()
        logits = self.decoder(tgt, memory, tgt_mask)
        return logits

    def generate(self, question_emb, start_token, end_token, max_len):
        self.eval()
        with torch.no_grad():
            state = self.population(question_emb)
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

# ---------- ФУНКЦИЯ ОБУЧЕНИЯ (С ПОДДЕРЖКОЙ GPU) ----------
def train(model, dataloader, optimizer, epoch, use_amp=False, scaler=None):
    model.train()
    total_loss = 0
    for q_embs, ans_tokens in tqdm(dataloader, desc=f"Epoch {epoch}"):
        # Переносим данные на устройство (GPU/CPU)
        q_embs = q_embs.to(DEVICE)
        ans_tokens = ans_tokens.to(DEVICE)
        optimizer.zero_grad()

        if use_amp and scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(q_embs, ans_tokens)
                loss = nn.CrossEntropyLoss(ignore_index=0)(logits.reshape(-1, logits.size(-1)),
                                                           ans_tokens.reshape(-1))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(q_embs, ans_tokens)
            loss = nn.CrossEntropyLoss(ignore_index=0)(logits.reshape(-1, logits.size(-1)),
                                                       ans_tokens.reshape(-1))
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
    avg_loss = total_loss / len(dataloader)
    logger.info(f"Epoch {epoch} loss: {avg_loss:.4f}")
    return avg_loss

# ---------- СОЗДАНИЕ ТЕСТОВОГО ДАТАСЕТА (ЕСЛИ НЕТ ФАЙЛА) ----------
def create_dummy_dataset(path, num_samples=200):
    if not os.path.exists(path):
        logger.warning("Dataset not found. Creating dummy dataset for test...")
        questions = [f"Question {i}" for i in range(num_samples)]
        answers = [f"Answer {i}" for i in range(num_samples)]
        with open(path, 'w', encoding='utf-8') as f:
            for q, a in zip(questions, answers):
                f.write(json.dumps({'question': q, 'answer': a}, ensure_ascii=False) + '\n')
        logger.info(f"Dummy dataset created at {path}")

# ---------- ГЛАВНАЯ ФУНКЦИЯ ----------
if __name__ == "__main__":
    DATASET_PATH = "qa_dataset.jsonl"
    create_dummy_dataset(DATASET_PATH, num_samples=200)

    logger.info("Loading SentenceTransformer encoder...")
    sentence_encoder = SentenceTransformer('all-MiniLM-L6-v2')

    dataset = QADataset(DATASET_PATH)

    def collate_fn(batch):
        return my_collate(batch, tokenizer, MAX_ANS_LEN, sentence_encoder)

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,          # отключаем, чтобы избежать ошибок на Windows
        pin_memory=False        # только если используем GPU и хотим ускорить
    )

    model = PopulationLM(
        embed_dim=EMBED_DIM,
        n_nodes_list=N_NODES,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        vocab_size=tokenizer.vocab_size,
        max_len=MAX_ANS_LEN,
        dropout=DROPOUT
    ).to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # Включаем mixed precision только при наличии CUDA
    use_amp = (DEVICE.type == 'cuda')
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    for epoch in range(1, EPOCHS + 1):
        loss = train(model, dataloader, optimizer, epoch, use_amp, scaler)
        scheduler.step()
        torch.save(model.state_dict(), f"population_lm_epoch_{epoch}.pt")
        logger.info(f"Checkpoint saved to population_lm_epoch_{epoch}.pt")

    # Тестовая генерация
    test_q = "Как работает интернет?"
    q_emb = sentence_encoder.encode([test_q], convert_to_numpy=True)
    q_emb_t = torch.tensor(q_emb, dtype=torch.float32).to(DEVICE)
    start_token = tokenizer.eos_token_id
    end_token = tokenizer.eos_token_id
    generated_ids = model.generate(q_emb_t, start_token, end_token, MAX_ANS_LEN)
    answer = tokenizer.decode(generated_ids[1:-1], skip_special_tokens=True)
    logger.info(f"Test question: {test_q}")
    logger.info(f"Generated answer: {answer}")