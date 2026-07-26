
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sentence_transformers import SentenceTransformer
from collections import Counter
import numpy as np
import random

# ------------------- ГИПЕРПАРАМЕТРЫ -------------------
EMBED_DIM = 384
N_NODES = 64
HIDDEN_DIM = 128
VOCAB_SIZE = 2000
MAX_ANS_LEN = 15
BATCH_SIZE = 16
EPOCHS = 100
LR = 1e-3
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ------------------- ПОПУЛЯЦИОННЫЙ СЛОЙ -------------------
class PopulationLayer(nn.Module):
    def __init__(self, in_dim, n_nodes):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(n_nodes, in_dim) * 0.3)
        self.log_sigma = nn.Parameter(torch.zeros(n_nodes))

    def forward(self, z):
        diff = z.unsqueeze(1) - self.centers.unsqueeze(0)
        dist_sq = (diff**2).sum(dim=2)
        sigma = torch.exp(self.log_sigma).unsqueeze(0) + 1e-6
        return torch.exp(-dist_sq / (2 * sigma**2))

# ------------------- МОДЕЛЬ -------------------
class PopDecoder(nn.Module):
    def __init__(self, embed_dim, n_nodes, hidden_dim, vocab_size, max_len):
        super().__init__()
        self.population = PopulationLayer(embed_dim, n_nodes)
        self.state2hidden = nn.Linear(n_nodes, hidden_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.max_len = max_len

    def forward(self, question_emb, answer_tokens, teacher_ratio=0.7):
        batch_size, seq_len = answer_tokens.shape
        state = self.population(question_emb)
        h0 = self.state2hidden(state).unsqueeze(0)
        c0 = torch.zeros_like(h0)

        token_embeds = self.embedding(answer_tokens)
        outputs = []
        prev_embed = token_embeds[:, 0, :]
        h, c = h0, c0
        for t in range(seq_len - 1):  # предсказываем следующий токен
            lstm_in = prev_embed.unsqueeze(1)
            out, (h, c) = self.lstm(lstm_in, (h, c))
            logits = self.fc(out.squeeze(1))
            outputs.append(logits)

            if torch.rand(1).item() < teacher_ratio:
                prev_embed = token_embeds[:, t+1, :]
            else:
                pred_tokens = logits.argmax(dim=1)
                prev_embed = self.embedding(pred_tokens)
        return torch.stack(outputs, dim=1)

    def generate(self, question_emb, start_token_id=2, end_token_id=3, max_len=15):
        self.eval()
        with torch.no_grad():
            state = self.population(question_emb)
            h = self.state2hidden(state).unsqueeze(0)
            c = torch.zeros_like(h)

            generated = [start_token_id]
            prev_token = torch.tensor([[start_token_id]], device=question_emb.device)
            prev_embed = self.embedding(prev_token)

            for _ in range(max_len):
                lstm_in = prev_embed.unsqueeze(1)
                out, (h, c) = self.lstm(lstm_in, (h, c))
                logits = self.fc(out.squeeze(1))
                pred = logits.argmax(dim=1).item()
                generated.append(pred)
                if pred == end_token_id:
                    break
                prev_embed = self.embedding(torch.tensor([[pred]], device=question_emb.device))
            return generated

# ------------------- ДАТАСЕТ -------------------
class QADataset(Dataset):
    def __init__(self, qa_pairs, encoder, word2idx, max_len):
        self.qa_pairs = qa_pairs
        self.encoder = encoder
        self.word2idx = word2idx
        self.max_len = max_len

    def __len__(self):
        return len(self.qa_pairs)

    def __getitem__(self, idx):
        q, a = self.qa_pairs[idx]
        q_emb = self.encoder.encode([q], convert_to_numpy=True)[0]
        tokens = ['<START>'] + a.lower().split() + ['<END>']
        token_ids = [self.word2idx.get(t, self.word2idx['<UNK>']) for t in tokens]
        if len(token_ids) > self.max_len:
            token_ids = token_ids[:self.max_len]
        else:
            token_ids += [self.word2idx['<PAD>']] * (self.max_len - len(token_ids))
        return torch.tensor(q_emb, dtype=torch.float32), torch.tensor(token_ids, dtype=torch.long)

# ------------------- ПОСТРОЕНИЕ СЛОВАРЯ -------------------
def build_vocab(qa_pairs, max_vocab=2000):
    counter = Counter()
    for _, a in qa_pairs:
        counter.update(a.lower().split())
    most = counter.most_common(max_vocab - 4)
    word2idx = {'<PAD>':0, '<UNK>':1, '<START>':2, '<END>':3}
    for word, _ in most:
        word2idx[word] = len(word2idx)
    return word2idx

# ------------------- ГЕНЕРАЦИЯ СИНТЕТИЧЕСКОГО ДАТАСЕТА -------------------
def generate_synthetic_pairs(n=200):
    templates = [
        ("Как дела?", "У меня всё отлично!"),
        ("Что нового?", "Ничего особенного."),
        ("Какая погода?", "Сегодня солнечно."),
        ("Который час?", "Сейчас двенадцать часов."),
        ("Где музей?", "Музей на главной улице."),
        ("Как пройти к вокзалу?", "Идите прямо и направо."),
        ("Кто президент?", "Президент — это глава государства."),
        ("Что такое ИИ?", "Искусственный интеллект — это наука."),
    ]
    qa = []
    for _ in range(n // len(templates) + 1):
        qa.extend(templates)
    random.shuffle(qa)
    return qa[:n]

# ------------------- ОБУЧЕНИЕ -------------------
if __name__ == "__main__":
    # Генерируем датасет
    qa_pairs = generate_synthetic_pairs(200)
    print(f"Создано {len(qa_pairs)} пар.")

    encoder = SentenceTransformer('all-MiniLM-L6-v2')
    word2idx = build_vocab(qa_pairs)
    vocab_size = len(word2idx)

    dataset = QADataset(qa_pairs, encoder, word2idx, MAX_ANS_LEN)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = PopDecoder(EMBED_DIM, N_NODES, HIDDEN_DIM, vocab_size, MAX_ANS_LEN).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    for epoch in range(EPOCHS):
        total_loss = 0
        for q_emb, ans_tokens in loader:
            q_emb, ans_tokens = q_emb.to(DEVICE), ans_tokens.to(DEVICE)
            optimizer.zero_grad()
            logits = model(q_emb, ans_tokens, teacher_ratio=0.7)
            loss = criterion(logits.reshape(-1, vocab_size), ans_tokens[:, 1:].reshape(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}, Loss: {total_loss/len(loader):.4f}")

    # ------------------- ТЕСТОВАЯ ГЕНЕРАЦИЯ -------------------
    test_q = "Как пройти к вокзалу?"
    q_emb = encoder.encode([test_q], convert_to_numpy=True)[0]
    q_emb_t = torch.tensor(q_emb, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    generated_ids = model.generate(q_emb_t, start_token_id=2, end_token_id=3, max_len=MAX_ANS_LEN)
    idx2word = {v:k for k,v in word2idx.items()}
    answer_words = [idx2word.get(t, '<UNK>') for t in generated_ids[1:-1]]  # убираем START и END
    print("Ответ:", ' '.join(answer_words))