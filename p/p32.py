import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sentence_transformers import SentenceTransformer
import numpy as np

# ------------------- ГИПЕРПАРАМЕТРЫ -------------------
EMBED_DIM = 384
N_NODES = 64
HIDDEN_DIM = 128
VOCAB_SIZE = 1000
MAX_ANS_LEN = 20
BATCH_SIZE = 16
EPOCHS = 30
LR = 1e-3

# ------------------- POPULATION LAYER -------------------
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

# ------------------- МОДЕЛЬ (ЭНКОДЕР + ПОПУЛЯЦИЯ + ДЕКОДЕР) -------------------
class PopDecoder(nn.Module):
    def __init__(self, embed_dim, n_nodes, hidden_dim, vocab_size, max_len):
        super().__init__()
        self.population = PopulationLayer(embed_dim, n_nodes)
        self.state2hidden = nn.Linear(n_nodes, hidden_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.embedding = nn.Embedding(vocab_size, embed_dim)  # для слов ответа
        self.max_len = max_len

    def forward(self, question_emb, answer_tokens, teacher_ratio=0.5):
        batch_size, seq_len = answer_tokens.shape
        state = self.population(question_emb)          # (B, N)
        h0 = self.state2hidden(state).unsqueeze(0)     # (1, B, H)
        c0 = torch.zeros_like(h0)

        # эмбеддинги токенов ответа (включая <START> и <END>)
        token_embeds = self.embedding(answer_tokens)   # (B, seq_len, E)

        outputs = []
        prev_embed = token_embeds[:, 0, :]  # первый токен – START
        h, c = h0, c0
        for t in range(seq_len):
            lstm_in = prev_embed.unsqueeze(1)
            out, (h, c) = self.lstm(lstm_in, (h, c))
            logits = self.fc(out.squeeze(1))
            outputs.append(logits)

            # Teacher forcing или автогенерация
            if torch.rand(1).item() < teacher_ratio:
                prev_embed = token_embeds[:, t+1, :] if t+1 < seq_len else token_embeds[:, -1, :]
            else:
                pred_tokens = logits.argmax(dim=1)
                prev_embed = self.embedding(pred_tokens)

        return torch.stack(outputs, dim=1)  # (B, seq_len, vocab_size)

# ------------------- ДАТАСЕТ (пример) -------------------
class QADataset(Dataset):
    def __init__(self, questions, answers, encoder, word2idx, max_len):
        self.questions = questions
        self.answers = answers
        self.encoder = encoder
        self.word2idx = word2idx
        self.max_len = max_len

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, idx):
        q = self.questions[idx]
        a = self.answers[idx]
        q_emb = self.encoder.encode([q], convert_to_numpy=True)[0]
        # токенизация ответа
        tokens = ['<START>'] + a.lower().split() + ['<END>']
        token_ids = [self.word2idx.get(t, self.word2idx['<UNK>']) for t in tokens]
        if len(token_ids) > self.max_len:
            token_ids = token_ids[:self.max_len]
        else:
            token_ids += [self.word2idx['<PAD>']] * (self.max_len - len(token_ids))
        return torch.tensor(q_emb, dtype=torch.float32), torch.tensor(token_ids, dtype=torch.long)

# ------------------- ПОСТРОЕНИЕ СЛОВАРЯ -------------------
def build_vocab(answers, max_vocab=1000):
    from collections import Counter
    counter = Counter()
    for a in answers:
        counter.update(a.lower().split())
    most = counter.most_common(max_vocab - 4)  # оставляем место для спецтокенов
    word2idx = {'<PAD>':0, '<UNK>':1, '<START>':2, '<END>':3}
    for word, _ in most:
        word2idx[word] = len(word2idx)
    return word2idx

# ------------------- ОБУЧЕНИЕ -------------------
if __name__ == "__main__":
    # Мини-датасет (пример)
    questions = ["Как дела?", "Что нового?", "Какая погода?"]
    answers = ["У меня всё отлично!", "Ничего особенного.", "Сегодня солнечно."]

    encoder = SentenceTransformer('all-MiniLM-L6-v2')
    word2idx = build_vocab(answers)
    vocab_size = len(word2idx)

    dataset = QADataset(questions, answers, encoder, word2idx, MAX_ANS_LEN)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = PopDecoder(EMBED_DIM, N_NODES, HIDDEN_DIM, vocab_size, MAX_ANS_LEN)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    for epoch in range(EPOCHS):
        total_loss = 0
        for q_emb, ans_tokens in loader:
            optimizer.zero_grad()
            logits = model(q_emb, ans_tokens, teacher_ratio=0.7)
            loss = criterion(logits.reshape(-1, vocab_size), ans_tokens.reshape(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}, Loss: {total_loss/len(loader):.4f}")

    # Генерация ответа для нового вопроса
    test_q = "Как погода на улице?"
    q_emb = encoder.encode([test_q], convert_to_numpy=True)[0]
    q_emb_t = torch.tensor(q_emb).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        # Начинаем с токена <START> (2)
        start_token = torch.tensor([[2]])  # (1,1)
        generated = [2]
        h, c = None, None
        for _ in range(MAX_ANS_LEN):
            # эмбеддинг текущего токена
            embed = model.embedding(start_token)  # (1,1,E)
            if h is None:
                state = model.population(q_emb_t)
                h = model.state2hidden(state).unsqueeze(0)
                c = torch.zeros_like(h)
            out, (h, c) = model.lstm(embed, (h, c))
            logits = model.fc(out.squeeze(1))
            pred = logits.argmax(dim=1).item()
            generated.append(pred)
            if pred == 3:  # <END>
                break
            start_token = torch.tensor([[pred]])
        # Преобразуем id в слова
        idx2word = {v:k for k,v in word2idx.items()}
        answer_words = [idx2word.get(t, '<UNK>') for t in generated[1:-1]]  # убираем START и END
        print("Ответ:", ' '.join(answer_words))