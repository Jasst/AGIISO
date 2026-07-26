#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
runtime.py
==========

DialogLearner — обёртка вокруг PopulationLM, которая инкапсулирует всё,
что раньше было размазано по глобальным переменным в dialog_learner.py /
PopulationLMA.py:

  - токенизатор ответа (GPT-2 + спецтокены <START>/<END>/<PAD>)
  - sentence-encoder вопроса (all-MiniLM-L6-v2)
  - опциональный "учитель" (GGUF-модель через llama-cpp-python)
  - сама модель PopulationLM + оптимизатор + AMP-скейлер
  - replay buffer
  - сохранение/загрузка чекпоинта (веса, оптимизатор, шаг, число узлов —
    важно, т.к. динамическая сеть меняет свой размер во время обучения)
  - add_pair() / train_step() / generate() / warmup()

И train.py, и chat.py используют один и тот же класс, чтобы не разъезжаться
в двух копиях одной и той же логики (как это было в исходных файлах).
"""

import os
import json
import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler

from model import PopulationLM, ReplayBuffer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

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


class DialogLearner:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Устройство: {self.device}")

        os.makedirs(args.save_dir, exist_ok=True)
        self.ckpt_path = os.path.join(args.save_dir, 'model_last.pt')
        self.buffer_path = os.path.join(args.save_dir, 'replay_buffer.pt')
        self.config_path = os.path.join(args.save_dir, 'config.json')

        self._load_teacher()
        self._load_tokenizer_and_encoder()
        self._build_or_resume_model()

    # --------------------------------------------------------
    # Учитель (опционально)
    # --------------------------------------------------------
    def _load_teacher(self):
        self.teacher = None
        path = self.args.teacher_model
        if path and os.path.exists(path):
            try:
                from llama_cpp import Llama
                self.teacher = Llama(model_path=path, n_ctx=1024, n_threads=4, verbose=False)
                logger.info(f"Учитель загружен: {path}")
            except Exception as e:
                logger.warning(f"Не удалось загрузить учителя ({e}). Продолжаю без него.")
        else:
            logger.warning(f"Файл учителя '{path}' не найден. "
                            f"Обучение будет идти на ваших собственных репликах как ответах "
                            f"(или без обучения, если вы их не вводите).")

    def teacher_answer(self, user_text: str, max_tokens: int = 60) -> Optional[str]:
        if self.teacher is None:
            return None
        prompt = (
            "Ты дружелюбный ассистент. Ответь кратко и по делу на реплику пользователя.\n"
            f"Пользователь: {user_text}\nАссистент:"
        )
        try:
            resp = self.teacher.create_completion(prompt, max_tokens=max_tokens, temperature=0.6,
                                                    stop=["Пользователь:"])
            text = resp['choices'][0]['text'].strip()
            return text if len(text) > 1 else None
        except Exception as e:
            logger.warning(f"Учитель не смог ответить: {e}")
            return None

    # --------------------------------------------------------
    # Токенизатор ответа + энкодер вопроса
    # --------------------------------------------------------
    def _load_tokenizer_and_encoder(self):
        from transformers import AutoTokenizer
        from sentence_transformers import SentenceTransformer

        self.tokenizer = AutoTokenizer.from_pretrained('gpt2')
        self.tokenizer.add_special_tokens({'bos_token': '<START>', 'eos_token': '<END>', 'pad_token': '<PAD>'})
        self.tokenizer.pad_token_id = 0
        self.vocab_size = len(self.tokenizer)
        self.start_id = self.tokenizer.bos_token_id
        self.end_id = self.tokenizer.eos_token_id

        logger.info("Загрузка sentence-encoder (all-MiniLM-L6-v2)...")
        self.sentence_encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.embed_dim = 384

    # --------------------------------------------------------
    # Модель / оптимизатор / чекпоинт
    #
    # ВАЖНО: у динамической сети число узлов (и, соответственно, размер
    # state_proj) меняется во время работы. Поэтому при возобновлении
    # модель нужно СРАЗУ построить с тем числом узлов, которое было
    # сохранено в чекпоинте — иначе load_state_dict упадёт на несовпадении
    # размеров. pop_dim тоже фиксируется в чекпоинте, а не берётся заново
    # из CLI, чтобы --n_nodes на следующем запуске не сломал архитектуру.
    # --------------------------------------------------------
    def _build_or_resume_model(self):
        args = self.args
        resume_ckpt = None
        pop_dim = args.n_nodes
        n_nodes_init = args.n_nodes

        if os.path.exists(self.ckpt_path):
            resume_ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
            pop_dim = resume_ckpt.get('pop_dim', pop_dim)
            n_nodes_init = resume_ckpt.get('n_nodes', n_nodes_init)
            logger.info(f"Найден чекпоинт: pop_dim={pop_dim}, узлов в популяции={n_nodes_init}")
        else:
            logger.info("Чекпоинт не найден, начинаю с нуля")

        self.config = {
            'embed_dim': self.embed_dim,
            'pop_dim': pop_dim,
            'n_nodes_init': n_nodes_init,
            'max_nodes': args.max_nodes,
            'min_nodes': args.min_nodes,
            'hidden_dim': args.hidden_dim,
            'num_decoder_layers': args.num_decoder_layers,
            'num_heads': args.num_heads,
            'vocab_size': self.vocab_size,
            'max_len': args.max_ans_len,
            'novelty_threshold': args.novelty_threshold,
        }
        with open(self.config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2, ensure_ascii=False)
        self.tokenizer.save_pretrained(args.save_dir)

        self.model = PopulationLM(**self.config, dropout=0.1).to(self.device)
        self.optimizer = self._rebuild_optimizer()
        self.scaler = GradScaler(device=self.device.type, enabled=(self.device.type == 'cuda'))
        self.replay = ReplayBuffer(capacity=args.replay_size)
        self.replay.load(self.buffer_path)

        self.global_step = 0
        if resume_ckpt is not None:
            self.model.load_state_dict(resume_ckpt['model_state_dict'])
            self.optimizer.load_state_dict(resume_ckpt['optimizer_state_dict'])
            self.global_step = resume_ckpt.get('step', 0)
            logger.info(f"Чекпоинт загружен, продолжаю с шага {self.global_step}")

    def _rebuild_optimizer(self) -> optim.Optimizer:
        """Пересоздаётся после КАЖДОГО роста/прунинга — старые nn.Parameter
        в state оптимизатора больше не существуют как объекты."""
        return optim.AdamW(self.model.parameters(), lr=self.args.lr, weight_decay=0.01)

    def save_checkpoint(self):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'step': self.global_step,
            'pop_dim': self.config['pop_dim'],
            'n_nodes': self.model.population.n_nodes,
        }, self.ckpt_path)
        self.replay.save(self.buffer_path)
        logger.info(f"Чекпоинт сохранён (шаг {self.global_step}, узлов={self.model.population.n_nodes})")

    # --------------------------------------------------------
    # Генерация ответа
    # --------------------------------------------------------
    def generate(self, user_text: str) -> str:
        emb = self.sentence_encoder.encode([user_text], convert_to_numpy=True)[0]
        emb_t = torch.tensor(emb, dtype=torch.float32, device=self.device).unsqueeze(0)
        ids = self.model.generate(emb_t, self.start_id, self.end_id, self.args.max_ans_len)
        if self.end_id in ids:
            ids = ids[1:ids.index(self.end_id)]
        else:
            ids = ids[1:]
        text = self.tokenizer.decode(ids, skip_special_tokens=True).strip()
        return text if text else "(пока не знаю, что ответить)"

    # --------------------------------------------------------
    # Обучающая пара + шаг обучения
    # --------------------------------------------------------
    def add_pair(self, question_text: str, answer_text: str):
        args = self.args
        q_emb = self.sentence_encoder.encode([question_text], convert_to_numpy=True)[0]
        q_emb_t = torch.tensor(q_emb, dtype=torch.float32)

        if not args.disable_dynamic:
            q_batch_dev = q_emb_t.unsqueeze(0).to(self.device)
            grew = self.model.observe_and_grow(q_batch_dev)
            if grew:
                self.optimizer = self._rebuild_optimizer()
                logger.info(f"[рост] новый узел под '{question_text[:40]}', "
                            f"всего узлов: {self.model.population.n_nodes}")
            self.model.competitive_update(q_batch_dev, lr=args.competitive_lr)

        tokenized = self.tokenizer('<START> ' + answer_text + ' <END>', padding='max_length',
                                    max_length=args.max_ans_len, truncation=True, return_tensors='pt')
        ans_tokens = tokenized['input_ids'][0]
        ans_tokens[ans_tokens == self.tokenizer.pad_token_id] = 0
        self.replay.add(q_emb_t, ans_tokens)

    def train_step(self) -> Optional[float]:
        args = self.args
        if len(self.replay) < 1:
            return None
        self.model.train()
        q_batch, a_batch = self.replay.sample(args.batch_size, self.device)
        self.optimizer.zero_grad()
        with autocast(device_type=self.device.type, enabled=(self.device.type == 'cuda')):
            logits = self.model(q_batch, a_batch)
            loss = nn.CrossEntropyLoss(ignore_index=0)(logits.reshape(-1, logits.size(-1)), a_batch.reshape(-1))
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.global_step += 1

        if not args.disable_dynamic and args.prune_every > 0 and self.global_step % args.prune_every == 0:
            removed = self.model.prune(args.prune_usage_threshold)
            if removed:
                self.optimizer = self._rebuild_optimizer()
                logger.info(f"[прунинг] удалено {len(removed)} узлов, осталось: {self.model.population.n_nodes}")

        return loss.item()

    # --------------------------------------------------------
    # Разогрев: учитель отвечает на пул затравочных вопросов,
    # модель делает много градиентных шагов ДО живого общения.
    # --------------------------------------------------------
    def warmup(self):
        args = self.args
        if args.skip_warmup or self.teacher is None or args.warmup_pairs <= 0:
            if self.teacher is None:
                logger.warning("Учитель не загружен — разогрев пропущен, отвечать сначала будет хаотично.")
            return
        logger.info(f"Разогрев: собираю {args.warmup_pairs} пар через учителя...")
        collected = 0
        i = 0
        while collected < args.warmup_pairs:
            q = SEED_QUESTIONS[i % len(SEED_QUESTIONS)]
            i += 1
            a = self.teacher_answer(q)
            if a:
                self.add_pair(q, a)
                collected += 1
            if collected % 20 == 0 and collected > 0:
                logger.info(f"  собрано {collected}/{args.warmup_pairs}")

        logger.info(f"Разогрев: делаю {args.warmup_steps} градиентных шагов...")
        for step in range(1, args.warmup_steps + 1):
            loss = self.train_step()
            if step % 100 == 0 and loss is not None:
                logger.info(f"  warmup шаг {step}/{args.warmup_steps}, loss={loss:.4f}")
        self.save_checkpoint()
        logger.info(f"Разогрев завершён. Узлов в популяции: {self.model.population.n_nodes}")
        logger.info(f"  'Привет' -> {self.generate('Привет')}")

    # --------------------------------------------------------
    # Обучение на внешнем датасете пар (вопрос, ответ) — используется train.py
    # --------------------------------------------------------
    def train_on_dataset(self, pairs, epochs: int = 1, steps_per_pair: int = 1, log_every: int = 50):
        logger.info(f"Загружаю {len(pairs)} пар в replay buffer...")
        for q, a in pairs:
            self.add_pair(q, a)

        total_steps = epochs * len(pairs) * steps_per_pair
        logger.info(f"Обучение: {epochs} эпох x {len(pairs)} пар x {steps_per_pair} шага = {total_steps} шагов")
        done = 0
        for _ in range(epochs):
            for _ in range(len(pairs)):
                for _ in range(steps_per_pair):
                    loss = self.train_step()
                    done += 1
                    if loss is not None and done % log_every == 0:
                        logger.info(f"  шаг {done}/{total_steps}, loss={loss:.4f}, "
                                    f"узлов={self.model.population.n_nodes}")
        self.save_checkpoint()
        logger.info("Обучение на датасете завершено.")
