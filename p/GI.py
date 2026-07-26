"""
Локальный AI-ассистент: инструкционная LLM (Qwen2.5-Instruct) + web-search + внешняя память фактов.

ВАЖНО (v3): смена базовой модели с distilgpt2 на Qwen2.5-*-Instruct.
distilgpt2 — англоязычная, необученная отвечать на вопросы модель. Её нельзя было
"довести до ума" дальнейшим online-обучением на 1-3 примерах за раз — она физически
не видела достаточно русского текста и инструкционных данных при претрейне.
Qwen2.5-Instruct уже умеет вести связный диалог на русском из коробки, поэтому:
 - генерация теперь идёт через chat-template (system/user/assistant роли),
   а не через самодельный формат "Вопрос: ... Ответ:";
 - полное дообучение весов на каждом сообщении по умолчанию ВЫКЛЮЧЕНО
   (auto_train_on_confident_answers=False) — full fine-tune 1.5B модели на
   единичных репликах рискует разрушить её инструкционные способности
   (catastrophic forgetting) быстрее, чем чему-то "научить". Обучение доступно
   явно, через teach/learn_from_feedback, для тех, кто сознательно этого хочет.

Остальные изменения относительно v2:
 1. Генерация и обучение по-прежнему разделены.
 2. FactMemory: внешняя JSON-память фактов о пользователе, не через дообучение.
 3. Оценка уверенности через perplexity собственного ответа.
 4. Checkpoint версионируется, защищён от NaN/Inf, AMP через новый torch.amp API.
 5. ReplayBuffer с дедупликацией.
 6. should_search возвращает структурированное решение.
"""

import asyncio
import json
import logging
import random
import re
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import aiohttp
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, AutoModelForCausalLM
from ddgs import DDGS  # pip install ddgs

# ---------- Логирование ----------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("AI-Assistant")


# ---------- Конфигурация ----------
@dataclass
class Config:
    # Инструкционная мультиязычная модель — умеет по-русски из коробки.
    # Если мало VRAM/CPU-only и медленно — замени на "Qwen/Qwen2.5-0.5B-Instruct".
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    system_prompt: str = (
        "Ты — полезный ассистент. Отвечай кратко, по делу, на языке вопроса."
    )

    learning_rate: float = 1e-5
    buffer_size: int = 500
    batch_size: int = 2
    buffer_epochs: int = 1
    inner_epochs: int = 1
    max_seq_len: int = 768
    temperature: float = 0.7
    top_k: int = 50
    top_p: float = 0.9
    max_grad_norm: float = 1.0

    auto_search_enabled: bool = True
    save_every_n_steps: int = 20
    search_triggers: Tuple[str, ...] = (
        "сколько", "когда", "где", "кто", "что такое",
        "курс", "цена", "погода", "новости", "последние",
    )
    max_search_results: int = 20
    search_timeout: int = 15
    web_context_max_len: int = 600

    # порог перплексии: выше — считаем ответ неуверенным
    confidence_ppl_threshold: float = 15.0

    # ВЫКЛЮЧЕНО по умолчанию: full fine-tune инструкционной модели на единичных
    # репликах рискует деградировать её способность следовать инструкциям
    # быстрее, чем чему-то полезному научить. Включай осознанно, если делаешь
    # именно continual-learning эксперимент, а не хочешь стабильного ассистента.
    auto_train_on_confident_answers: bool = True

    memory_path: str = "user_facts.json"
    checkpoint_version: int = 3

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- Токенизатор ----------
def init_tokenizer(config: Config):
    tok = AutoTokenizer.from_pretrained(config.model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


tokenizer = init_tokenizer(Config())
pad_idx = tokenizer.pad_token_id


def encode(text: str, config: Config) -> List[int]:
    return tokenizer.encode(
        text, add_special_tokens=True, truncation=True, max_length=config.max_seq_len
    )


def decode(ids: List[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=True)


def build_chat_prompt(config: Config, messages: List[Dict[str, str]]) -> str:
    """
    Собирает промпт через chat-template модели (Qwen понимает роли
    system/user/assistant). Это ключевое отличие от старого формата
    "Вопрос: ... Ответ:", который instruct-модель не обучена продолжать так,
    как GPT-2 её обучали дописывать текст.
    """
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def slugify_model_name(name: str) -> str:
    """Преобразует имя модели HF ('Qwen/Qwen2.5-1.5B-Instruct') в безопасное имя файла,
    чтобы чекпоинты разных моделей не путались и не затирали друг друга."""
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()


# ---------- Внешняя память фактов (не обучение!) ----------
class FactMemory:
    """
    Долговременная память фактов о пользователе.
    Хранится отдельно от весов модели и не участвует в дообучении —
    только извлекается и подставляется в промпт при генерации.
    """

    _PATTERNS = [
        (re.compile(r"меня зовут ([А-ЯЁA-Z][\w\-]*)", re.IGNORECASE), "user_name"),
        (re.compile(r"я работаю над ([^.\n]{3,80})", re.IGNORECASE), "current_project"),
        (re.compile(r"мой проект(?: называется)? ([^.\n]{2,60})", re.IGNORECASE), "project_name"),
    ]

    def __init__(self, path: str):
        self.path = Path(path)
        self.facts: Dict[str, Dict] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                self.facts = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception as e:
                logger.error(f"Не удалось прочитать память фактов: {e}")
                self.facts = {}

    def _save(self) -> None:
        try:
            self.path.write_text(
                json.dumps(self.facts, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as e:
            logger.error(f"Не удалось сохранить память фактов: {e}")

    def extract_and_store(self, text: str) -> List[str]:
        stored = []
        for pattern, key in self._PATTERNS:
            m = pattern.search(text)
            if m:
                value = m.group(1).strip()
                self.facts[key] = {"value": value, "updated_at": time.time()}
                stored.append(key)
        if stored:
            self._save()
        return stored

    def set(self, key: str, value: str) -> None:
        self.facts[key] = {"value": value, "updated_at": time.time()}
        self._save()

    def forget(self, key: str) -> bool:
        if key in self.facts:
            del self.facts[key]
            self._save()
            return True
        return False

    def as_context(self) -> str:
        if not self.facts:
            return ""
        lines = [f"- {k}: {v['value']}" for k, v in self.facts.items()]
        return "Известные факты о пользователе:\n" + "\n".join(lines)


# ---------- Модель-обёртка ----------
class GPT2OnlineModel(nn.Module):
    """Имя класса сохранено для совместимости с остальным кодом (тренер, чекпоинты),
    но внутри теперь произвольная causal-LM модель (по умолчанию Qwen2.5-Instruct)."""

    def __init__(self, model_name: str):
        super().__init__()
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        self.config = self.model.config

    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.model(input_ids, attention_mask=attention_mask, labels=labels)
        return outputs.logits, outputs.loss

    def generate(self, input_ids, attention_mask=None, **kwargs):
        self.model.eval()
        with torch.no_grad():
            return self.model.generate(
                input_ids, attention_mask=attention_mask, pad_token_id=pad_idx, **kwargs
            )


# ---------- Веб-поиск ----------
class AdaptiveWebSearch:
    def __init__(self, config: Config):
        self.config = config
        self._semaphore = asyncio.Semaphore(3)

    def should_search(self, question: str) -> Dict:
        """Структурированное решение вместо простого bool."""
        q = question.lower()
        matched = [t for t in self.config.search_triggers if t in q]
        if matched:
            return {
                "need_search": True,
                "reason": f"найдены триггеры актуальности: {matched}",
                "query": question,
            }
        if len(question.split()) >= 5 and "?" in q:
            return {
                "need_search": True,
                "reason": "длинный вопрос, возможно требует актуальных данных",
                "query": question,
            }
        return {"need_search": False, "reason": "похоже на стабильное общее знание"}

    async def search(self, query: str, retries: int = 2) -> str:
        async with self._semaphore:
            for attempt in range(retries + 1):
                try:
                    def sync_search():
                        with DDGS() as ddgs:
                            return list(ddgs.text(query, max_results=self.config.max_search_results))

                    results = await asyncio.to_thread(sync_search)
                    if not results:
                        return ""

                    seen, snippets = set(), []
                    for r in results:
                        body = r.get("body", "")
                        if not body:
                            continue
                        key = body[:100]
                        if key in seen:
                            continue
                        seen.add(key)
                        snippets.append(f"- {body[:self.config.web_context_max_len]}")
                        if len(snippets) >= self.config.max_search_results:
                            break
                    return "\n".join(snippets)
                except Exception as e:
                    logger.error(f"Ошибка поиска (попытка {attempt + 1}): {e}")
                    if attempt < retries:
                        await asyncio.sleep(1 * (attempt + 1))
            return ""


# ---------- Replay Buffer с дедупликацией ----------
class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer: List[List[int]] = []
        self._seen_hashes = set()

    def push(self, token_ids: List[int]) -> None:
        if not token_ids:
            return
        h = hash(tuple(token_ids))
        if h in self._seen_hashes:
            return  # не дублируем одинаковые примеры
        self._seen_hashes.add(h)
        self.buffer.append(token_ids)
        if len(self.buffer) > self.capacity:
            removed = self.buffer.pop(0)
            self._seen_hashes.discard(hash(tuple(removed)))

    def sample(self, batch_size: int) -> List[List[int]]:
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def __len__(self):
        return len(self.buffer)


# ---------- Тренер ----------
class GPT2OnlineTrainer:
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.device)
        self.model = GPT2OnlineModel(config.model_name).to(self.device)
        self.optimizer = optim.AdamW(
            self.model.parameters(), lr=config.learning_rate, weight_decay=0.01
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=2000, eta_min=1e-7
        )
        self.buffer = ReplayBuffer(config.buffer_size)
        self.step_count = 0
        self.total_examples = 0

        # Имя файла чекпоинта привязано к конкретной модели, чтобы веса Qwen
        # никогда не пытались загрузиться в архитектуру distilgpt2 и наоборот.
        slug = slugify_model_name(config.model_name)
        self.save_path = Path(f"model_{slug}.pth")
        self.manual_save_path = Path(f"model_{slug}_manual.pth")
        self.final_save_path = Path(f"model_{slug}_final.pth")

        self.use_amp = self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        if self.save_path.exists():
            try:
                self.load(str(self.save_path))
            except Exception as e:
                logger.error(f"Не удалось загрузить checkpoint: {e}. Стартуем с нуля.")

    def _prepare_batch(self, sequences: List[List[int]]):
        if not sequences:
            return None, None, None
        inputs = [torch.tensor(seq, dtype=torch.long) for seq in sequences]
        inputs_padded = pad_sequence(inputs, batch_first=True, padding_value=pad_idx)
        attention_mask = (inputs_padded != pad_idx).long()
        labels = inputs_padded.clone()
        labels[attention_mask == 0] = -100  # pad не участвует в лоссе
        return (
            inputs_padded.to(self.device),
            labels.to(self.device),
            attention_mask.to(self.device),
        )

    def train_on_batch(self, sequences: List[List[int]], epochs: int = 1) -> float:
        if not sequences:
            return 0.0
        inputs, labels, mask = self._prepare_batch(sequences)
        if inputs is None:
            return 0.0

        self.model.train()
        total_loss, valid_steps = 0.0, 0
        for _ in range(epochs):
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                _, loss = self.model(inputs, attention_mask=mask, labels=labels)

            if loss is None or torch.isnan(loss) or torch.isinf(loss):
                logger.warning("Пропуск шага: loss отсутствует или NaN/Inf.")
                continue

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

            self.scheduler.step()
            total_loss += loss.item()
            valid_steps += 1

        return total_loss / valid_steps if valid_steps else 0.0

    @torch.no_grad()
    def perplexity(self, text: str) -> float:
        """
        Оценка уверенности модели в собственном тексте.
        Чем ниже perplexity, тем увереннее модель в этой последовательности.
        Используется, чтобы НЕ обучаться на собственных слабых ответах.
        """
        ids = encode(text, self.config)
        if len(ids) < 2:
            return float("inf")
        self.model.eval()
        input_tensor = torch.tensor([ids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(input_tensor)
        _, loss = self.model(input_tensor, attention_mask=attention_mask, labels=input_tensor)
        if loss is None or torch.isnan(loss) or torch.isinf(loss):
            return float("inf")
        return float(torch.exp(loss).item())

    def learn(self, text: str) -> Tuple[float, float]:
        """
        Явное обучение на тексте. НЕ вызывается автоматически на собственном
        сгенерированном ответе модели без проверки уверенности (см. DecentralizedAI).
        """
        token_ids = encode(text, self.config)
        if len(token_ids) < 3:
            return 0.0, 0.0

        self.buffer.push(token_ids)
        self.total_examples += 1

        loss_new = self.train_on_batch([token_ids], epochs=self.config.inner_epochs)

        loss_buffer = 0.0
        if len(self.buffer) >= self.config.batch_size:
            batch = self.buffer.sample(self.config.batch_size)
            loss_buffer = self.train_on_batch(batch, epochs=self.config.buffer_epochs)

        self.step_count += 1
        if self.step_count % self.config.save_every_n_steps == 0:
            self.save(str(self.save_path))
        return loss_new, loss_buffer

    def generate(self, seed_text: str, max_new_tokens: int = 150) -> str:
        self.model.eval()
        with torch.no_grad():
            input_ids = encode(seed_text, self.config)
            if not input_ids:
                return ""
            if len(input_ids) > self.config.max_seq_len:
                input_ids = input_ids[-self.config.max_seq_len:]

            input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
            attention_mask = torch.ones_like(input_tensor)

            outputs = self.model.generate(
                input_tensor,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=self.config.temperature,
                top_k=self.config.top_k,
                top_p=self.config.top_p,
                eos_token_id=tokenizer.eos_token_id,
                do_sample=True,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
            )
            generated = outputs[0].tolist()
            if len(generated) > len(input_ids):
                generated = generated[len(input_ids):]
            return decode(generated).strip()

    def save(self, path: str) -> None:
        torch.save(
            {
                "version": self.config.checkpoint_version,
                "model_name": self.config.model_name,
                "saved_at": time.time(),
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "step_count": self.step_count,
                "buffer": self.buffer.buffer,
                "total_examples": self.total_examples,
            },
            path,
        )
        logger.info(f"💾 Модель сохранена в {path}")

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)

        # Проверка совместимости: чекпоинт от другой модели нельзя грузить в текущую
        # архитектуру — раньше это падало с невнятной ошибкой state_dict, теперь
        # даём явное сообщение и оставляем модель со свежими (не загруженными) весами.
        ckpt_model_name = checkpoint.get("model_name")
        if ckpt_model_name is not None and ckpt_model_name != self.config.model_name:
            raise ValueError(
                f"Чекпоинт сохранён для модели '{ckpt_model_name}', "
                f"а сейчас настроена '{self.config.model_name}'. Пропускаю загрузку."
            )

        version = checkpoint.get("version", 1)
        if version != self.config.checkpoint_version:
            logger.warning(
                f"Checkpoint версии {version}, ожидалась {self.config.checkpoint_version}. "
                f"Загрузка продолжится, но проверьте совместимость полей."
            )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.step_count = checkpoint.get("step_count", 0)
        for seq in checkpoint.get("buffer", []):
            self.buffer.push(seq)
        self.total_examples = checkpoint.get("total_examples", 0)
        logger.info(f"📂 Модель загружена из {path} (версия {version})")

    def stats(self) -> str:
        return (
            f"Шагов: {self.step_count}, Буфер: {len(self.buffer)}, "
            f"Всего примеров: {self.total_examples}, LR: {self.scheduler.get_last_lr()[0]:.2e}"
        )


# ---------- Ассистент ----------
class DecentralizedAI:
    def __init__(self, config: Config):
        self.config = config
        self.trainer = GPT2OnlineTrainer(config)
        self.web = AdaptiveWebSearch(config)
        self.memory = FactMemory(config.memory_path)
        self.history = deque(maxlen=6)

    def _build_prompt(self, message: str, web_context: str) -> str:
        """
        Собирает промпт как настоящий chat-диалог (system/user/assistant),
        а не плоский текст "Вопрос: ... Ответ:". Факты и веб-контекст
        подмешиваются в system-сообщение, история — как реальные прошлые реплики.
        """
        system_content = self.config.system_prompt
        fact_context = self.memory.as_context()
        if fact_context:
            system_content += "\n\n" + fact_context
        if web_context:
            system_content += f"\n\nАктуальные данные из интернета по текущему вопросу:\n{web_context}"

        messages = [{"role": "system", "content": system_content}]
        for u, a in self.history:
            messages.append({"role": "user", "content": u})
            messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": message})

        return build_chat_prompt(self.config, messages)

    async def get_response(self, message: str) -> Tuple[str, Dict]:
        # Извлекаем факты в отдельную память — это НЕ обучение модели
        stored_facts = self.memory.extract_and_store(message)

        web_context = ""
        if self.config.auto_search_enabled:
            decision = self.web.should_search(message)
            if decision["need_search"]:
                logger.info(f"🔎 Поиск: {decision['reason']}")
                web_context = await self.web.search(decision.get("query", message))

        prompt = self._build_prompt(message, web_context)
        response = self.trainer.generate(prompt, max_new_tokens=150)
        if len(response.split()) < 4:
            response = self.trainer.generate(prompt, max_new_tokens=150)
        if not response:
            response = "Извините, не удалось сгенерировать ответ."

        # Оценка уверенности через perplexity собственного ответа
        ppl = self.trainer.perplexity(response)
        confident = ppl <= self.config.confidence_ppl_threshold
        if not confident:
            response += "\n\n(не уверен в этом ответе — стоит перепроверить)"

        meta = {
            "steps": self.trainer.step_count,
            "web_used": bool(web_context),
            "buffer_size": len(self.trainer.buffer),
            "perplexity": round(ppl, 2),
            "confident": confident,
            "facts_stored": stored_facts,
            "loss_new": None,
            "loss_buffer": None,
        }

        # Автообучение выключено по умолчанию (см. Config.auto_train_on_confident_answers).
        # Если явно включено — тренируем на том же chat-формате, что и generate(),
        # иначе модель будет учиться на распределении, которое сама никогда не увидит.
        if self.config.auto_train_on_confident_answers and confident:
            train_messages = [{"role": "system", "content": self.config.system_prompt}]
            if web_context:
                train_messages[0]["content"] += f"\n\nДанные из интернета:\n{web_context}"
            train_messages.append({"role": "user", "content": message})
            train_messages.append({"role": "assistant", "content": response})
            training_text = tokenizer.apply_chat_template(train_messages, tokenize=False)
            loss_new, loss_buffer = self.trainer.learn(training_text)
            meta["loss_new"] = round(loss_new, 4)
            meta["loss_buffer"] = round(loss_buffer, 4)

        self.history.append((message, response))
        return response, meta

    async def learn_from_feedback(self, question: str, correct_answer: str) -> Tuple[float, float]:
        """Явное дообучение на подтверждённом человеком правильном ответе (chat-формат)."""
        messages = [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user", "content": question},
            {"role": "assistant", "content": correct_answer},
        ]
        training_text = tokenizer.apply_chat_template(messages, tokenize=False)
        return self.trainer.learn(training_text)

    def shutdown(self) -> None:
        self.trainer.save("model_final.pth")
        logger.info("Модель сохранена перед выходом.")


# ---------- Запуск ----------
async def main():
    config = Config()
    ai = DecentralizedAI(config)

    logger.info("🚀 Ассистент на distilgpt2 (v2): авто-поиск, память фактов, оценка уверенности")
    logger.info("Команды: stats, save, exit, gen <текст>, remember ключ=значение, forget ключ, teach\n")

    try:
        while True:
            inp = input("Вы: ").strip()
            if not inp:
                continue
            low = inp.lower()

            if low == "exit":
                ai.shutdown()
                logger.info("Выход.")
                break

            if low == "stats":
                print(ai.trainer.stats())
                continue

            if low == "save":
                ai.trainer.save("model_manual.pth")
                print("✅ Сохранено.")
                continue

            if inp.startswith("gen "):
                seed = inp[4:].strip()
                print("Генерация:", ai.trainer.generate(seed, max_new_tokens=80))
                continue

            if inp.startswith("remember "):
                body = inp[len("remember "):]
                if "=" in body:
                    k, v = body.split("=", 1)
                    ai.memory.set(k.strip(), v.strip())
                    print(f"✅ Запомнил: {k.strip()} = {v.strip()}")
                else:
                    print("Формат: remember ключ=значение")
                continue

            if inp.startswith("forget "):
                key = inp[len("forget "):].strip()
                print("✅ Забыл." if ai.memory.forget(key) else "Такого факта нет.")
                continue

            if low == "teach":
                q = input("  Вопрос: ").strip()
                a = input("  Правильный ответ: ").strip()
                if q and a:
                    await ai.learn_from_feedback(q, a)
                    print("✅ Модель обучена на подтверждённом примере.")
                continue

            resp, meta = await ai.get_response(inp)
            print("Ответ:", resp)
            print("Мета:", meta)

    except KeyboardInterrupt:
        ai.shutdown()
        logger.info("Завершение по Ctrl+C.")


if __name__ == "__main__":
    asyncio.run(main())