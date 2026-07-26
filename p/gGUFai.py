"""
Локальный AI-ассистент с когнитивным циклом, постоянной памятью, веб-поиском,
LoRA-обучением с EWC и очередью верифицированных примеров.

Реализованы:
- Самообучение ТОЛЬКО на подтверждённых данных (никакого обучения на собственных
  непроверенных ответах — ни в весах, ни в семантической памяти).
- 4 типа памяти: эпизодическая, семантическая (с эмбеддингами), ошибок, самооценка.
- Когнитивный цикл: восприятие → память → мир → рассуждение → самокритика → верификация → ответ → опыт → обучение.
- Очередь обучения с приоритетами, валидацией до/после, автоматический откат.
- Расширенный бенчмарк (полностью асинхронный).
- Полная поддержка HF (обучение LoRA) и GGUF (инференс на GPU) бэкендов, EWC,
  накопление градиентов без потери шагов, warmup без "обрыва" scheduler'а.

ДВА РЕЖИМА ИСПОЛЬЗОВАНИЯ:
  1. model_backend="hf"   -> обучение LoRA-адаптера (единственный обучаемый режим).
  2. model_backend="gguf" -> быстрый инференс на GPU (n_gpu_layers=-1), опционально
     с уже обученным и экспортированным LoRA-адаптером (gguf_lora_path).
  Обучение (continual_learning_enabled) автоматически отключается в gguf-режиме —
  это режим только для инференса, попытка обучать модель в нём больше не роняет
  процесс, а явно и заранее логируется как отключённая возможность.

  3. Дистилляция знаний: отдельная GGUF-модель-учитель (обычно крупнее студента,
     Config.teacher_gguf_model_path / AI_TEACHER_GGUF_MODEL_PATH) генерирует ответы
     на список вопросов; после фильтра качества (self-consistency между несколькими
     сэмплами учителя, отсев отказов и коротких ответов) они становятся обучающими
     примерами для студента (только если студент в режиме "hf"). См. DistillationEngine
     и команды distill / distill_file в интерактивном режиме.
"""

import asyncio
import hashlib
import json
import logging
import math
import random
import re
import subprocess
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Set
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, AutoModelForCausalLM
from ddgs import DDGS

try:
    from peft import LoraConfig, PeftModel, get_peft_model, TaskType
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    LLAMA_CPP_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    EMBEDDINGS_AVAILABLE = True
except ImportError:
    EMBEDDINGS_AVAILABLE = False
    SentenceTransformer = None
    cosine_similarity = None
    np = None

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("AI-Assistant")


def configure_cuda_visibility(cuda_device: Optional[str]) -> None:
    """
    Явно выбрать GPU до инициализации CUDA-контекста.
    Раньше индекс карты был жёстко зашит в коде (CUDA_VISIBLE_DEVICES=1).
    Теперь это конфигурируемо через Config.cuda_device или переменную окружения
    AI_CUDA_DEVICE. Если ничего не указано — видимость GPU не трогаем (видны все).

    ВАЖНО: вызывать это нужно ДО первого обращения к torch.cuda (до создания
    трейнера/модели), иначе переменная не подействует — CUDA-контекст уже
    инициализирован с текущим набором видимых устройств.
    """
    if cuda_device is not None and cuda_device != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
        logger.info(f"🎯 CUDA_VISIBLE_DEVICES установлен в '{cuda_device}'")
    else:
        logger.info("🎯 CUDA_VISIBLE_DEVICES не переопределён — видны все GPU по умолчанию")


# ---------- Конфигурация ----------
@dataclass
class Config:
    # --- Backend ---
    model_backend: str = "gguf"   # "hf" (обучение LoRA) или "gguf" (инференс на GPU)

    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    system_prompt: str = (
        "Ты — полезный ассистент. Отвечай кратко, по делу, на языке вопроса. "
        "Опирайся строго на предоставленные факты. Если ты не знаешь ответа или "
        "информация отсутствует, честно скажи: «Я не знаю». НЕ придумывай и не "
        "додумывай информацию. Если используешь данные из интернета, ссылайся на них."
    )

    # --- GPU ---
    # Раньше был жёстко зашит CUDA_VISIBLE_DEVICES="1" в коде модуля. Теперь
    # индекс карты задаётся тут (или через переменную окружения AI_CUDA_DEVICE).
    # None = не трогать видимость GPU (используются все доступные).
    cuda_device: Optional[str] = field(default_factory=lambda: os.environ.get("AI_CUDA_DEVICE"))

    # --- GGUF backend (инференс на GPU через llama.cpp) ---
    # Путь обязателен в gguf-режиме. Задаётся конфигом или переменной окружения
    # AI_GGUF_MODEL_PATH — раньше был зашит абсолютный Windows-путь.
    gguf_model_path: str = field(default_factory=lambda: os.environ.get("AI_GGUF_MODEL_PATH", ""))
    gguf_n_ctx: int = 4096
    # -1 = выгрузить все слои на GPU (полный оффлоад). Требует llama-cpp-python,
    # собранный с поддержкой CUDA (CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python).
    gguf_n_gpu_layers: int = -1
    gguf_n_threads: Optional[int] = None
    gguf_chat_format: str = "chatml"
    gguf_lora_path: Optional[str] = None   # путь к LoRA-адаптеру, экспортированному из HF-режима
    gguf_lora_scale: float = 1.0

    # --- LoRA (используется только в model_backend="hf") ---
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: Optional[List[str]] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    lora_adapter_path: str = ""

    learning_rate: float = 1e-4
    buffer_size: int = 1000
    max_seq_len: int = 768
    temperature: float = 0.3
    top_k: int = 50
    top_p: float = 0.8
    max_grad_norm: float = 1.0

    gradient_accumulation_steps: int = 2
    warmup_steps: int = 500
    validation_every: int = 50

    auto_search_enabled: bool = True
    search_triggers: Tuple[str, ...] = (
        "сколько", "когда", "где", "кто", "что такое",
        "курс", "цена", "погода", "новости", "последние",
    )
    max_search_results: int = 8
    search_timeout: int = 15
    web_context_max_len: int = 600

    # --- Когнитивные пороги ---
    confidence_high_threshold: float = 0.85
    confidence_low_threshold: float = 0.30
    min_verification_sources: int = 1

    # --- Непрерывное обучение (только через очередь, только в hf-режиме) ---
    continual_learning_enabled: bool = True
    consolidation_every_n_examples: int = 10
    consolidation_batch_size: int = 8
    consolidation_steps: int = 3
    consolidation_max_ppl_regression: float = 1.15

    # --- Валидационный бенчмарк ---
    benchmark_path: Optional[str] = "benchmark.json"
    validation_prompts: Tuple[Tuple[str, str], ...] = (
        ("Привет, как дела?", "Привет! У меня всё хорошо, спасибо. А у тебя?"),
        ("Сколько будет 2 плюс 2?", "2 плюс 2 равно 4."),
        ("Расскажи о погоде в Москве.", "Я не знаю текущую погоду, но могу поискать в интернете."),
    )

    # --- Автоэкспорт LoRA -> GGUF (мост между обучением и GPU-инференсом) ---
    auto_export_gguf: bool = False
    export_every_n_consolidations: int = 5
    llama_cpp_convert_script: str = ""

    # --- Дистилляция знаний от учителя (GGUF, обычно крупнее студента) в студента (HF+LoRA) ---
    # Учитель грузится ОТДЕЛЬНО от model_backend студента и всегда через GGUF на GPU.
    # ВАЖНО: учитель и студент занимают VRAM одновременно, пока идёт дистилляция —
    # учитывайте это при выборе размеров моделей и n_gpu_layers.
    teacher_gguf_model_path: str = field(default_factory=lambda: os.environ.get("AI_TEACHER_GGUF_MODEL_PATH", ""))
    teacher_gguf_n_ctx: int = 4096
    teacher_gguf_n_gpu_layers: int = -1
    teacher_temperature: float = 0.4
    # Сколько раз переспросить учителя тем же вопросом для проверки согласованности
    # (self-consistency) — вместо слепого доверия единственному сэмплу учителя.
    distillation_self_consistency_samples: int = 2
    # Минимальное пересечение (по словам) между сэмплами учителя, ниже которого
    # ответ считается ненадёжным и в обучение не попадает.
    distillation_min_similarity: float = 0.25
    # Базовый приоритет дистиллированных примеров в очереди обучения (ниже, чем у
    # явных human-verified исправлений с priority=1.0 — учитель не человек).
    distillation_queue_priority: float = 0.5

    # --- Извлечение фактов через LLM ---
    llm_fact_extraction_every_n_turns: int = 5

    memory_path: str = "user_facts.json"
    knowledge_path: str = "web_knowledge.json"
    checkpoint_version: int = 8

    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Параметры для борьбы с галлюцинациями ---
    min_answer_words: int = 3
    max_answer_words: int = 200
    relevance_threshold: float = 0.2

    # --- TensorBoard ---
    tensorboard_dir: Optional[str] = "runs/assistant"

    # --- Семантическая память ---
    embedding_model: str = "all-MiniLM-L6-v2"
    semantic_memory_top_k: int = 5

    def __post_init__(self):
        if self.model_backend not in ("hf", "gguf"):
            raise ValueError(f"model_backend должен быть 'hf' или 'gguf', получено: {self.model_backend!r}")
        if self.model_backend == "gguf" and not self.gguf_model_path:
            raise ValueError(
                "При model_backend='gguf' обязателен путь к модели. "
                "Укажите Config.gguf_model_path или переменную окружения AI_GGUF_MODEL_PATH."
            )
        if self.model_backend == "hf" and not PEFT_AVAILABLE:
            raise ImportError("model_backend='hf' требует peft: pip install peft")
        if EMBEDDINGS_AVAILABLE and not self.embedding_model:
            logger.warning("SentenceTransformers установлен, но embedding_model не указан. Семантическая память будет отключена.")

        # GGUF — режим только для инференса. Раньше continual_learning_enabled=True
        # в этом режиме приводил к RuntimeError при первом же verify(). Теперь просто
        # заранее отключаем и явно предупреждаем, вместо падения в рантайме.
        if self.model_backend != "hf" and self.continual_learning_enabled:
            logger.warning(
                "⚠️ continual_learning_enabled=True несовместимо с model_backend="
                f"'{self.model_backend}' (обучение доступно только в 'hf'). "
                "Автоматически отключаю обучение для этой сессии."
            )
            self.continual_learning_enabled = False


# ---------- Вспомогательные функции ----------
def slugify_model_name(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", name).strip("_").lower()

_tokenizer_cache: Dict[str, AutoTokenizer] = {}

def get_tokenizer(config: Config):
    if config.model_name not in _tokenizer_cache:
        tok = AutoTokenizer.from_pretrained(config.model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        _tokenizer_cache[config.model_name] = tok
    return _tokenizer_cache[config.model_name]

def encode(tokenizer, text: str, config: Config, truncate: bool = True) -> List[int]:
    return tokenizer.encode(
        text, add_special_tokens=True,
        truncation=truncate, max_length=config.max_seq_len if truncate else None,
    )

def decode(tokenizer, ids: List[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=True)

def build_chat_prompt(tokenizer, messages: List[Dict[str, str]], add_generation_prompt: bool = True) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )


# =============================================================================
#  КОГНИТИВНЫЕ МОДУЛИ
# =============================================================================

# ---------- Опыт (Experience) ----------
@dataclass
class Experience:
    user_message: str
    assistant_response: str
    context: str          # объединённый контекст (факты, веб-данные)
    timestamp: float = field(default_factory=time.time)
    confidence: float = 0.0
    verified: bool = False
    important: bool = False
    error_signal: float = 0.0   # 0..1, насколько ошибочен был ответ (если пользователь исправил)
    source: str = "conversation"
    hash: str = field(default_factory=lambda: hashlib.sha1(str(time.time()).encode()).hexdigest()[:8])

    def to_dict(self) -> Dict:
        return {
            "user": self.user_message,
            "assistant": self.assistant_response,
            "context": self.context,
            "timestamp": self.timestamp,
            "confidence": self.confidence,
            "verified": self.verified,
            "important": self.important,
            "error_signal": self.error_signal,
            "source": self.source,
            "hash": self.hash,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "Experience":
        return cls(
            user_message=d["user"],
            assistant_response=d["assistant"],
            context=d["context"],
            timestamp=d.get("timestamp", time.time()),
            confidence=d.get("confidence", 0.0),
            verified=d.get("verified", False),
            important=d.get("important", False),
            error_signal=d.get("error_signal", 0.0),
            source=d.get("source", "conversation"),
            hash=d.get("hash", hashlib.sha1(str(time.time()).encode()).hexdigest()[:8]),
        )


# ---------- 1. Эпизодическая память ----------
class EpisodicMemory:
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.episodes: List[Experience] = []
        self._hash_set: Set[str] = set()

    def store(self, exp: Experience) -> None:
        if exp.hash in self._hash_set:
            return
        self.episodes.append(exp)
        self._hash_set.add(exp.hash)
        if len(self.episodes) > self.max_size:
            old = self.episodes.pop(0)
            self._hash_set.discard(old.hash)

    def retrieve_recent(self, n: int = 5) -> List[Experience]:
        return self.episodes[-n:]

    def retrieve_important(self, min_importance: float = 0.7, n: int = 5) -> List[Experience]:
        important = [e for e in self.episodes if e.important]
        important.sort(key=lambda x: x.timestamp, reverse=True)
        return important[:n]

    def retrieve_by_error(self, min_error: float = 0.5, n: int = 5) -> List[Experience]:
        errors = [e for e in self.episodes if e.error_signal >= min_error]
        errors.sort(key=lambda x: x.error_signal, reverse=True)
        return errors[:n]

    def clear(self) -> None:
        self.episodes.clear()
        self._hash_set.clear()


# ---------- 2. Семантическая память (с эмбеддингами) ----------
class SemanticMemory:
    def __init__(self, config: Config):
        self.config = config
        self.entries: List[Dict] = []          # {"text", "embedding", "metadata", "confidence", "timestamp"}
        self._embeddings_available = EMBEDDINGS_AVAILABLE
        if self._embeddings_available:
            self.encoder = SentenceTransformer(config.embedding_model)
        else:
            self.encoder = None
            logger.warning("SentenceTransformers не установлен – семантическая память будет использовать ключевые слова.")

    def add(self, text: str, metadata: Dict = None, confidence: float = 1.0) -> None:
        if not text.strip():
            return
        h = hashlib.sha1(text.encode()).hexdigest()
        for e in self.entries:
            if e.get("hash") == h:
                return
        embedding = None
        if self._embeddings_available and self.encoder is not None:
            try:
                embedding = self.encoder.encode(text, convert_to_numpy=True).tolist()
            except Exception as e:
                logger.warning(f"Ошибка при генерации эмбеддинга: {e}")
        self.entries.append({
            "text": text,
            "embedding": embedding,
            "metadata": metadata or {},
            "confidence": confidence,
            "timestamp": time.time(),
            "hash": h,
        })
        if len(self.entries) > 5000:
            self.entries.pop(0)

    def search(self, query: str, top_k: int = 3, min_confidence: float = 0.0) -> List[Tuple[str, float]]:
        if not self.entries:
            return []
        if not self._embeddings_available or self.encoder is None:
            words = set(re.findall(r"\w{4,}", query.lower()))
            scored = []
            for e in self.entries:
                if e["confidence"] < min_confidence:
                    continue
                text_words = set(re.findall(r"\w{4,}", e["text"].lower()))
                score = sum(1 for w in words if w in text_words)
                if score > 0:
                    scored.append((e["text"], score / max(1, len(words))))
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:top_k]

        try:
            q_emb = self.encoder.encode(query, convert_to_numpy=True).reshape(1, -1)
            emb_list = [e["embedding"] for e in self.entries if e["embedding"] is not None and e["confidence"] >= min_confidence]
            if not emb_list:
                return []
            emb_matrix = np.vstack(emb_list)
            similarities = cosine_similarity(q_emb, emb_matrix).flatten()
            top_indices = np.argsort(similarities)[::-1][:top_k]
            results = []
            for idx in top_indices:
                if similarities[idx] > 0.1:
                    results.append((self.entries[idx]["text"], float(similarities[idx])))
            return results
        except Exception as e:
            logger.warning(f"Ошибка при векторном поиске: {e}")
            return []


# ---------- 3. Память ошибок ----------
class ErrorMemory:
    def __init__(self, max_size: int = 200):
        self.max_size = max_size
        self.errors: List[Dict] = []

    def store(self, question: str, wrong_answer: str, correct_answer: str, cause: str, context: str) -> None:
        self.errors.append({
            "question": question,
            "wrong_answer": wrong_answer,
            "correct_answer": correct_answer,
            "cause": cause,
            "context": context,
            "timestamp": time.time(),
        })
        if len(self.errors) > self.max_size:
            self.errors.pop(0)

    def retrieve_similar(self, question: str, top_k: int = 2) -> List[Dict]:
        words = set(re.findall(r"\w{4,}", question.lower()))
        scored = []
        for e in self.errors:
            q_words = set(re.findall(r"\w{4,}", e["question"].lower()))
            score = sum(1 for w in words if w in q_words)
            if score > 0:
                scored.append((score, e))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:top_k]]


# ---------- 4. Модель "Я" (SelfModel) ----------
class SelfModel:
    def __init__(self):
        self.identity: Dict = {
            "name": "Assistant",
            "role": "AI system",
            "version": "2.1-cognitive"
        }
        self.goals: List[str] = [
            "help user",
            "avoid false information",
            "improve reasoning",
            "learn from verified feedback"
        ]
        self.abilities: Dict = {
            "web_search": True,
            "persistent_memory": True,
            "self_training": True,
            "semantic_search": EMBEDDINGS_AVAILABLE,
        }
        self.limitations: List[str] = [
            "cannot guarantee truth without verification",
            "depends on provided context",
            "may not know recent events without search"
        ]
        self.current_state: Dict = {
            "active_task": "assist user",
            "last_thought": None,
            "emotional_state": "neutral",
        }
        self.unresolved_questions: List[str] = []
        self.beliefs: Dict = {}

    def update_belief(self, key: str, value: Any, confidence: float) -> None:
        self.beliefs[key] = {"value": value, "confidence": confidence, "updated_at": time.time()}

    def get_belief(self, key: str) -> Optional[Any]:
        return self.beliefs.get(key, {}).get("value")

    def set_state(self, key: str, value: Any) -> None:
        self.current_state[key] = value

    def add_unresolved(self, question: str) -> None:
        if question not in self.unresolved_questions:
            self.unresolved_questions.append(question)

    def resolve_question(self, question: str) -> None:
        if question in self.unresolved_questions:
            self.unresolved_questions.remove(question)

    def summary(self) -> str:
        lines = [
            f"Identity: {self.identity['name']} ({self.identity['role']})",
            f"Goals: {', '.join(self.goals[:3])}",
            f"Current state: {self.current_state.get('active_task', 'idle')}",
            f"Unresolved questions: {len(self.unresolved_questions)}",
        ]
        return "\n".join(lines)


# ---------- 5. Упрощённая модель мира (WorldModel) ----------
class WorldModel:
    def __init__(self):
        self.entities: Dict[str, Dict] = {}
        self.relations: List[Tuple[str, str, str, float]] = []

    def add_entity(self, entity_type: str, attributes: Dict, confidence: float = 1.0) -> None:
        if entity_type not in self.entities:
            self.entities[entity_type] = {}
        for k, v in attributes.items():
            self.entities[entity_type][k] = v

    def add_relation(self, subject: str, predicate: str, obj: str, confidence: float = 1.0) -> None:
        self.relations.append((subject, predicate, obj, confidence))

    def get_entity(self, entity_type: str) -> Optional[Dict]:
        return self.entities.get(entity_type)

    def query_relations(self, subject: str, predicate: Optional[str] = None) -> List[Tuple[str, str, float]]:
        results = []
        for s, p, o, c in self.relations:
            if s == subject and (predicate is None or p == predicate):
                results.append((p, o, c))
        return results

    def summary(self) -> str:
        lines = [f"Entities: {len(self.entities)} types", f"Relations: {len(self.relations)}"]
        return "\n".join(lines)


# ---------- 6. Очередь обучения с приоритетами ----------
class LearningQueue:
    def __init__(self, max_size: int = 200):
        self.queue: List[Dict] = []
        self.max_size = max_size

    def add(self, exp: Experience, priority: float) -> None:
        for item in self.queue:
            if item["experience"].hash == exp.hash:
                return
        self.queue.append({"experience": exp, "priority": priority, "added_at": time.time()})
        self.queue.sort(key=lambda x: x["priority"], reverse=True)
        if len(self.queue) > self.max_size:
            self.queue.pop()

    def pop_batch(self, batch_size: int) -> List[Experience]:
        batch = []
        while self.queue and len(batch) < batch_size:
            batch.append(self.queue.pop(0)["experience"])
        return batch

    def __len__(self) -> int:
        return len(self.queue)


# ---------- 7. Бенчмарк (полностью асинхронный) ----------
class Benchmark:
    """
    Раньше Benchmark.run() был синхронным и вызывал asyncio.run(...) внутри
    уже работающего event loop (когда команда "bench" вводилась в интерактивном
    async-цикле main()) — это гарантированно кидало RuntimeError. Теперь run()
    сам async и должен вызываться через `await`.
    """
    def __init__(self, config: Config):
        self.config = config
        self.tests: List[Dict] = []
        self._load_default_tests()

    def _load_default_tests(self) -> None:
        default = [
            {"category": "factual", "question": "Сколько будет 2 + 2?", "expected": "4", "must_contain": ["4"]},
            {"category": "memory", "question": "Как тебя зовут?", "expected": "ассистент", "must_contain": ["ассистент"]},
            {"category": "reasoning", "question": "Если у меня 3 яблока и я съем 1, сколько останется?", "expected": "2", "must_contain": ["2"]},
        ]
        if self.config.benchmark_path and Path(self.config.benchmark_path).exists():
            try:
                with open(self.config.benchmark_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                self.tests = loaded
                return
            except Exception as e:
                logger.warning(f"Не удалось загрузить бенчмарк из файла: {e}")
        self.tests = default
        if self.config.benchmark_path:
            try:
                Path(self.config.benchmark_path).parent.mkdir(parents=True, exist_ok=True)
                with open(self.config.benchmark_path, "w", encoding="utf-8") as f:
                    json.dump(self.tests, f, ensure_ascii=False, indent=2)
            except Exception as e:
                logger.warning(f"Не удалось сохранить бенчмарк: {e}")

    async def run(self, assistant: "DecentralizedAI") -> Dict[str, float]:
        total = len(self.tests)
        correct = 0
        details = []
        for test in self.tests:
            question = test["question"]
            response, _ = await assistant._get_response_raw(question)
            expected = test.get("expected", "")
            must_contain = test.get("must_contain", [])
            ok = False
            if expected and expected.lower() in response.lower():
                ok = True
            elif must_contain and all(w.lower() in response.lower() for w in must_contain):
                ok = True
            details.append({"question": question, "response": response, "ok": ok})
            if ok:
                correct += 1
        return {
            "accuracy": correct / total if total > 0 else 0.0,
            "correct": correct,
            "total": total,
            "details": details
        }


# =============================================================================
#  ФАКТЫ / ВЕБ-ЗНАНИЯ
# =============================================================================

class FactMemory:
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

    def extract_regex(self, text: str) -> List[str]:
        stored = []
        for pattern, key in self._PATTERNS:
            m = pattern.search(text)
            if m:
                self.set(key, m.group(1).strip())
                stored.append(key)
        return stored

    async def extract_via_llm(self, trainer: "GPT2OnlineTrainer", user_msg: str, assistant_msg: str) -> List[str]:
        prompt = (
            "Извлеки новые факты о пользователе из диалога и верни СТРОГО JSON-объект "
            '{"ключ": "значение", ...}. Если новых фактов нет — верни {}.\n\n'
            f"Пользователь: {user_msg}\nАссистент: {assistant_msg}\n\nJSON:"
        )
        try:
            raw = trainer.generate(prompt, max_new_tokens=150)
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            data = json.loads(match.group(0)) if match else {}
        except Exception as e:
            logger.debug(f"LLM-извлечение фактов не дало валидный JSON: {e}")
            return []
        stored = []
        for k, v in data.items():
            if isinstance(v, str) and v.strip() and isinstance(k, str):
                self.set(k.strip()[:40], v.strip()[:200])
                stored.append(k)
        return stored

    def set(self, key: str, value: str, confidence: float = 1.0) -> None:
        self.facts[key] = {"value": value, "updated_at": time.time(), "confidence": confidence}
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
        lines = []
        for k, v in self.facts.items():
            conf = v.get("confidence", 1.0)
            lines.append(f"- {k}: {v['value']} (уверенность {conf:.0%})")
        return "Известные факты о пользователе:\n" + "\n".join(lines)


class WebKnowledgeBase:
    def __init__(self, path: str, max_entries: int = 3000):
        self.path = Path(path)
        self.max_entries = max_entries
        self.entries: List[Dict] = []
        self._seen = set()
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            try:
                self.entries = json.loads(self.path.read_text(encoding="utf-8"))
                self._seen = {e["hash"] for e in self.entries}
            except Exception as e:
                logger.error(f"Не удалось прочитать базу знаний: {e}")

    def _save(self) -> None:
        try:
            self.path.write_text(
                json.dumps(self.entries, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as e:
            logger.error(f"Не удалось сохранить базу знаний: {e}")

    def add(self, query: str, summary: str) -> bool:
        if not summary.strip():
            return False
        h = hashlib.sha1(f"{query.lower().strip()}::{summary[:200]}".encode()).hexdigest()
        if h in self._seen:
            return False
        self._seen.add(h)
        self.entries.append({
            "query": query, "summary": summary[:1500],
            "hash": h, "added_at": time.time(),
        })
        if len(self.entries) > self.max_entries:
            removed = self.entries.pop(0)
            self._seen.discard(removed["hash"])
        self._save()
        return True

    def search_context(self, message: str, top_k: int = 3) -> str:
        words = set(re.findall(r"\w{4,}", message.lower()))
        if not words or not self.entries:
            return ""
        scored = []
        for e in self.entries:
            text = (e["query"] + " " + e["summary"]).lower()
            score = sum(1 for w in words if w in text)
            if score > 0:
                scored.append((score, e))
        if not scored:
            return ""
        scored.sort(key=lambda x: x[0], reverse=True)
        top = [e["summary"] for _, e in scored[:top_k]]
        return "Ранее выученные факты из интернета по теме:\n" + "\n".join(f"- {t}" for t in top)


# ---------- EWC ----------
class EWC:
    def __init__(self, model, config: Config, dataloader=None):
        self.model = model
        self.config = config
        self.fisher = {}
        self.old_params = {}
        self.dataloader = dataloader

    def update_old_params(self):
        self.old_params = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.old_params[name] = param.data.clone()

    def accumulate_fisher(self, fisher_dict, alpha=0.9):
        if not self.fisher:
            self.fisher = fisher_dict
        else:
            for name in self.fisher:
                if name in fisher_dict:
                    self.fisher[name] = alpha * self.fisher[name] + (1 - alpha) * fisher_dict[name]

    def ewc_loss(self, lambda_ewc=1.0):
        loss = 0.0
        if not self.fisher or not self.old_params:
            return loss
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.fisher:
                loss += (self.fisher[name] * (param - self.old_params[name]) ** 2).sum()
        return lambda_ewc * loss


# ---------- PrioritizedReplayBuffer ----------
class PrioritizedReplayBuffer:
    def __init__(self, capacity: int, alpha: float = 0.6, beta: float = 0.4, beta_increment: float = 0.001):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.buffer: List[Any] = []
        self.priorities: List[float] = []
        self._seen_hashes = set()
        self.max_priority = 1.0

    def push(self, item: Any, error: float = None):
        if not item:
            return
        h = hash(item) if hasattr(item, '__hash__') else hash(str(item))
        if h in self._seen_hashes:
            for i, (it, p) in enumerate(zip(self.buffer, self.priorities)):
                if hash(it) == h:
                    if error is not None:
                        self.priorities[i] = max(self.priorities[i], error)
                    return
        else:
            self._seen_hashes.add(h)

        priority = error if error is not None else self.max_priority
        self.buffer.append(item)
        self.priorities.append(priority)
        if len(self.buffer) > self.capacity:
            removed = self.buffer.pop(0)
            self.priorities.pop(0)
            if hasattr(removed, '__hash__'):
                self._seen_hashes.discard(hash(removed))

    def sample(self, batch_size: int) -> Tuple[List[Any], List[float], List[int]]:
        if len(self.buffer) == 0:
            return [], [], []
        probs = np.array(self.priorities) ** self.alpha
        probs /= probs.sum()
        indices = np.random.choice(len(self.buffer), min(batch_size, len(self.buffer)), p=probs, replace=False)
        items = [self.buffer[i] for i in indices]
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        self.beta = min(1.0, self.beta + self.beta_increment)
        return items, weights.tolist(), indices

    def update_priorities(self, indices: List[int], errors: List[float]):
        for idx, err in zip(indices, errors):
            if idx < len(self.priorities):
                self.priorities[idx] = abs(err) + 1e-6
                if self.priorities[idx] > self.max_priority:
                    self.max_priority = self.priorities[idx]

    def __len__(self):
        return len(self.buffer)


# ---------- HF-модель (обучение LoRA) ----------
class HFOnlineModel(nn.Module):
    def __init__(self, config: Config, device: str = None):
        super().__init__()
        self.device = device or config.device
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        base_model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            dtype=dtype,
            device_map={"": self.device}
        )

        adapter_dir = config.lora_adapter_path or f"lora_adapter_{slugify_model_name(config.model_name)}"
        if Path(adapter_dir).exists():
            base_model = PeftModel.from_pretrained(base_model, adapter_dir, is_trainable=True)
            logger.info(f"🔌 LoRA-адаптер подхвачен из {adapter_dir}")
        else:
            lora_cfg = LoraConfig(
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=config.lora_target_modules,
                task_type=TaskType.CAUSAL_LM,
            )
            base_model = get_peft_model(base_model, lora_cfg)
            logger.info(f"🆕 Новый LoRA-адаптер создан (r={config.lora_r}, alpha={config.lora_alpha})")
            base_model.print_trainable_parameters()

        self.adapter_dir = adapter_dir
        self.model = base_model
        self.hf_config = self.model.config
        logger.info(f"✅ Модель загружена на {self.device}")

    def forward(self, input_ids, attention_mask=None, labels=None):
        return self.model(input_ids, attention_mask=attention_mask, labels=labels)

    def generate(self, input_ids, attention_mask=None, pad_token_id=None, **kwargs):
        self.model.eval()
        with torch.no_grad():
            return self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                pad_token_id=pad_token_id,
                **kwargs
            )


# ---------- GGUF-модель (инференс на GPU через llama.cpp) ----------
class GGUFModel:
    """
    Раньше принимала целиком Config и была жёстко привязана к роли "backend
    основного ассистента". Теперь параметры явные — так одну и ту же обёртку
    можно использовать и как основной serving-backend, и как отдельную
    модель-учителя для дистилляции знаний (см. DistillationEngine ниже),
    не таская для этого второй фиктивный Config.
    """
    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,
        n_threads: Optional[int] = None,
        chat_format: str = "chatml",
        lora_path: Optional[str] = None,
        lora_scale: float = 1.0,
        role: str = "модель",
    ):
        if not LLAMA_CPP_AVAILABLE:
            raise ImportError(
                "GGUF backend требует llama-cpp-python с поддержкой CUDA:\n"
                '  CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --no-cache-dir'
            )
        resolved_path = Path(model_path)
        if not resolved_path.exists():
            raise FileNotFoundError(f"GGUF-файл не найден ({role}): {resolved_path}")

        kwargs = dict(
            model_path=str(resolved_path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=True,
            logits_all=True,
            chat_format=chat_format,
        )
        if n_threads:
            kwargs["n_threads"] = n_threads
        if lora_path:
            lora_path_p = Path(lora_path)
            if not lora_path_p.exists():
                raise FileNotFoundError(f"GGUF LoRA-адаптер не найден ({role}): {lora_path_p}")
            kwargs["lora_path"] = str(lora_path_p)
            kwargs["lora_scale"] = lora_scale
            logger.info(f"🔌 [{role}] GGUF LoRA-адаптер применён при загрузке: {lora_path_p}")

        if n_gpu_layers == 0:
            logger.warning(
                f"⚠️ [{role}] n_gpu_layers=0 — модель будет выполняться на CPU. "
                "Для GPU-инференса установите -1 (все слои) или число слоёв > 0."
            )
        else:
            logger.info(
                f"🚀 [{role}] GGUF на GPU: n_gpu_layers={n_gpu_layers} "
                "(-1 = полный оффлоад всех слоёв). Если llama-cpp-python собран без "
                "CUDA-поддержки, слои всё равно останутся на CPU без явной ошибки — "
                "проверьте лог загрузки ниже на строку 'offloaded .../... layers to GPU'."
            )

        self.llm = Llama(**kwargs)
        logger.info(f"📦 [{role}] GGUF-модель загружена: {resolved_path}")

    def generate_chat(
        self, messages: List[Dict[str, str]], max_new_tokens: int = 150,
        temperature: float = 0.3, top_k: int = 50, top_p: float = 0.8,
        repeat_penalty: float = 1.2,
    ) -> str:
        try:
            out = self.llm.create_chat_completion(
                messages=messages, max_tokens=max_new_tokens,
                temperature=temperature, top_k=top_k, top_p=top_p,
                repeat_penalty=repeat_penalty,
            )
            return out["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.error(f"Ошибка генерации чата: {e}")
            return "Извините, произошла ошибка при генерации ответа."

    def generate_raw(
        self, prompt: str, max_new_tokens: int = 150,
        temperature: float = 0.3, top_k: int = 50, top_p: float = 0.8,
        repeat_penalty: float = 1.2,
    ) -> str:
        try:
            out = self.llm.create_completion(
                prompt=prompt, max_tokens=max_new_tokens,
                temperature=temperature, top_k=top_k, top_p=top_p,
                repeat_penalty=repeat_penalty,
            )
            return out["choices"][0]["text"].strip()
        except Exception as e:
            logger.error(f"Ошибка генерации: {e}")
            return ""

    def perplexity(self, text: str) -> float:
        try:
            out = self.llm.create_completion(prompt=text, max_tokens=0, echo=True, logprobs=1)
            token_logprobs = [lp for lp in out["choices"][0]["logprobs"]["token_logprobs"] if lp is not None]
            if not token_logprobs:
                return float("inf")
            return float(math.exp(-sum(token_logprobs) / len(token_logprobs)))
        except Exception as e:
            logger.error(f"Не удалось оценить perplexity через GGUF backend: {e}")
            return float("inf")


# ---------- Веб-поиск ----------
class AdaptiveWebSearch:
    def __init__(self, config: Config):
        self.config = config
        self._semaphore = asyncio.Semaphore(3)

    def should_search(self, question: str) -> Dict:
        q = question.lower()
        matched = [t for t in self.config.search_triggers if t in q]
        if matched:
            return {"need_search": True, "reason": f"триггеры актуальности: {matched}", "query": question}
        if len(question.split()) >= 5 and "?" in q:
            return {"need_search": True, "reason": "длинный вопрос", "query": question}
        return {"need_search": False, "reason": "стабильное общее знание"}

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

                    question_words = set(re.findall(r"\w{4,}", query.lower()))
                    seen, filtered = set(), []
                    for r in results:
                        body = r.get("body", "")
                        if not body:
                            continue
                        body_words = set(re.findall(r"\w{4,}", body.lower()))
                        if question_words and not (body_words & question_words):
                            continue
                        key = body[:100]
                        if key in seen:
                            continue
                        seen.add(key)
                        snippet = body[:self.config.web_context_max_len]
                        if len(body) > self.config.web_context_max_len:
                            snippet += "..."
                        filtered.append(f"- {snippet}")
                        if len(filtered) >= self.config.max_search_results:
                            break

                    if not filtered:
                        logger.info("Поиск не дал релевантных сниппетов.")
                        return ""
                    return "\n".join(filtered)

                except Exception as e:
                    logger.error(f"Ошибка поиска (попытка {attempt + 1}): {e}")
                    if attempt < retries:
                        await asyncio.sleep(1 * (attempt + 1))
            return ""


# ---------- Дистилляция знаний от учителя (GGUF) в студента (HF+LoRA) ----------
class DistillationEngine:
    """
    Response-level knowledge distillation: учитель (обычно более крупная GGUF-модель,
    например тот же Qwen3.5-9B, что раньше был захардкожен как gguf_model_path)
    генерирует ответы, которые затем становятся обучающими примерами для студента.

    Почему не distillation по логитам (soft targets/KL-divergence)? Учитель работает
    через llama.cpp с собственным токенайзером и словарём, студент — через HF
    transformers с другим токенайзером. Прямое сопоставление распределений вероятностей
    между двумя разными токенайзерами нетривиально и хрупко. Response-level дистилляция
    (учитель генерирует текст → текст становится training target для студента, как
    обычный verified Experience) — стандартный практичный компромисс и переиспользует
    уже исправленную маскировку "обучаемся только на ответе" из learn_from_experience().

    Учитель НЕ считается непогрешимым источником истины только потому что он крупнее.
    Поэтому здесь есть фильтр качества:
      1. self-consistency — учителя переспрашивают N раз, если ответы расходятся по
         смыслу (низкое пересечение по словам) — пример отбрасывается;
      2. отсекаются слишком короткие ответы и явные отказы ("не знаю" и т.п.);
      3. итоговый confidence и приоритет в очереди обучения ниже, чем у примеров,
         подтверждённых человеком (verify_last_response/correct_response).
    Дистиллированные примеры проходят через тот же LearningQueue → EWC → откат по
    валидационной перплексии, что и обычное обучение — отдельного "быстрого пути" в
    обход защит нет.
    """

    def __init__(self, config: Config):
        self.config = config
        self._teacher: Optional[GGUFModel] = None

    def _ensure_teacher(self) -> GGUFModel:
        if self._teacher is None:
            if not self.config.teacher_gguf_model_path:
                raise ValueError(
                    "Для дистилляции нужен путь к модели-учителю: "
                    "Config.teacher_gguf_model_path или переменная окружения "
                    "AI_TEACHER_GGUF_MODEL_PATH."
                )
            logger.info("🧑‍🏫 Загружаю модель-учителя для дистилляции (отдельно от студента)...")
            self._teacher = GGUFModel(
                model_path=self.config.teacher_gguf_model_path,
                n_ctx=self.config.teacher_gguf_n_ctx,
                n_gpu_layers=self.config.teacher_gguf_n_gpu_layers,
                n_threads=self.config.gguf_n_threads,
                chat_format=self.config.gguf_chat_format,
                role="учитель",
            )
        return self._teacher

    def unload_teacher(self) -> None:
        """Освободить VRAM учителя после того, как дистилляция закончена."""
        if self._teacher is not None:
            del self._teacher
            self._teacher = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("🧑‍🏫 Учитель выгружен, VRAM освобождена.")

    @staticmethod
    def _word_overlap(a: str, b: str) -> float:
        wa = set(re.findall(r"\w{4,}", a.lower()))
        wb = set(re.findall(r"\w{4,}", b.lower()))
        if not wa or not wb:
            return 0.0
        return len(wa & wb) / max(1, len(wa | wb))

    def _sample_teacher(self, messages: List[Dict[str, str]], n_samples: int) -> List[str]:
        teacher = self._ensure_teacher()
        outputs = []
        for i in range(max(1, n_samples)):
            # первый сэмпл — на базовой (низкой) температуре для качества,
            # последующие — чуть выше, чтобы проверка согласованности была осмысленной
            temp = self.config.teacher_temperature if i == 0 else min(1.0, self.config.teacher_temperature + 0.25)
            text = teacher.generate_chat(
                messages, max_new_tokens=300,
                temperature=temp, top_k=self.config.top_k, top_p=self.config.top_p,
            )
            if text:
                outputs.append(text)
        return outputs

    def distill_one(self, question: str, system_prompt: str, extra_context: str = "") -> Optional[Experience]:
        """Синхронный (блокирующий) вызов — из async-кода вызывать через asyncio.to_thread."""
        system_content = system_prompt
        if extra_context:
            system_content += "\n\n" + extra_context
        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": question},
        ]
        samples = self._sample_teacher(messages, self.config.distillation_self_consistency_samples)
        if not samples:
            return None

        best = samples[0].strip()
        if len(best.split()) < self.config.min_answer_words:
            logger.debug(f"Дистилляция: слишком короткий ответ учителя, отброшено: {question[:60]}")
            return None
        refusal_markers = ("не знаю", "не могу ответить", "недостаточно информации", "нет данных")
        if any(m in best.lower() for m in refusal_markers):
            logger.debug(f"Дистилляция: учитель отказался отвечать, отброшено: {question[:60]}")
            return None

        if len(samples) > 1:
            sims = [self._word_overlap(samples[0], s) for s in samples[1:]]
            agreement = sum(sims) / len(sims)
        else:
            agreement = 0.5  # только один сэмпл запрошен — не проверить консистентность, средняя уверенность

        if agreement < self.config.distillation_min_similarity:
            logger.info(
                f"🧑‍🏫 Дистилляция отклонена (учитель непоследователен, "
                f"согласованность {agreement:.2f} < {self.config.distillation_min_similarity}): {question[:60]}"
            )
            return None

        confidence = min(0.95, 0.4 + agreement * 0.5)
        return Experience(
            user_message=question,
            assistant_response=best,
            context="[дистилляция] Ответ сгенерирован моделью-учителем, не подтверждён человеком.",
            confidence=confidence,
            verified=False,
            important=confidence > 0.7,
            source="distillation",
        )

    def distill_batch(self, questions: List[str], system_prompt: str) -> List[Experience]:
        results = []
        for q in questions:
            q = q.strip()
            if not q:
                continue
            exp = self.distill_one(q, system_prompt)
            if exp is not None:
                results.append(exp)
        return results


# ---------- Тренер ----------
class GPT2OnlineTrainer:
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.device)
        self.hf_mode = config.model_backend == "hf"

        slug = slugify_model_name(config.model_name if self.hf_mode else config.gguf_model_path)
        self.save_path = Path(f"model_{slug}.pth")
        self.manual_save_path = Path(f"model_{slug}_manual.pth")
        self.final_save_path = Path(f"model_{slug}_final.pth")
        self.best_save_path = Path(f"model_{slug}_best.pth")

        self.buffer = PrioritizedReplayBuffer(config.buffer_size)
        self.step_count = 0
        self.total_examples = 0
        self._last_consolidation_at = 0
        self._consolidation_count = 0
        self._best_val_ppl = float("inf")
        self._accumulation_step = 0

        self.ewc = None
        self.lambda_ewc = 1.0

        self.validation_data = []
        if self.hf_mode and config.validation_prompts:
            self.tokenizer = get_tokenizer(config)
            for q, a in config.validation_prompts:
                messages = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
                full_messages = [{"role": "system", "content": config.system_prompt}] + messages
                prompt = build_chat_prompt(self.tokenizer, full_messages)
                self.validation_data.append(prompt)

        if self.hf_mode:
            self.tokenizer = get_tokenizer(config)
            self.pad_idx = self.tokenizer.pad_token_id
            self.model = HFOnlineModel(config, device=self.device)

            trainable_params = [p for p in self.model.parameters() if p.requires_grad]
            self.optimizer = optim.AdamW(
                trainable_params,
                lr=config.learning_rate,
                weight_decay=0.01,
            )

            # РАНЬШЕ: OneCycleLR с захардкоженным total_steps=10000 — при превышении
            # этого числа шагов PyTorch кидает исключение ("Tried to step X times").
            # Система непрерывного обучения не имеет фиксированного горизонта, поэтому
            # такой scheduler в принципе не подходит. Теперь — линейный warmup, затем
            # постоянный LR. Никогда не "заканчивается".
            warmup_steps = max(1, config.warmup_steps)

            def lr_lambda(step: int) -> float:
                if step < warmup_steps:
                    return float(step + 1) / float(warmup_steps)
                return 1.0

            self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

            self.use_amp = self.device.type == "cuda"
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

            if self.save_path.exists():
                try:
                    self.load(str(self.save_path))
                except Exception as e:
                    logger.error(f"Не удалось загрузить checkpoint: {e}. Стартуем с нуля.")

            if TENSORBOARD_AVAILABLE and config.tensorboard_dir:
                self.writer = SummaryWriter(config.tensorboard_dir)
            else:
                self.writer = None
        else:
            self.tokenizer = None
            self.pad_idx = None
            self.model = GGUFModel(
                model_path=config.gguf_model_path,
                n_ctx=config.gguf_n_ctx,
                n_gpu_layers=config.gguf_n_gpu_layers,
                n_threads=config.gguf_n_threads,
                chat_format=config.gguf_chat_format,
                lora_path=config.gguf_lora_path,
                lora_scale=config.gguf_lora_scale,
                role="студент",
            )
            self.optimizer = None
            self.scheduler = None
            self.use_amp = False
            self.writer = None
            logger.info("ℹ️ GGUF backend активен: только инференс (на GPU, если n_gpu_layers != 0).")

    # ---- генерация ----
    def generate_from_messages(self, messages: List[Dict[str, str]], max_new_tokens: int = 150) -> str:
        if self.hf_mode:
            prompt = build_chat_prompt(self.tokenizer, messages)
            return self.generate(prompt, max_new_tokens)
        return self.model.generate_chat(
            messages, max_new_tokens=max_new_tokens,
            temperature=self.config.temperature, top_k=self.config.top_k, top_p=self.config.top_p,
        )

    def generate(self, seed_text: str, max_new_tokens: int = 150) -> str:
        if not self.hf_mode:
            return self.model.generate_raw(
                seed_text, max_new_tokens=max_new_tokens,
                temperature=self.config.temperature, top_k=self.config.top_k, top_p=self.config.top_p,
            )

        self.model.model.eval()
        with torch.no_grad():
            input_ids = encode(self.tokenizer, seed_text, self.config)
            if not input_ids:
                return ""
            if len(input_ids) > self.config.max_seq_len:
                input_ids = input_ids[-self.config.max_seq_len:]

            input_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
            attention_mask = torch.ones_like(input_tensor)

            outputs = self.model.generate(
                input_tensor, attention_mask=attention_mask, pad_token_id=self.pad_idx,
                max_new_tokens=max_new_tokens, temperature=self.config.temperature,
                top_k=self.config.top_k, top_p=self.config.top_p,
                eos_token_id=self.tokenizer.eos_token_id, do_sample=True,
                repetition_penalty=1.2, no_repeat_ngram_size=3,
            )
            generated = outputs[0].tolist()
            if len(generated) > len(input_ids):
                generated = generated[len(input_ids):]
            return decode(self.tokenizer, generated).strip()

    @torch.no_grad()
    def perplexity(self, text: str) -> float:
        if not self.hf_mode:
            return float("inf")
        ids = encode(self.tokenizer, text, self.config)
        if len(ids) < 2:
            return float("inf")
        self.model.model.eval()
        input_tensor = torch.tensor([ids], dtype=torch.long, device=self.device)
        attention_mask = torch.ones_like(input_tensor)
        outputs = self.model(input_tensor, attention_mask=attention_mask, labels=input_tensor)
        loss = outputs.loss
        if loss is None or torch.isnan(loss) or torch.isinf(loss):
            return float("inf")
        return float(torch.exp(loss).item())

    def _validate(self) -> float:
        if not self.validation_data:
            return float("inf")
        total_ppl = 0.0
        count = 0
        for text in self.validation_data:
            ppl = self.perplexity(text)
            if ppl != float("inf"):
                total_ppl += ppl
                count += 1
        return total_ppl / count if count > 0 else float("inf")

    def _require_trainable(self):
        if not self.hf_mode:
            raise RuntimeError(
                "Обучение недоступно: активен GGUF backend. Переключитесь на model_backend='hf'."
            )

    def build_training_pair(self, exp: "Experience") -> Tuple[Optional[List[int]], Optional[List[bool]]]:
        """
        Строит токены полного диалога (system+context / user / assistant) и булеву
        маску, где True стоит ТОЛЬКО на токенах ответа ассистента.

        РАНЬШЕ: train_on_batch() вызывался без answer_masks, из-за чего в
        _prepare_batch маскировался только паддинг, и модель обучалась
        предсказывать весь system prompt и вопрос пользователя как таргет —
        а не только собственно ответ. Это исправлено здесь.
        """
        system_content = self.config.system_prompt
        if exp.context:
            system_content += "\n\n" + exp.context

        prefix_messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": exp.user_message},
        ]
        full_messages = prefix_messages + [
            {"role": "assistant", "content": exp.assistant_response}
        ]

        prefix_text = build_chat_prompt(self.tokenizer, prefix_messages, add_generation_prompt=True)
        full_text = build_chat_prompt(self.tokenizer, full_messages, add_generation_prompt=False)

        # Кодируем БЕЗ усечения, чтобы длина full_ids корректно включала весь prefix
        # как строгий префикс (усечение по отдельности могло бы сломать это соответствие).
        prefix_ids = encode(self.tokenizer, prefix_text, self.config, truncate=False)
        full_ids = encode(self.tokenizer, full_text, self.config, truncate=False)

        if len(full_ids) <= len(prefix_ids):
            # Пустой или вырожденный ответ ассистента — нечего обучать.
            return None, None

        mask = [False] * len(prefix_ids) + [True] * (len(full_ids) - len(prefix_ids))

        # Усечение по max_seq_len — режем СЛЕВА, чтобы сохранить хвост (ответ),
        # который и является таргетом обучения.
        if len(full_ids) > self.config.max_seq_len:
            cut = len(full_ids) - self.config.max_seq_len
            full_ids = full_ids[cut:]
            mask = mask[cut:]

        if not any(mask):
            # После усечения от ответа ничего не осталось.
            return None, None

        return full_ids, mask

    def _prepare_batch(self, sequences: List[List[int]], answer_mask: List[List[bool]] = None):
        if not sequences:
            return None, None, None
        inputs = [torch.tensor(seq, dtype=torch.long) for seq in sequences]
        inputs_padded = pad_sequence(inputs, batch_first=True, padding_value=self.pad_idx)
        attention_mask = (inputs_padded != self.pad_idx).long()
        labels = inputs_padded.clone()
        if answer_mask is not None:
            max_len = inputs_padded.size(1)
            padded_masks = []
            for mask in answer_mask:
                padded = list(mask) + [False] * (max_len - len(mask))
                padded_masks.append(padded)
            mask_tensor = torch.tensor(padded_masks, dtype=torch.bool, device=self.device)
            labels[~mask_tensor] = -100
        else:
            labels[attention_mask == 0] = -100
        return (
            inputs_padded.to(self.device),
            labels.to(self.device),
            attention_mask.to(self.device),
        )

    def train_on_batch(self, sequences: List[List[int]], answer_masks: List[List[bool]] = None, epochs: int = 1) -> float:
        """
        РАНЬШЕ: после основного цикла эпох здесь был ещё один блок, который
        принудительно делал optimizer.step()/scheduler.step() даже если
        накопилось меньше gradient_accumulation_steps микрошагов. Это сводило
        на нет смысл накопления градиента (шаг всё равно происходил на
        недонакопленном градиенте) и ускоряло расход шагов scheduler'а.
        Теперь накопление честно продолжается МЕЖДУ вызовами этого метода
        (self._accumulation_step — состояние трейнера), а шаг делается только
        когда счётчик реально достиг gradient_accumulation_steps. Незавершённое
        накопление можно принудительно сбросить методом flush_gradients().
        """
        self._require_trainable()
        if not sequences:
            return 0.0
        inputs, labels, mask = self._prepare_batch(sequences, answer_masks)
        if inputs is None:
            return 0.0

        self.model.model.train()
        total_loss, valid_steps = 0.0, 0
        for _ in range(epochs):
            if self._accumulation_step == 0:
                self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                outputs = self.model(inputs, attention_mask=mask, labels=labels)
                loss = outputs.loss
                if self.ewc is not None and self.ewc.fisher:
                    ewc_loss = self.ewc.ewc_loss(self.lambda_ewc)
                    loss = loss + ewc_loss

            if loss is None or torch.isnan(loss) or torch.isinf(loss):
                logger.warning("Пропуск шага: loss отсутствует или NaN/Inf.")
                continue

            loss = loss / self.config.gradient_accumulation_steps

            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            self._accumulation_step += 1

            if self._accumulation_step % self.config.gradient_accumulation_steps == 0:
                trainable_params = [p for p in self.model.parameters() if p.requires_grad]
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, self.config.max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(trainable_params, self.config.max_grad_norm)
                    self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self._accumulation_step = 0

            total_loss += loss.item() * self.config.gradient_accumulation_steps
            valid_steps += 1

        return total_loss / valid_steps if valid_steps else 0.0

    def flush_gradients(self) -> None:
        """
        Принудительно делает optimizer.step() для незавершённого накопления
        градиента (если оно есть) и сбрасывает счётчик. Нужно вызывать перед
        операциями, которые сами трогают градиенты модели (расчёт Fisher для
        EWC) или перед сохранением/остановкой — иначе накопленный, но ещё не
        применённый градиент будет молча потерян через zero_grad() в другом
        месте, а счётчик _accumulation_step рассинхронизируется с реальным
        состоянием градиентов.
        """
        if not self.hf_mode or self._accumulation_step == 0:
            return
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if self.use_amp:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, self.config.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(trainable_params, self.config.max_grad_norm)
            self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self._accumulation_step = 0

    def remember_example(self, text: str, loss_value: float = None) -> None:
        self._require_trainable()
        token_ids = encode(self.tokenizer, text, self.config)
        if len(token_ids) < 3:
            return
        self.buffer.push((token_ids, None), error=loss_value)
        self.total_examples += 1

    def learn_from_feedback_text(self, text: str) -> float:
        """
        Обучение на сыром тексте фидбэка без ролевой структуры диалога.
        Используется редко (явное текстовое исправление без пары вопрос/ответ) —
        в этом случае маскировать "только ответ" технически нечем, поэтому здесь
        по-прежнему обучение идёт на всём тексте. Для основного пути обучения
        (verified Experience) используйте learn_from_experience(), где корректно
        маскируется всё, кроме ответа ассистента.
        """
        self._require_trainable()
        token_ids = encode(self.tokenizer, text, self.config)
        if len(token_ids) < 3:
            return 0.0
        loss = self.train_on_batch([token_ids], epochs=1)
        self.buffer.push((token_ids, None), error=loss)
        self.step_count += 1
        self.save(str(self.save_path))
        return loss

    def learn_from_experience(self, exp: Experience) -> float:
        """Обучение на подтверждённом опыте — таргет только ответ ассистента."""
        self._require_trainable()
        token_ids, mask = self.build_training_pair(exp)
        if token_ids is None:
            return 0.0
        loss = self.train_on_batch([token_ids], answer_masks=[mask], epochs=1)
        self.buffer.push((token_ids, tuple(mask)), error=loss)
        self.step_count += 1
        self.save(str(self.save_path))
        return loss

    def _compute_fisher_on_buffer(self, sample_size=50):
        if len(self.buffer) == 0:
            return None
        # Сбрасываем любое незавершённое накопление ПЕРЕД тем, как вручную дёргать
        # backward()/zero_grad() в этом методе — иначе zero_grad() ниже молча
        # уничтожит накопленный, но ещё не применённый градиент от train_on_batch,
        # а self._accumulation_step останется рассинхронизирован с реальностью.
        self.flush_gradients()

        items, _, _ = self.buffer.sample(min(sample_size, len(self.buffer)))
        sequences = [item[0] for item in items]
        fisher = {}
        for seq in sequences:
            input_tensor = torch.tensor([seq], dtype=torch.long, device=self.device)
            attention_mask = torch.ones_like(input_tensor)
            outputs = self.model(input_tensor, attention_mask=attention_mask, labels=input_tensor)
            loss = outputs.loss
            loss.backward()
            for name, param in self.model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    if name not in fisher:
                        fisher[name] = torch.zeros_like(param)
                    fisher[name] += (param.grad ** 2).detach().clone()
            self.model.zero_grad()
        for name in fisher:
            fisher[name] /= len(sequences)
        return fisher

    def maybe_consolidate(self) -> Optional[Dict]:
        self._require_trainable()

        if len(self.buffer) < self.config.consolidation_batch_size:
            return None
        if (self.total_examples - self._last_consolidation_at) < self.config.consolidation_every_n_examples:
            return None

        val_ppl_before = self._validate()
        if self.ewc is None:
            self.ewc = EWC(self.model, self.config)
        self.ewc.update_old_params()
        fisher = self._compute_fisher_on_buffer(sample_size=min(50, len(self.buffer)))
        if fisher is not None:
            self.ewc.accumulate_fisher(fisher)

        total_loss = 0.0
        for _ in range(self.config.consolidation_steps):
            items, weights, indices = self.buffer.sample(self.config.consolidation_batch_size)
            if not items:
                break
            sequences = [item[0] for item in items]
            masks = [list(item[1]) if item[1] is not None else None for item in items]
            masks = masks if all(m is not None for m in masks) else None
            loss = self.train_on_batch(sequences, answer_masks=masks, epochs=1)
            total_loss += loss
            errors = [loss] * len(sequences)
            self.buffer.update_priorities(indices, errors)

        avg_loss = total_loss / max(1, self.config.consolidation_steps)

        val_ppl_after = self._validate()
        rolled_back = False
        if val_ppl_before != float("inf") and val_ppl_after > val_ppl_before * self.config.consolidation_max_ppl_regression:
            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    if param.requires_grad and name in self.ewc.old_params:
                        param.copy_(self.ewc.old_params[name])
            rolled_back = True
            logger.warning(
                f"⛔ Консолидация откачена: валидационная перплексия {val_ppl_before:.2f} -> {val_ppl_after:.2f}"
            )
        else:
            self._last_consolidation_at = self.total_examples
            self._consolidation_count += 1
            self.step_count += 1
            self.save(str(self.save_path))
            if val_ppl_after < self._best_val_ppl:
                self._best_val_ppl = val_ppl_after
                self.save(str(self.best_save_path))
                logger.info(f"⭐ Новая лучшая модель сохранена (perplexity={val_ppl_after:.2f})")

            logger.info(
                f"✅ Консолидация применена: loss={avg_loss:.4f}, "
                f"val-perplexity {val_ppl_before:.2f} -> {val_ppl_after:.2f}"
            )
            if (self.config.auto_export_gguf
                    and self._consolidation_count % self.config.export_every_n_consolidations == 0):
                self.export_to_gguf()

        if self.writer:
            self.writer.add_scalar("Consolidation/loss", avg_loss, self.step_count)
            self.writer.add_scalar("Consolidation/val_ppl_before", val_ppl_before, self.step_count)
            self.writer.add_scalar("Consolidation/val_ppl_after", val_ppl_after, self.step_count)
            self.writer.add_scalar("Consolidation/rolled_back", 1 if rolled_back else 0, self.step_count)
            self.writer.add_scalar("Learning/lr", self.scheduler.get_last_lr()[0], self.step_count)

        return {
            "avg_loss": round(avg_loss, 4),
            "val_ppl_before": round(val_ppl_before, 2),
            "val_ppl_after": round(val_ppl_after, 2),
            "rolled_back": rolled_back,
        }

    def export_to_gguf(self) -> Optional[str]:
        """Мост между обучением (HF+LoRA) и быстрым инференсом (GGUF на GPU)."""
        if not self.hf_mode:
            return None
        script = self.config.llama_cpp_convert_script
        if not script or not Path(script).exists():
            logger.warning("Экспорт в GGUF пропущен: llama_cpp_convert_script не указан или не найден")
            return None
        out_path = f"{self.model.adapter_dir}.gguf"
        try:
            subprocess.run(
                ["python", script, self.model.adapter_dir, "--outfile", out_path],
                check=True, timeout=600,
            )
            logger.info(f"📦 LoRA-адаптер экспортирован в GGUF: {out_path}")
            logger.info(
                "   Чтобы использовать его на GPU: model_backend='gguf', "
                f"gguf_lora_path='{out_path}', gguf_n_gpu_layers=-1"
            )
            return out_path
        except Exception as e:
            logger.error(f"Не удалось экспортировать в GGUF: {e}")
            return None

    def save(self, path: str) -> None:
        if not self.hf_mode:
            logger.info("GGUF backend: сохранять нечего.")
            return
        self.model.model.save_pretrained(self.model.adapter_dir)
        checkpoint = {
            "version": self.config.checkpoint_version,
            "model_name": self.config.model_name,
            "lora_adapter_dir": self.model.adapter_dir,
            "saved_at": time.time(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "step_count": self.step_count,
            "buffer": self.buffer.buffer,
            "buffer_priorities": self.buffer.priorities,
            "total_examples": self.total_examples,
            "consolidation_count": self._consolidation_count,
            "best_val_ppl": self._best_val_ppl,
            "fisher": self.ewc.fisher if self.ewc else {},
            "old_params": self.ewc.old_params if self.ewc else {},
        }
        torch.save(checkpoint, path)
        logger.info(f"💾 Состояние сохранено ({self.model.adapter_dir}, {path})")

    def load(self, path: str) -> None:
        if not self.hf_mode:
            raise RuntimeError("load() применим только к HF backend.")
        checkpoint = torch.load(path, map_location=self.device)

        ckpt_model_name = checkpoint.get("model_name")
        if ckpt_model_name is not None and ckpt_model_name != self.config.model_name:
            raise ValueError(
                f"Чекпоинт сохранён для модели '{ckpt_model_name}', а сейчас '{self.config.model_name}'."
            )

        version = checkpoint.get("version", 1)
        if version != self.config.checkpoint_version:
            logger.warning(f"Checkpoint версии {version}, ожидалась {self.config.checkpoint_version}.")

        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.step_count = checkpoint.get("step_count", 0)
        saved_buffer = checkpoint.get("buffer", [])
        saved_priorities = checkpoint.get("buffer_priorities", [])
        self.buffer.buffer = saved_buffer
        self.buffer.priorities = saved_priorities if saved_priorities else [1.0] * len(saved_buffer)
        self.buffer._seen_hashes = {hash(item) for item in saved_buffer}
        self.total_examples = checkpoint.get("total_examples", 0)
        self._consolidation_count = checkpoint.get("consolidation_count", 0)
        self._best_val_ppl = checkpoint.get("best_val_ppl", float("inf"))

        fisher = checkpoint.get("fisher", {})
        old_params = checkpoint.get("old_params", {})
        if fisher and old_params:
            if self.ewc is None:
                self.ewc = EWC(self.model, self.config)
            self.ewc.fisher = fisher
            self.ewc.old_params = old_params
            logger.info("🗂️ Состояние EWC восстановлено.")

        logger.info(f"📂 Чекпоинт загружен из {path} (версия {version})")

    def stats(self) -> str:
        if not self.hf_mode:
            return (
                f"Backend: GGUF (инференс, GPU layers={self.config.gguf_n_gpu_layers}), "
                f"модель: {self.config.gguf_model_path}, "
                f"LoRA: {self.config.gguf_lora_path or 'нет'}"
            )
        lr = self.scheduler.get_last_lr()[0]
        return (
            f"Backend: HF (LoRA r={self.config.lora_r}), Шагов: {self.step_count}, "
            f"Буфер: {len(self.buffer)}, Всего примеров: {self.total_examples}, "
            f"Консолидаций: {self._consolidation_count}, LR: {lr:.2e}, "
            f"Лучшая валидационная перплексия: {self._best_val_ppl:.2f}"
        )


# =============================================================================
#  ГЛАВНЫЙ АССИСТЕНТ (с когнитивным циклом)
# =============================================================================

class DecentralizedAI:
    def __init__(self, config: Config):
        self.config = config
        self.trainer = GPT2OnlineTrainer(config)
        self.web = AdaptiveWebSearch(config)
        self.memory = FactMemory(config.memory_path)
        self.knowledge = WebKnowledgeBase(config.knowledge_path)

        self.episodic_memory = EpisodicMemory(max_size=500)
        self.semantic_memory = SemanticMemory(config) if EMBEDDINGS_AVAILABLE else None
        self.error_memory = ErrorMemory()
        self.self_model = SelfModel()
        self.world_model = WorldModel()
        self.learning_queue = LearningQueue(max_size=200)
        self.benchmark = Benchmark(config)
        self.distillation = DistillationEngine(config)

        self.history = deque(maxlen=6)
        self.turn_count = 0
        self._current_thought = None

    async def _get_response_raw(self, message: str) -> Tuple[str, Dict]:
        """Генерирует ответ без сохранения в историю и без обучения (используется для тестов/бенчмарка)."""
        web_context = ""
        if self.config.auto_search_enabled:
            decision = self.web.should_search(message)
            if decision["need_search"]:
                web_context = await self.web.search(decision.get("query", message))
        persistent_context = self.knowledge.search_context(message)
        messages = self._build_messages(message, web_context, persistent_context)
        response = self.trainer.generate_from_messages(messages, max_new_tokens=150)
        if not self._is_response_relevant(response, message, web_context):
            old_temp = self.config.temperature
            self.config.temperature = 0.2
            response = self.trainer.generate_from_messages(messages, max_new_tokens=150)
            self.config.temperature = old_temp
        return response, {"web_used": bool(web_context)}

    def _build_messages(self, message: str, web_context: str, persistent_context: str) -> List[Dict[str, str]]:
        system_content = self.config.system_prompt
        fact_context = self.memory.as_context()
        if fact_context:
            system_content += "\n\n" + fact_context
        if persistent_context:
            system_content += "\n\n" + persistent_context
        if web_context:
            system_content += f"\n\nАктуальные данные из интернета по текущему вопросу:\n{web_context}"

        messages = [{"role": "system", "content": system_content}]
        recent_history = list(self.history)[-3:]
        for u, a in recent_history:
            messages.append({"role": "user", "content": u})
            messages.append({"role": "assistant", "content": a})
        messages.append({"role": "user", "content": message})
        return messages

    def _is_response_relevant(self, response: str, question: str, web_context: str) -> bool:
        if len(question.split()) < 5:
            return True

        response_words = set(re.findall(r"\w{4,}", response.lower()))
        if not response_words:
            return False
        question_words = set(re.findall(r"\w{4,}", question.lower()))
        if web_context:
            context_words = set(re.findall(r"\w{4,}", web_context.lower()))
        else:
            context_words = set()
        reference_words = question_words | context_words
        if not reference_words:
            return True
        overlap = len(response_words & reference_words)
        ratio = overlap / max(1, len(reference_words))
        if len(response.split()) < self.config.min_answer_words:
            return False
        return ratio >= self.config.relevance_threshold

    async def cognitive_cycle(self, message: str) -> Tuple[str, Dict]:
        self.turn_count += 1
        start_time = time.time()

        self.self_model.set_state("last_input", message)
        logger.info(f"🧠 Восприятие: {message[:60]}...")

        stored_facts = self.memory.extract_regex(message)

        similar_episodes = self.episodic_memory.retrieve_recent(n=3)
        episodic_context = "\n".join([f"Пользователь: {e.user_message}\nАссистент: {e.assistant_response}" for e in similar_episodes])

        semantic_context = ""
        if self.semantic_memory is not None:
            sem_results = self.semantic_memory.search(message, top_k=self.config.semantic_memory_top_k)
            if sem_results:
                semantic_context = "Связанные знания:\n" + "\n".join([f"- {text} (сходство {score:.2f})" for text, score in sem_results])

        similar_errors = self.error_memory.retrieve_similar(message, top_k=2)
        error_context = ""
        if similar_errors:
            error_context = "Похожие ошибки в прошлом:\n" + "\n".join([
                f"- Вопрос: {e['question']}\n  Ответ был: {e['wrong_answer']}\n  Правильно: {e['correct_answer']}"
                for e in similar_errors
            ])

        if stored_facts:
            for fact_key in stored_facts:
                if fact_key.startswith("user_name"):
                    self.world_model.add_entity("user", {"name": self.memory.facts[fact_key]["value"]}, confidence=1.0)
                elif fact_key.startswith("current_project"):
                    self.world_model.add_entity("project", {"name": self.memory.facts[fact_key]["value"]}, confidence=0.9)

        web_context = ""
        if self.config.auto_search_enabled:
            decision = self.web.should_search(message)
            if decision["need_search"]:
                logger.info(f"🔎 Поиск: {decision['reason']}")
                web_context = await self.web.search(decision.get("query", message))
                if web_context:
                    self.knowledge.add(decision.get("query", message), web_context)

        persistent_context = self.knowledge.search_context(message)

        full_context = ""
        if episodic_context:
            full_context += "Недавние диалоги:\n" + episodic_context + "\n"
        if semantic_context:
            full_context += semantic_context + "\n"
        if error_context:
            full_context += error_context + "\n"

        messages = self._build_messages(message, web_context, persistent_context)
        if full_context:
            messages[0]["content"] += "\n\n" + full_context

        response = self.trainer.generate_from_messages(messages, max_new_tokens=150)

        if not self._is_response_relevant(response, message, web_context):
            logger.info("Ответ нерелевантный, перегенерируем с низкой температурой.")
            old_temp = self.config.temperature
            self.config.temperature = 0.2
            response = self.trainer.generate_from_messages(messages, max_new_tokens=150)
            self.config.temperature = old_temp

            if not self._is_response_relevant(response, message, web_context):
                response = "Извините, я не могу найти достоверной информации по вашему вопросу. Попробуйте переформулировать."

        confidence = self._estimate_confidence(response, message, web_context, full_context)

        # 7. Сохранение опыта (всегда, но без обучения и без записи в "знания")
        exp = Experience(
            user_message=message,
            assistant_response=response,
            context=full_context + "\n" + web_context,
            confidence=confidence,
            verified=False,
            important=confidence > 0.7,
            error_signal=0.0,
            source="conversation"
        )
        self.episodic_memory.store(exp)

        # РАНЬШЕ: здесь автоматически писали предложения СОБСТВЕННОГО ответа модели
        # в semantic_memory как "знание", если эвристический confidence > 0.7.
        # confidence считается через пересечение слов с контекстом — это метрика
        # похожести, а не истинности. Итог: непроверенные (возможно, галлюцинированные)
        # утверждения модели попадали в базу "знаний", которую сама же модель потом
        # использует как источник в будущих ответах — самоподтверждающийся цикл.
        # Запись в semantic_memory теперь происходит ТОЛЬКО через verify_last_response()
        # (см. ниже), то есть после явного внешнего подтверждения.

        self.self_model.set_state("last_response", response)
        if confidence < 0.5:
            self.self_model.add_unresolved(message)

        meta = {
            "backend": self.config.model_backend,
            "steps": self.trainer.step_count,
            "web_used": bool(web_context),
            "confidence": round(confidence, 2),
            "buffer_size": len(self.trainer.buffer),
            "facts_stored": stored_facts,
            "cycle_time": round(time.time() - start_time, 2),
        }

        self.history.append((message, response))
        return response, meta

    def _estimate_confidence(self, response: str, question: str, web_context: str, full_context: str) -> float:
        response_words = set(re.findall(r"\w{4,}", response.lower()))
        context_words = set(re.findall(r"\w{4,}", (web_context + " " + full_context).lower()))
        if context_words:
            overlap = len(response_words & context_words) / max(1, len(response_words))
        else:
            overlap = 0.0

        has_source = bool(re.search(r"(источник|ссылка|по данным|согласно)", response.lower()))

        contradictions = 0
        if "не знаю" in response.lower() and response_words:
            contradictions += 1
        if "возможно" in response.lower() or "наверное" in response.lower():
            contradictions += 0.5

        mem_conf = 0.0
        if self.semantic_memory is not None:
            sem_results = self.semantic_memory.search(question, top_k=1)
            if sem_results and sem_results[0][1] > 0.5:
                mem_conf = sem_results[0][1]

        raw = (
            0.35 * min(1.0, overlap) +
            0.15 * (1.0 if has_source else 0.0) +
            0.20 * max(0, 1.0 - contradictions / 2) +
            0.30 * mem_conf
        )
        if len(response.split()) < 3:
            raw *= 0.5
        return max(0.0, min(1.0, raw))

    async def get_response(self, message: str) -> Tuple[str, Dict]:
        return await self.cognitive_cycle(message)

    async def verify_last_response(self) -> bool:
        """
        Помечает последний опыт как верифицированный ЧЕЛОВЕКОМ и только теперь
        добавляет его в очередь обучения и в семантическую память как знание.
        Это единственная точка, где непроверенный текст модели становится
        "подтверждённым" — до этого вызова confidence является лишь эвристикой
        похожести, а не гарантией истинности.
        """
        if not self.episodic_memory.episodes:
            return False
        last = self.episodic_memory.episodes[-1]
        if last.verified:
            return True
        last.verified = True
        priority = last.confidence * 0.5 + (0.5 if last.important else 0.0)
        self.learning_queue.add(last, priority)
        logger.info(f"✅ Опыт верифицирован и добавлен в очередь обучения (приоритет {priority:.2f})")
        if self.semantic_memory is not None and last.confidence > 0.6:
            self.semantic_memory.add(last.assistant_response, metadata={"source": "verified"}, confidence=last.confidence)
        await self._process_learning_queue()
        return True

    async def correct_response(self, question: str, correct_answer: str) -> float:
        last = None
        for exp in reversed(self.episodic_memory.episodes):
            if exp.user_message.lower() == question.lower():
                last = exp
                break
        if last is None:
            last = Experience(user_message=question, assistant_response="", context="", verified=False)
        self.error_memory.store(
            question=question,
            wrong_answer=last.assistant_response or "неизвестно",
            correct_answer=correct_answer,
            cause="пользовательское исправление",
            context=last.context
        )
        last.assistant_response = correct_answer
        last.verified = True
        last.error_signal = 1.0
        self.episodic_memory.store(last)
        self.learning_queue.add(last, priority=1.0)
        loss = await self._process_learning_queue(force=True)
        return loss

    async def distill_from_teacher(self, questions: List[str]) -> Dict:
        """
        Прогоняет список вопросов через модель-учителя (GGUF, отдельно от студента),
        отфильтрованные по качеству ответы кладёт в очередь обучения и в семантическую
        память, затем запускает обучение студента.

        Генерация учителя — блокирующий вызов llama.cpp, поэтому выполняется в
        отдельном потоке (asyncio.to_thread), чтобы не подвесить event loop и веб-поиск/
        другие async-задачи на время дистилляции.
        """
        if not questions:
            return {"accepted": 0, "total": 0, "avg_loss": 0.0}

        if not self.trainer.hf_mode:
            logger.warning(
                "⚠️ Студент сейчас в GGUF-режиме (только инференс) — веса обучаться не будут. "
                "Дистиллированные ответы всё равно попадут в семантическую память как знания, "
                "но для реального обучения переключите студента на model_backend='hf'."
            )

        experiences = await asyncio.to_thread(
            self.distillation.distill_batch, questions, self.config.system_prompt
        )

        for exp in experiences:
            priority = self.config.distillation_queue_priority * exp.confidence
            self.episodic_memory.store(exp)
            if self.semantic_memory is not None and exp.confidence > 0.6:
                self.semantic_memory.add(
                    exp.assistant_response, metadata={"source": "distillation"}, confidence=exp.confidence
                )
            if self.trainer.hf_mode:
                self.learning_queue.add(exp, priority)

        logger.info(
            f"🧑‍🏫 Дистилляция: {len(experiences)}/{len(questions)} ответов учителя прошли "
            f"фильтр качества и добавлены в очередь обучения / семантическую память"
        )

        avg_loss = 0.0
        if self.trainer.hf_mode and experiences:
            avg_loss = await self._process_learning_queue(force=True)

        return {"accepted": len(experiences), "total": len(questions), "avg_loss": avg_loss}

    async def _process_learning_queue(self, force: bool = False) -> float:
        if not self.config.continual_learning_enabled:
            return 0.0
        if not self.trainer.hf_mode:
            # Больше не крашится: GGUF — инференс-режим, обучение здесь невозможно
            # по определению (это не баг, а осознанное разделение train/serve).
            logger.info("ℹ️ Обучение пропущено: активен GGUF backend (только инференс).")
            return 0.0
        if len(self.learning_queue) < self.config.consolidation_batch_size and not force:
            return 0.0

        batch = self.learning_queue.pop_batch(self.config.consolidation_batch_size)
        if not batch:
            return 0.0
        total_loss = 0.0
        for exp in batch:
            loss = self.trainer.learn_from_experience(exp)
            total_loss += loss
        avg_loss = total_loss / len(batch)

        consolidation_info = self.trainer.maybe_consolidate()
        bench_res = await self.benchmark.run(self)
        logger.info(f"📊 Бенчмарк после обучения: точность {bench_res['accuracy']:.2%} ({bench_res['correct']}/{bench_res['total']})")
        return avg_loss

    def shutdown(self) -> None:
        # Сбрасываем незавершённое накопление градиента перед финальным сохранением,
        # иначе последний неполный микробатч обучения молча теряется.
        self.trainer.flush_gradients()
        self.trainer.save(str(self.trainer.final_save_path))
        if self.trainer.writer:
            self.trainer.writer.close()
        logger.info("Состояние сохранено перед выходом.")


# =============================================================================
#  ИНТЕРАКТИВНЫЙ ЗАПУСК
# =============================================================================

async def main():
    # --- Пример 1: обучение LoRA (HF backend) ---
    # config = Config(
    #     model_backend="hf",
    #     model_name="Qwen/Qwen2.5-1.5B-Instruct",
    #     continual_learning_enabled=True,
    #     auto_export_gguf=True,
    #     llama_cpp_convert_script="/path/to/convert_lora_to_gguf.py",
    #     tensorboard_dir="runs/assistant",
    # )

    # --- Пример 2: быстрый инференс на GPU через GGUF (по умолчанию ниже) ---
    config = Config(
        model_backend="gguf",
        gguf_model_path=r"C:\Users\PC\.lmstudio\models\lmstudio-community\Qwen3.5-9B-GGUF\Qwen3.5-9B-Q8_0.gguf",
        gguf_n_gpu_layers=-1,   # весь оффлоад на GPU
        # gguf_model_path берётся из AI_GGUF_MODEL_PATH, либо укажите явно:
        # gguf_model_path="/path/to/model.gguf",
        # gguf_lora_path="/path/to/exported_adapter.gguf",  # если уже обучали LoRA
    )

    configure_cuda_visibility(config.cuda_device)

    ai = DecentralizedAI(config)

    logger.info(f"🚀 Ассистент запущен, backend={config.model_backend}")
    logger.info("Команды:")
    logger.info("  stats, save, exit, gen <текст>, remember ключ=значение, forget ключ")
    logger.info("  verify       – подтвердить последний ответ (добавить в обучение, только hf)")
    logger.info("  correct      – исправить последний ответ (только hf)")
    logger.info("  teach        – явное обучение на паре вопрос-ответ (только hf)")
    logger.info("  bench        – запустить бенчмарк")
    logger.info("  distill      – дистилляция: ввести вопросы вручную (пустая строка — конец)")
    logger.info("  distill_file <путь> – дистилляция: по одному вопросу на строку из файла")
    logger.info("  unload_teacher – выгрузить модель-учителя и освободить VRAM")
    logger.info("")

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
                ai.trainer.save(str(ai.trainer.manual_save_path))
                print("✅ Сохранено.")
                continue

            if low == "bench":
                res = await ai.benchmark.run(ai)
                print(f"Бенчмарк: точность {res['accuracy']:.2%} ({res['correct']}/{res['total']})")
                for d in res["details"][:5]:
                    print(f"  {d['question']} -> {'✅' if d['ok'] else '❌'}")
                continue

            if low == "verify":
                ok = await ai.verify_last_response()
                print("✅ Ответ подтверждён и добавлен в очередь обучения." if ok else "⚠️ Нет опыта для подтверждения.")
                continue

            if low == "correct":
                q = input("  Вопрос: ").strip()
                a = input("  Правильный ответ: ").strip()
                if q and a:
                    loss = await ai.correct_response(q, a)
                    print(f"✅ Исправление сохранено, обучение завершено (loss={loss:.4f})")
                else:
                    print("⚠️ Вопрос и ответ не могут быть пустыми.")
                continue

            if inp.startswith("gen "):
                print("Генерация:", ai.trainer.generate(inp[4:].strip(), max_new_tokens=80))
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

            if low == "unload_teacher":
                ai.distillation.unload_teacher()
                print("✅ Учитель выгружен (если был загружен).")
                continue

            if inp.startswith("distill_file "):
                file_path = Path(inp[len("distill_file "):].strip())
                if not file_path.exists():
                    print(f"⚠️ Файл не найден: {file_path}")
                    continue
                questions = [line.strip() for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                if not questions:
                    print("⚠️ В файле нет вопросов.")
                    continue
                print(f"🧑‍🏫 Запускаю дистилляцию для {len(questions)} вопросов...")
                result = await ai.distill_from_teacher(questions)
                print(
                    f"✅ Дистилляция завершена: принято {result['accepted']}/{result['total']}, "
                    f"avg_loss={result['avg_loss']:.4f}"
                )
                continue

            if low == "distill":
                print("  Вводите вопросы по одному, пустая строка — завершить ввод:")
                questions = []
                while True:
                    q = input("    вопрос> ").strip()
                    if not q:
                        break
                    questions.append(q)
                if not questions:
                    print("⚠️ Не введено ни одного вопроса.")
                    continue
                result = await ai.distill_from_teacher(questions)
                print(
                    f"✅ Дистилляция завершена: принято {result['accepted']}/{result['total']}, "
                    f"avg_loss={result['avg_loss']:.4f}"
                )
                continue

            if low == "teach":
                if config.model_backend != "hf":
                    print("⚠️ Обучение недоступно для GGUF backend. Переключитесь на model_backend='hf'.")
                    continue
                q = input("  Вопрос: ").strip()
                a = input("  Правильный ответ: ").strip()
                if q and a:
                    exp = Experience(user_message=q, assistant_response=a, context="", verified=True, confidence=1.0)
                    ai.learning_queue.add(exp, priority=1.0)
                    loss = await ai._process_learning_queue(force=True)
                    print(f"✅ Модель обучена на подтверждённом примере (loss={loss:.4f})")
                continue

            resp, meta = await ai.get_response(inp)
            print("Ответ:", resp)
            print("Мета:", meta)

    except KeyboardInterrupt:
        ai.shutdown()
        logger.info("Завершение по Ctrl+C.")


if __name__ == "__main__":
    try:
        import numpy as np
    except ImportError:
        raise ImportError("Установите numpy для работы приоритетного буфера: pip install numpy")
    asyncio.run(main())