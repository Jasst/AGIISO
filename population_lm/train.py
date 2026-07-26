#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train.py
========

Обучение модели ОФЛАЙН (без интерактивного чата):

  1. Разогрев (warmup) — как и раньше: если указан --teacher_model и файл
     существует, учитель отвечает на пул затравочных вопросов, модель
     делает --warmup_steps градиентных шагов на этих парах.
  2. (опционально) Дообучение на вашем собственном датасете пар
     вопрос/ответ из JSONL-файла (--dataset), например переписки,
     FAQ, размеченные диалоги и т.п.

Чекпоинт (веса + оптимизатор + состояние динамической сети + replay buffer)
сохраняется в --save_dir и продолжает использоваться в chat.py — это
ОДИН И ТОТ ЖЕ формат, так что можно чередовать: сначала train.py для
оффлайн-обучения, потом chat.py для живого общения (которое само тоже
продолжает дообучать модель), и снова train.py при необходимости.

Формат --dataset (JSONL, по одной паре в строке):
    {"question": "Привет", "answer": "Привет! Чем могу помочь?"}
    {"question": "Как тебя зовут?", "answer": "Меня зовут Стьюдент."}

Примеры запуска:
    # только разогрев через учителя
    python train.py --teacher_model ./models/qwen2.5-1.5b-instruct-q4_k_m.gguf

    # разогрев + дообучение на своём датасете, 5 эпох
    python train.py --teacher_model ./models/qwen2.5-1.5b-instruct-q4_k_m.gguf \\
                     --dataset ./data/my_dialogs.jsonl --epochs 5

    # без учителя, сразу на своём датасете
    python train.py --skip_warmup --dataset ./data/my_dialogs.jsonl --epochs 10
"""

import json
import logging

from cli import build_parser
from runtime import DialogLearner

logger = logging.getLogger(__name__)


def load_dataset(path: str):
    pairs = []
    with open(path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Ошибка парсинга JSONL в строке {line_num} файла {path}: {e}") from e
            q, a = row.get('question'), row.get('answer')
            if not q or not a:
                raise ValueError(f"Строка {line_num} файла {path} должна содержать поля "
                                  f"'question' и 'answer': {row}")
            pairs.append((q, a))
    if not pairs:
        raise ValueError(f"Датасет {path} пуст.")
    return pairs


def main():
    parser = build_parser("Офлайн-обучение PopulationLM: разогрев учителем + дообучение на датасете")
    parser.add_argument('--dataset', type=str, default=None,
                         help='JSONL-файл с парами {"question": ..., "answer": ...} для дообучения')
    parser.add_argument('--epochs', type=int, default=1, help='Сколько раз пройти по датасету')
    parser.add_argument('--steps_per_pair', type=int, default=1,
                         help='Сколько градиентных шагов делать в среднем на каждую пару за эпоху')
    args = parser.parse_args()

    learner = DialogLearner(args)
    learner.warmup()

    if args.dataset:
        pairs = load_dataset(args.dataset)
        learner.train_on_dataset(pairs, epochs=args.epochs, steps_per_pair=args.steps_per_pair)

    logger.info("Готово. Чекпоинт сохранён в %s — запустите chat.py, чтобы поговорить с моделью.",
                args.save_dir)


if __name__ == "__main__":
    main()
