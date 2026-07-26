#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cli.py
======
v2: применены правки по итогам ревью:
  - ПРАВКА #6: --n_nodes (количество узлов) и --pop_dim (ширина
    пространства центров) — теперь РАЗНЫЕ параметры, а не один на двоих.
  - ПРАВКА #2/#3: --tokenizer_name и --sentence_model вынесены в CLI,
    дефолты заменены на русскоязычные/мультиязычные модели.
  - ПРАВКА #5: увеличены дефолты hidden_dim / num_decoder_layers /
    max_ans_len / train_steps_per_turn.
  - Новый --memory_len — число "слотов" памяти между population-слоем
    и декодером (см. model.py, ПРАВКА #1).
"""

import argparse


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--teacher_model', type=str, default='qwen2.5-1.5b-instruct-q4_k_m.gguf',
                         help='Путь к GGUF-модели учителя (llama-cpp). Если файла нет — обучение '
                              'идёт на ваших собственных репликах / данных без учителя.')
    parser.add_argument('--save_dir', type=str, default='./checkpoints/dialog_learner',
                         help='Папка для чекпоинта, replay buffer и конфига (общая для train.py и chat.py).')

    # --------------------------------------------------------
    # Токенизатор ответа и энкодер вопроса.
    # ВАЖНО: реально используются только при ПЕРВОМ запуске (когда ещё
    # нет config.json) — при возобновлении runtime.py читает эти имена
    # из уже сохранённого config.json, чтобы не сломать совместимость
    # словаря/эмбеддингов с уже обученными весами.
    # --------------------------------------------------------
    parser.add_argument('--tokenizer_name', type=str, default='ai-forever/rugpt3small_based_on_gpt2',
                         help='HF-токенизатор для ответа. Дефолт — русскоязычный (byte-level BPE от '
                              'GPT-2 режет кириллицу очень мелко, см. README).')
    parser.add_argument('--sentence_model', type=str, default='paraphrase-multilingual-MiniLM-L12-v2',
                         help='sentence-transformers энкодер вопроса. Дефолт — мультиязычный '
                              '(all-MiniLM-L6-v2 обучен преимущественно на английском).')

    # архитектура (используется только при первом запуске — см. выше)
    parser.add_argument('--n_nodes', type=int, default=128, help='Начальное число узлов population-слоя')
    parser.add_argument('--pop_dim', type=int, default=128,
                         help='Ширина пространства центров (независимо от числа узлов)')
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--num_decoder_layers', type=int, default=6)
    parser.add_argument('--num_heads', type=int, default=8)
    parser.add_argument('--max_ans_len', type=int, default=96)
    parser.add_argument('--memory_len', type=int, default=4,
                         help='Число "слотов" памяти между population-слоем и декодером')

    # обучение
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--replay_size', type=int, default=500)
    parser.add_argument('--train_steps_per_turn', type=int, default=3)
    parser.add_argument('--save_every', type=int, default=10, help='Сохранять чекпоинт каждые N шагов')

    # разогрев
    parser.add_argument('--warmup_pairs', type=int, default=200,
                         help='Сколько QA-пар собрать у учителя перед стартом')
    parser.add_argument('--warmup_steps', type=int, default=2000,
                         help='Сколько градиентных шагов сделать на этих парах')
    parser.add_argument('--skip_warmup', action='store_true', help='Пропустить разогрев')

    # динамический population-слой
    parser.add_argument('--max_nodes', type=int, default=512, help='Верхний предел числа узлов')
    parser.add_argument('--min_nodes', type=int, default=32, help='Нижний предел (прунинг не опустится ниже)')
    parser.add_argument('--novelty_threshold', type=float, default=0.15,
                         help='Ниже этого отклика вход считается "новым" -> рождается узел')
    parser.add_argument('--competitive_lr', type=float, default=0.02, help='Скорость SOM-подтягивания центров')
    parser.add_argument('--prune_every', type=int, default=200, help='Проверять прунинг раз в N шагов')
    parser.add_argument('--prune_usage_threshold', type=float, default=0.02,
                         help='Узлы с usage ниже этого порога удаляются при прунинге')
    parser.add_argument('--disable_dynamic', action='store_true',
                         help='Отключить рост/прунинг — обычный фиксированный population-слой')
    return parser