#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_dataset.py (версия для LM Studio)
======================================

Генерация синтетических пар (вопрос, ответ) ЛОКАЛЬНОЙ моделью, запущенной
в LM Studio, вместо облачного Claude API. LM Studio поднимает сервер с
OpenAI-совместимым API (обычно http://localhost:1234/v1), поэтому здесь
используется обычный HTTP POST на /chat/completions — никакой API-ключ
реально не проверяется, никаких данных никуда наружу не уходит.

Идея та же, что и в облачной версии: вы даёте список тем, модель на
каждую тему придумывает N пар вопрос-ответ в формате, который сразу
понимает train.py --dataset.

Как включить сервер в LM Studio:
    1. Загрузите и запустите нужную модель во вкладке Chat (проверьте,
       что она отвечает).
    2. Перейдите во вкладку Developer (значок </>) слева.
    3. Включите "Start Server" — по умолчанию слушает
       http://localhost:1234/v1
    4. Имя модели для --model — то, что показано в LM Studio в списке
       загруженных моделей (или оставьте "local-model" — многие сборки
       LM Studio принимают любое имя и используют текущую загруженную).

Установка:
    pip install requests

Использование:
    python gen_dataset.py --topics "погода,кулинария,python,психология" \\
                           --pairs_per_topic 15 --out data/generated.jsonl \\
                           --model "qwen2.5-7b-instruct"

    # или список тем из файла (по одной теме на строку)
    python gen_dataset.py --topics_file data/topics.txt --pairs_per_topic 20 \\
                           --out data/generated.jsonl

    # если LM Studio запущен не на localhost:1234
    python gen_dataset.py --base_url http://192.168.1.50:1234/v1 --topics "спорт" ...

Результат дописывается (append) в JSONL-файл, совместимый с
train.py --dataset. Можно запускать несколько раз с разными темами,
накапливая датасет постепенно.
"""

import argparse
import json
import os
import re
import sys
import time

import requests

SYSTEM_PROMPT = (
    "Ты помогаешь собрать обучающий датасет для маленькой диалоговой модели, "
    "которая учится с нуля (без предобученных языковых знаний). "
    "Генерируй короткие, простые, самодостаточные пары вопрос-ответ на русском "
    "языке по заданной теме. Ответ должен быть короче 20 слов, без сложных "
    "конструкций, без ссылок на предыдущий контекст. "
    "Отвечай СТРОГО в виде JSON-массива без какого-либо текста до или после, "
    "без markdown-разметки и без ```json. Формат каждого элемента: "
    '{"question": "...", "answer": "..."}'
)


def extract_json_array(text: str) -> str:
    """Локальные модели часто добавляют пояснения до/после JSON, даже если их
    просили этого не делать. Вырезаем первый '[' и последний ']' — обычно
    этого достаточно, чтобы достать валидный массив из "болтливого" ответа."""
    text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start = text.find('[')
    end = text.rfind(']')
    if start != -1 and end != -1 and end > start:
        return text[start:end + 1]
    return text


def generate_pairs(base_url: str, api_key: str, model: str, topic: str, n_pairs: int,
                    temperature: float, timeout: int) -> list:
    user_prompt = (
        f"Тема: {topic}\n"
        f"Сгенерируй ровно {n_pairs} разных, не повторяющихся пар вопрос-ответ по этой теме."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": 2000,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    resp = requests.post(f"{base_url.rstrip('/')}/chat/completions",
                          headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    text = data["choices"][0]["message"]["content"].strip()

    cleaned = extract_json_array(text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        print(f"  [пропущено] не удалось распарсить ответ для темы '{topic}':\n{text[:300]}",
              file=sys.stderr)
        return []

    pairs = []
    for item in parsed:
        q, a = item.get("question"), item.get("answer")
        if q and a:
            pairs.append({"question": q.strip(), "answer": a.strip()})
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Генерация обучающих пар локальной моделью через LM Studio")
    parser.add_argument('--topics', type=str, default=None,
                         help='Список тем через запятую, например "погода,кулинария,python"')
    parser.add_argument('--topics_file', type=str, default=None,
                         help='Файл со списком тем, по одной на строку (альтернатива --topics)')
    parser.add_argument('--pairs_per_topic', type=int, default=15)
    parser.add_argument('--out', type=str, default='data/generated.jsonl')
    parser.add_argument('--base_url', type=str, default='http://localhost:1234/v1',
                         help='Адрес сервера LM Studio (Developer -> Start Server)')
    parser.add_argument('--model', type=str, default='local-model',
                         help='Имя модели, как показано в LM Studio (или "local-model" — '
                              'многие сборки игнорируют это поле и берут текущую загруженную)')
    parser.add_argument('--api_key', type=str, default='lm-studio',
                         help='LM Studio не проверяет ключ по-настоящему, значение не важно')
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--timeout', type=int, default=120, help='Таймаут запроса в секундах')
    parser.add_argument('--retries', type=int, default=2,
                         help='Сколько раз повторить тему, если ответ не распарсился')
    args = parser.parse_args()

    if not args.topics and not args.topics_file:
        parser.error("Нужно указать --topics или --topics_file")

    topics = []
    if args.topics:
        topics.extend([t.strip() for t in args.topics.split(',') if t.strip()])
    if args.topics_file:
        with open(args.topics_file, 'r', encoding='utf-8') as f:
            topics.extend([line.strip() for line in f if line.strip()])

    # быстрая проверка, что сервер вообще поднят, прежде чем начинать
    try:
        requests.get(f"{args.base_url.rstrip('/')}/models", timeout=5)
    except requests.exceptions.RequestException as e:
        print(f"Не удалось достучаться до LM Studio по адресу {args.base_url}: {e}\n"
              f"Проверьте, что во вкладке Developer включён 'Start Server'.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    total = 0
    with open(args.out, 'a', encoding='utf-8') as f:
        for topic in topics:
            print(f"Тема '{topic}': генерирую {args.pairs_per_topic} пар...")
            pairs = []
            for attempt in range(1, args.retries + 2):
                try:
                    pairs = generate_pairs(args.base_url, args.api_key, args.model, topic,
                                            args.pairs_per_topic, args.temperature, args.timeout)
                except requests.exceptions.RequestException as e:
                    print(f"  Ошибка запроса к LM Studio: {e}", file=sys.stderr)
                if pairs:
                    break
                if attempt <= args.retries:
                    print(f"  повтор попытки {attempt}/{args.retries}...")
                    time.sleep(1)

            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
            f.flush()
            total += len(pairs)
            print(f"  добавлено {len(pairs)} пар (всего {total})")

    print(f"\nГотово. {total} пар дописано в {args.out}")
    print(f"Теперь можно обучить модель: python train.py --skip_warmup --dataset {args.out}")


if __name__ == "__main__":
    main()