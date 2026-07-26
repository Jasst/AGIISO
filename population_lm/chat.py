#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
chat.py
=======

Интерактивный чат с моделью, которая продолжает учиться прямо во время
разговора (как в исходном dialog_learner.py / PopulationLMA.py):

  1. Модель сразу отвечает тем, что уже умеет.
  2. Целевой ("правильный") ответ берётся у локального учителя
     (--teacher_model), а если его нет — вы вводите его вручную.
  3. Пара (ваша реплика -> целевой ответ) сразу используется для
     градиентного шага (+ рост/прунинг узлов population-слоя, если
     не передан --disable_dynamic).
  4. Чекпоинт сохраняется каждые --save_every шагов и по команде /save,
     так что модель продолжает и учиться, и расти между запусками.

Команды в чате:
    /exit или /quit — сохранить и выйти
    /save           — сохранить чекпоинт прямо сейчас, не выходя

Запуск:
    python chat.py --teacher_model ./models/qwen2.5-1.5b-instruct-q4_k_m.gguf
    # или без учителя (ответы для обучения вводите вручную):
    python chat.py --skip_warmup
"""

from cli import build_parser
from runtime import DialogLearner


def main():
    parser = build_parser("Диалог с PopulationLM с обучением на лету")
    args = parser.parse_args()

    learner = DialogLearner(args)
    learner.warmup()

    print("=" * 70)
    print("Диалог с обучением на лету. Команды: /exit — выйти и сохранить, /save — сохранить сейчас")
    print("=" * 70)
    try:
        while True:
            user_text = input("\nВы: ").strip()
            if not user_text:
                continue
            if user_text in ('/exit', '/quit'):
                learner.save_checkpoint()
                print("Сохранено. Пока!")
                break
            if user_text == '/save':
                learner.save_checkpoint()
                continue

            # 1. Ответ модели тем, что она уже умеет
            reply = learner.generate(user_text)
            print(f"Модель: {reply}")

            # 2. Целевой ответ для обучения: сначала учитель, иначе — вручную
            target = learner.teacher_answer(user_text)
            if target is None:
                print("(учитель недоступен — введите, что модель ДОЛЖНА была ответить, "
                      "или просто Enter, чтобы пропустить обучение на этом шаге)")
                manual = input("Правильный ответ: ").strip()
                target = manual if manual else None

            # 3. Обучающий шаг(и)
            if target:
                learner.add_pair(user_text, target)
                loss = None
                for _ in range(args.train_steps_per_turn):
                    loss = learner.train_step()
                if loss is not None:
                    print(f"[обучение] шаг {learner.global_step}, loss={loss:.4f}, "
                          f"буфер={len(learner.replay)}, узлов={learner.model.population.n_nodes}")
                if args.save_every > 0 and learner.global_step % args.save_every == 0:
                    learner.save_checkpoint()
    except KeyboardInterrupt:
        print("\nПрервано — сохраняю...")
        learner.save_checkpoint()


if __name__ == "__main__":
    main()
