import numpy as np
import random
import logging
from collections import defaultdict
from dataclasses import dataclass

# ============================================================
# НАСТРОЙКИ ЭКСПЕРИМЕНТА
# ============================================================

MAX_CURVES = 300
STEPS = 100
DISTANCE_EPS = 1e-5
X_MIN = 0.0
X_MAX = 20.0
GRID_POINTS = 20000

# Для воспроизводимости
random.seed(42)

# Параметры выбора пар
EXPLORATION_RATE = 0.3          # вероятность случайного выбора
WEIGHTED_SELECTION = True       # использовать веса для выбора второй кривой

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s"
)
log = logging.getLogger(__name__)


# ============================================================
# ТРАЕКТОРИЯ
# ============================================================

class Trajectory:
    counter = 0

    def __init__(self, amplitude, frequency, phase, velocity, name=""):
        self.amplitude = amplitude
        self.frequency = frequency
        self.phase = phase
        self.velocity = velocity

        if name:
            self.name = name
        else:
            Trajectory.counter += 1
            self.name = f"T{Trajectory.counter}"

    def value(self, x):
        return self.amplitude * np.sin(self.frequency * x + self.phase)

    def slope(self, x):
        return self.amplitude * self.frequency * np.cos(self.frequency * x + self.phase)

    def state(self):
        return np.array([self.amplitude, self.frequency, self.phase, self.velocity], dtype=float)

    def __str__(self):
        return (f"{self.name}: A={self.amplitude:.6f}, F={self.frequency:.6f}, "
                f"P={self.phase:.6f}, V={self.velocity:.6f}")


# ============================================================
# ПОИСК ВСЕХ ПЕРЕСЕЧЕНИЙ
# ============================================================

def find_all_intersections(curve_a, curve_b):
    x = np.linspace(X_MIN, X_MAX, GRID_POINTS)
    difference = curve_a.value(x) - curve_b.value(x)

    intersections = []

    for i in range(len(x) - 1):
        x1, x2 = x[i], x[i + 1]
        y1, y2 = difference[i], difference[i + 1]

        if y1 * y2 < 0:
            inter_x = x1 + (-y1 / (y2 - y1)) * (x2 - x1)

            if (not intersections) or (abs(inter_x - intersections[-1]["x"]) > 1e-4):
                y = curve_a.value(inter_x)
                slope_a = curve_a.slope(inter_x)
                slope_b = curve_b.slope(inter_x)

                intersections.append({
                    "x": inter_x,
                    "y": y,
                    "slope_a": slope_a,
                    "slope_b": slope_b,
                    "error": abs(curve_a.value(inter_x) - curve_b.value(inter_x))
                })

    # Учёт касаний (упрощённо)
    for i in range(len(x)):
        if abs(difference[i]) < 1e-6:
            if (not intersections) or (abs(x[i] - intersections[-1]["x"]) > 1e-4):
                y = curve_a.value(x[i])
                slope_a = curve_a.slope(x[i])
                slope_b = curve_b.slope(x[i])
                if abs(slope_a - slope_b) < 1e-6:
                    intersections.append({
                        "x": x[i],
                        "y": y,
                        "slope_a": slope_a,
                        "slope_b": slope_b,
                        "error": 0.0
                    })

    return intersections


# ============================================================
# СОЗДАНИЕ НОВОЙ ТРАЕКТОРИИ
# ============================================================

def create_child(curve_a, curve_b, intersection):
    state_a = curve_a.state()
    state_b = curve_b.state()
    average_state = (state_a + state_b) / 2.0

    x = intersection["x"]
    y = intersection["y"]
    slope_difference = abs(intersection["slope_a"] - intersection["slope_b"])
    interaction_strength = np.tanh(slope_difference)

    position_effect = np.array([
        x * 0.05,
        interaction_strength * 0.1,
        y * 0.05,
        interaction_strength * 0.02
    ])

    new_state = average_state + position_effect
    new_state[0] = max(0.01, new_state[0])
    new_state[1] = max(0.01, new_state[1])

    return Trajectory(new_state[0], new_state[1], new_state[2], new_state[3])


# ============================================================
# ПРОВЕРКА ДУБЛИКАТА
# ============================================================

def find_existing_curve(new_curve, curves):
    new_state = new_curve.state()
    for curve in curves:
        distance = np.linalg.norm(new_state - curve.state())
        if distance < DISTANCE_EPS:
            return True, curve, distance
    return False, None, None


# ============================================================
# ВЗАИМОДЕЙСТВИЕ (возвращает пересечения и детей)
# ============================================================

def interact_all_intersections(curve_a, curve_b):
    intersections = find_all_intersections(curve_a, curve_b)
    children = [create_child(curve_a, curve_b, inter) for inter in intersections]
    return intersections, children


# ============================================================
# ГЛОБАЛЬНАЯ ПАМЯТЬ ВЗАИМОДЕЙСТВИЙ
# ============================================================

# Словарь: (имя_А, имя_В) -> количество взаимодействий
interaction_count = defaultdict(int)

# Словарь для хранения подробной информации о каждом взаимодействии
# (можно расширить)
interaction_history = []


def record_interaction(parent_a, parent_b, child, intersection):
    """Записать факт взаимодействия в память."""
    key = tuple(sorted([parent_a.name, parent_b.name]))
    interaction_count[key] += 1
    interaction_history.append({
        "parent_a": parent_a.name,
        "parent_b": parent_b.name,
        "child": child.name,
        "x": intersection["x"],
        "y": intersection["y"],
        "strength": np.tanh(abs(intersection["slope_a"] - intersection["slope_b"]))
    })


# ============================================================
# ВЫБОР ПАРЫ ДЛЯ ВЗАИМОДЕЙСТВИЯ (с памятью)
# ============================================================

def select_pair(curves):
    """
    Выбирает пару кривых для взаимодействия.
    С вероятностью EXPLORATION_RATE выбирает случайно, иначе взвешенно.
    """
    if len(curves) < 2:
        return None, None

    # Случайный выбор (exploration)
    if random.random() < EXPLORATION_RATE:
        return random.sample(curves, 2)

    # Взвешенный выбор на основе истории взаимодействий
    # Сначала выбираем первую кривую случайно (или по частоте участия)
    # Для простоты выберем первую случайно, затем вторую взвешенно.
    a = random.choice(curves)

    # Собираем веса для второй кривой: количество взаимодействий с a
    weights = []
    candidates = [c for c in curves if c.name != a.name]
    for c in candidates:
        key = tuple(sorted([a.name, c.name]))
        w = interaction_count.get(key, 0) + 1e-6  # маленькая добавка, чтобы не было нулей
        weights.append(w)

    # Нормализуем и выбираем
    total = sum(weights)
    probs = [w / total for w in weights]
    b = np.random.choice(candidates, p=probs)
    return a, b


# ============================================================
# ИНИЦИАЛИЗАЦИЯ
# ============================================================

A = Trajectory(1.0, 1.0, 0.0, 0.1, "A")
B = Trajectory(1.5, 1.5, 1.0, 0.2, "B")
C = Trajectory(0.8, 0.7, 2.0, 0.3, "C")
D = Trajectory(1.2, 1.2, 3.0, 0.15, "D")

all_curves = [A, B, C, D]

# ============================================================
# СТАТИСТИКА
# ============================================================

total_interactions = 0
total_intersections = 0
total_new_states = 0
total_duplicates = 0


# ============================================================
# ГЛАВНЫЙ ЦИКЛ
# ============================================================

for step in range(STEPS):
    log.info("")
    log.info("#" * 70)
    log.info(f"ШАГ ЭВОЛЮЦИИ {step + 1}")
    log.info("#" * 70)
    log.info(f"Количество траекторий: {len(all_curves)}")

    if len(all_curves) >= MAX_CURVES:
        log.info("ДОСТИГНУТ ЛИМИТ ТРАЕКТОРИЙ")
        break

    # Выбираем пару с учётом памяти
    curve_a, curve_b = select_pair(all_curves)
    if curve_a is None or curve_b is None:
        log.info("НЕДОСТАТОЧНО КРИВЫХ ДЛЯ ВЗАИМОДЕЙСТВИЯ")
        break

    log.info(f"ВЫБРАНО ВЗАИМОДЕЙСТВИЕ: {curve_a.name} × {curve_b.name}")

    intersections, children = interact_all_intersections(curve_a, curve_b)
    total_interactions += 1
    total_intersections += len(intersections)
    log.info(f"НАЙДЕНО ПЕРЕСЕЧЕНИЙ: {len(intersections)}")

    for idx, child in enumerate(children):
        inter = intersections[idx]
        log.info("")
        log.info(f"ПЕРЕСЕЧЕНИЕ #{idx + 1}: X={inter['x']:.6f}, Y={inter['y']:.6f}")
        log.info(f"НОВАЯ ТРАЕКТОРИЯ: {child}")

        # Запоминаем взаимодействие
        record_interaction(curve_a, curve_b, child, inter)

        exists, existing, dist = find_existing_curve(child, all_curves)
        if exists:
            total_duplicates += 1
            log.info(f"СОСТОЯНИЕ УЖЕ СУЩЕСТВУЕТ (ближайшая: {existing.name}, расстояние: {dist:.2e})")
        else:
            all_curves.append(child)
            total_new_states += 1
            log.info(f"НОВОЕ УНИКАЛЬНОЕ СОСТОЯНИЕ, всего траекторий: {len(all_curves)}")

        if len(all_curves) >= MAX_CURVES:
            log.info("ДОСТИГНУТ MAX_CURVES")
            break

    if len(all_curves) >= MAX_CURVES:
        break


# ============================================================
# ФИНАЛЬНАЯ СИСТЕМА
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ФИНАЛЬНАЯ СИСТЕМА")
log.info("#" * 70)
log.info(f"Количество траекторий: {len(all_curves)}")
for curve in all_curves:
    log.info(str(curve))


# ============================================================
# СТАТИСТИКА
# ============================================================

log.info("")
log.info("#" * 70)
log.info("СТАТИСТИКА ЭВОЛЮЦИИ")
log.info("#" * 70)
log.info(f"Всего взаимодействий: {total_interactions}")
log.info(f"Всего найдено пересечений: {total_intersections}")
log.info(f"Новых уникальных состояний: {total_new_states}")
log.info(f"Повторных состояний: {total_duplicates}")

# Дополнительная статистика по взаимодействиям
if interaction_history:
    avg_strength = np.mean([rec["strength"] for rec in interaction_history])
    log.info(f"Средняя сила взаимодействий: {avg_strength:.4f}")
    log.info(f"Уникальных пар (связей): {len(interaction_count)}")


# ============================================================
# ВЫВОД
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ВЫВОД")
log.info("#" * 70)
if len(all_curves) >= MAX_CURVES:
    log.info("СИСТЕМА ПРОДОЛЖАЕТ ПОРОЖДАТЬ НОВЫЕ СОСТОЯНИЯ")
    log.info("ДОСТИГНУТ ЛИМИТ MAX_CURVES")
    log.info("Это означает, что за данный эксперимент система не продемонстрировала насыщение")
else:
    log.info("СИСТЕМА НЕ ДОСТИГЛА ЛИМИТА")
    log.info("Нужно увеличить количество шагов и повторить эксперимент")

# Вывод топ-5 самых активных связей (пар)
if interaction_count:
    sorted_pairs = sorted(interaction_count.items(), key=lambda x: x[1], reverse=True)
    log.info("")
    log.info("ТОП-5 САМЫХ АКТИВНЫХ СВЯЗЕЙ (ПАР):")
    for (a, b), count in sorted_pairs[:5]:
        log.info(f"  {a} — {b}: {count} взаимодействий")