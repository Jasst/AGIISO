import numpy as np
import random
import logging
from collections import defaultdict
from dataclasses import dataclass

# ============================================================
# ДИНАМИЧЕСКАЯ НЕЙРОННАЯ СИСТЕМА
# ТЕСТ: ВЛИЯЕТ ЛИ ОПЫТ НА БУДУЩУЮ ДИНАМИКУ?
# ============================================================

# ============================================================
# НАСТРОЙКИ
# ============================================================

MAX_CURVES = 300

# Сколько взаимодействий в одной фазе
COLD_STEPS = 40
EXPERIENCE_STEPS = 150
TEST_STEPS = 40

# Геометрия
X_MIN = 0.0
X_MAX = 20.0
GRID_POINTS = 5000

# Порог уникальности состояния
DISTANCE_EPS = 1e-5

# Сила влияния памяти
MEMORY_ALPHA = 0.20

# Скорость забывания
MEMORY_DECAY = 0.995

# Развитие новых связей
EXPLORATION_RATE = 0.30

# Для воспроизводимости
random.seed(42)
np.random.seed(42)

# ============================================================
# ЛОГИРОВАНИЕ
# ============================================================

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
        self.amplitude = float(amplitude)
        self.frequency = float(frequency)
        self.phase = float(phase)
        self.velocity = float(velocity)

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
        return (f"{self.name}: "
                f"A={self.amplitude:.6f}, "
                f"F={self.frequency:.6f}, "
                f"P={self.phase:.6f}, "
                f"V={self.velocity:.6f}")

# ============================================================
# ПАМЯТЬ
# ============================================================

class DynamicMemory:
    def __init__(self):
        # Сколько раз пара взаимодействовала
        self.pair_count = defaultdict(float)
        # Средняя сила взаимодействия пары
        self.pair_strength = defaultdict(float)
        # Средняя геометрия взаимодействия
        self.pair_x = defaultdict(float)
        self.pair_y = defaultdict(float)
        # Общее количество событий
        self.total_events = 0

    def make_key(self, a, b):
        return tuple(sorted([a.name, b.name]))

    def remember(self, a, b, intersection):
        key = self.make_key(a, b)
        strength = np.tanh(abs(intersection["slope_a"] - intersection["slope_b"]))

        old_count = self.pair_count[key]

        # Обновляем количество взаимодействий
        self.pair_count[key] += 1.0

        # Экспоненциальное среднее
        if old_count == 0:
            self.pair_strength[key] = strength
            self.pair_x[key] = intersection["x"]
            self.pair_y[key] = intersection["y"]
        else:
            self.pair_strength[key] = 0.9 * self.pair_strength[key] + 0.1 * strength
            self.pair_x[key] = 0.9 * self.pair_x[key] + 0.1 * intersection["x"]
            self.pair_y[key] = 0.9 * self.pair_y[key] + 0.1 * intersection["y"]

        self.total_events += 1

    def get_memory(self, a, b):
        key = self.make_key(a, b)
        count = self.pair_count.get(key, 0.0)
        strength = self.pair_strength.get(key, 0.0)
        remembered_x = self.pair_x.get(key, 0.0)
        remembered_y = self.pair_y.get(key, 0.0)
        return {
            "count": count,
            "strength": strength,
            "x": remembered_x,
            "y": remembered_y
        }

    def memory_vector(self, a, b):
        memory = self.get_memory(a, b)
        count = memory["count"]
        strength = memory["strength"]
        x = memory["x"]
        y = memory["y"]

        # Нормализация опыта
        experience = np.tanh(count / 5.0)

        # Вектор памяти
        return np.array([
            experience * 0.50,
            strength * 0.25,
            np.tanh(y) * 0.20,
            experience * 0.10
        ])

    def has_experience(self, a, b):
        key = self.make_key(a, b)
        return self.pair_count.get(key, 0.0) > 0

    def decay(self):
        for key in list(self.pair_count.keys()):
            self.pair_count[key] *= MEMORY_DECAY

# ============================================================
# ПОИСК ПЕРЕСЕЧЕНИЙ
# ============================================================

def find_all_intersections(curve_a, curve_b):
    x = np.linspace(X_MIN, X_MAX, GRID_POINTS)
    difference = curve_a.value(x) - curve_b.value(x)

    intersections = []

    for i in range(len(x) - 1):
        x1 = x[i]
        x2 = x[i + 1]
        y1 = difference[i]
        y2 = difference[i + 1]

        # Смена знака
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

    return intersections

# ============================================================
# СОЗДАНИЕ НОВОГО СОСТОЯНИЯ
# ============================================================

def create_child(curve_a, curve_b, intersection, memory=None, use_memory=True):
    state_a = curve_a.state()
    state_b = curve_b.state()

    # БАЗОВОЕ ВЗАИМОДЕЙСТВИЕ
    average_state = (state_a + state_b) / 2.0

    # ГЕОМЕТРИЯ
    x = intersection["x"]
    y = intersection["y"]
    slope_difference = abs(intersection["slope_a"] - intersection["slope_b"])
    interaction_strength = np.tanh(slope_difference)

    geometry_effect = np.array([
        x * 0.05,
        interaction_strength * 0.10,
        y * 0.05,
        interaction_strength * 0.02
    ])

    # ПАМЯТЬ
    if use_memory and memory is not None:
        memory_effect = memory.memory_vector(curve_a, curve_b)
    else:
        memory_effect = np.zeros(4)

    # ФИНАЛЬНАЯ ФОРМУЛА
    # S_new = (S_A + S_B)/2 + geometry + alpha * memory
    new_state = average_state + geometry_effect + MEMORY_ALPHA * memory_effect

    # Ограничения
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
            return True
    return False

# ============================================================
# ВЫБОР ПАРЫ
# ============================================================

def select_pair(curves, memory):
    if len(curves) < 2:
        return None, None

    # ИССЛЕДОВАНИЕ
    if random.random() < EXPLORATION_RATE:
        return random.sample(curves, 2)

    # Выбираем первую кривую
    a = random.choice(curves)
    candidates = [c for c in curves if c.name != a.name]

    weights = []
    for c in candidates:
        key = memory.make_key(a, c)
        count = memory.pair_count.get(key, 0.0)
        weight = 1.0 + count
        weights.append(weight)

    weights = np.array(weights, dtype=float)
    weights /= weights.sum()
    b = np.random.choice(candidates, p=weights)
    return a, b

# ============================================================
# ОДНО ВЗАИМОДЕЙСТВИЕ
# ============================================================

def interact(a, b, memory, curves, use_memory=True):
    intersections = find_all_intersections(a, b)
    new_curves = []

    for intersection in intersections:
        # Сначала создаём ребёнка
        child = create_child(a, b, intersection, memory, use_memory)

        # Потом записываем опыт
        # Ребёнок должен зависеть от ПРЕДЫДУЩЕЙ памяти,
        # а не от памяти, которую мы только что создали
        memory.remember(a, b, intersection)

        if not find_existing_curve(child, curves):
            new_curves.append(child)

    return new_curves

# ============================================================
# ЗАПУСК ФАЗЫ
# ============================================================

def run_phase(curves, memory, steps, use_memory=True):
    created = 0
    interactions = 0
    remembered = 0

    for step in range(steps):
        if len(curves) >= MAX_CURVES:
            break

        a, b = select_pair(curves, memory)
        if a is None:
            break

        had_experience = memory.has_experience(a, b)

        children = interact(a, b, memory, curves, use_memory)
        interactions += 1
        if had_experience:
            remembered += 1

        for child in children:
            curves.append(child)
            created += 1
            if len(curves) >= MAX_CURVES:
                break

    return {
        "created": created,
        "interactions": interactions,
        "remembered": remembered
    }

# ============================================================
# СОЗДАНИЕ НАЧАЛЬНОЙ СИСТЕМЫ
# ============================================================

def create_initial_system():
    A = Trajectory(1.0, 1.0, 0.0, 0.1, "A")
    B = Trajectory(1.5, 1.5, 1.0, 0.2, "B")
    C = Trajectory(0.8, 0.7, 2.0, 0.3, "C")
    D = Trajectory(1.2, 1.2, 3.0, 0.15, "D")
    return [A, B, C, D]

# ============================================================
# ТЕСТ 1: ХОЛОДНЫЙ ЗАПУСК
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ТЕСТ 1: ХОЛОДНЫЙ ЗАПУСК")
log.info("#" * 70)

cold_curves = create_initial_system()
cold_memory = DynamicMemory()
cold_result = run_phase(cold_curves, cold_memory, COLD_STEPS, use_memory=True)

log.info(f"Узлов: {len(cold_curves)}")
log.info(f"Взаимодействий: {cold_result['interactions']}")
log.info(f"Новых состояний: {cold_result['created']}")
log.info(f"Запомненных взаимодействий: {cold_memory.total_events}")

# ============================================================
# ТЕСТ 2: ПРОДОЛЖЕНИЕ ПОСЛЕ ОПЫТА
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ТЕСТ 2: ПРОДОЛЖЕНИЕ ПОСЛЕ ОПЫТА")
log.info("#" * 70)

before = len(cold_curves)
experienced_result = run_phase(cold_curves, cold_memory, EXPERIENCE_STEPS, use_memory=True)
after = len(cold_curves)

log.info(f"Узлов до опыта: {before}")
log.info(f"Узлов после опыта: {after}")
log.info(f"Новых состояний: {experienced_result['created']}")
log.info(f"Взаимодействий с известными парами: {experienced_result['remembered']}")

# ============================================================
# ТЕСТ 3: ПРЯМОЕ СРАВНЕНИЕ
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ТЕСТ 3: ОДИНАКОВЫЙ ВХОД")
log.info("#" * 70)

A1 = Trajectory(1.0, 1.0, 0.0, 0.1, "A")
B1 = Trajectory(1.5, 1.5, 1.0, 0.2, "B")

# Новая память
empty_memory = DynamicMemory()
# Память с опытом
experienced_memory = DynamicMemory()

# Создаём искусственный опыт
for i in range(20):
    fake_intersection = {
        "x": 5.0,
        "y": 0.5,
        "slope_a": 1.5,
        "slope_b": -1.0
    }
    experienced_memory.remember(A1, B1, fake_intersection)

# Находим реальное пересечение
intersections = find_all_intersections(A1, B1)

if intersections:
    intersection = intersections[0]

    # Без опыта
    child_without_memory = create_child(A1, B1, intersection, empty_memory, use_memory=True)
    # С опытом
    child_with_memory = create_child(A1, B1, intersection, experienced_memory, use_memory=True)

    state_without = child_without_memory.state()
    state_with = child_with_memory.state()
    difference = np.linalg.norm(state_with - state_without)

    log.info("")
    log.info("СОСТОЯНИЕ БЕЗ ОПЫТА:")
    log.info(str(child_without_memory))
    log.info("")
    log.info("СОСТОЯНИЕ С ОПЫТОМ:")
    log.info(str(child_with_memory))
    log.info("")
    log.info(f"РАЗНИЦА: {difference:.12f}")

    if difference > 0:
        log.info("")
        log.info("ПАМЯТЬ РЕАЛЬНО ИЗМЕНЯЕТ НОВОЕ СОСТОЯНИЕ")
    else:
        log.info("")
        log.info("ОШИБКА: ПАМЯТЬ НЕ ВЛИЯЕТ НА СОСТОЯНИЕ")

# ============================================================
# ТЕСТ 4: РАЗВИТИЕ ОДНОЙ СВЯЗИ
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ТЕСТ 4: РАЗВИТИЕ ОДНОЙ СВЯЗИ")
log.info("#" * 70)

memory = DynamicMemory()
A = Trajectory(1.0, 1.0, 0.0, 0.1, "A")
B = Trajectory(1.5, 1.5, 1.0, 0.2, "B")
intersections = find_all_intersections(A, B)

if intersections:
    intersection = intersections[0]
    log.info("")
    log.info("ЭВОЛЮЦИЯ СОСТОЯНИЯ ПРИ ПОВТОРНЫХ ВЗАИМОДЕЙСТВИЯХ:")

    for i in range(10):
        child = create_child(A, B, intersection, memory, use_memory=True)
        key = memory.make_key(A, B)
        count = memory.pair_count.get(key, 0)
        log.info(f"Шаг {i + 1}: опыт={count:.1f} | {child}")
        memory.remember(A, B, intersection)

# ============================================================
# ТЕСТ 5: НОВЫЕ НЕИЗВЕСТНЫЕ УЗЛЫ
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ТЕСТ 5: НОВЫЕ НЕИЗВЕСТНЫЕ УЗЛЫ")
log.info("#" * 70)

new_A = Trajectory(2.5, 0.9, 1.7, 0.4, "NEW_A")
new_B = Trajectory(0.6, 1.8, 2.4, 0.2, "NEW_B")
new_intersections = find_all_intersections(new_A, new_B)
log.info(f"Найдено пересечений: {len(new_intersections)}")

if new_intersections:
    new_child = create_child(new_A, new_B, new_intersections[0], cold_memory, use_memory=True)
    log.info("Новое взаимодействие:")
    log.info(str(new_child))

# ============================================================
# ТЕСТ 6: СТАТИСТИКА СИСТЕМЫ
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ТЕСТ 6: СТАТИСТИКА СИСТЕМЫ")
log.info("#" * 70)

states = np.array([curve.state() for curve in cold_curves])
names = ["Амплитуда", "Частота", "Фаза", "Скорость"]

for i, name in enumerate(names):
    values = states[:, i]
    log.info("")
    log.info(name)
    log.info(f"min = {values.min():.6f}")
    log.info(f"max = {values.max():.6f}")
    log.info(f"mean = {values.mean():.6f}")
    log.info(f"std = {values.std():.6f}")

# ============================================================
# ФИНАЛЬНЫЙ ВЫВОД
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ФИНАЛЬНЫЙ ВЫВОД")
log.info("#" * 70)

log.info(f"Количество узлов: {len(cold_curves)}")
log.info(f"Количество записей памяти: {cold_memory.total_events}")
log.info(f"Количество уникальных связей: {len(cold_memory.pair_count)}")

log.info("")
log.info("КЛЮЧЕВОЙ ТЕСТ:")
log.info("Если разница между состоянием без опыта и состоянием с опытом больше нуля — память влияет на динамику.")

log.info("")
log.info("ФОРМУЛА СИСТЕМЫ:")
log.info("S_new = (S_A + S_B) / 2 + Geometry + alpha * Memory")

log.info("")
log.info("Это уже не просто генератор случайных новых узлов.")
log.info("Это динамическая система, где история взаимодействий может изменять будущие состояния.")