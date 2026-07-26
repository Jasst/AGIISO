import numpy as np
import random
import logging
from collections import defaultdict
from dataclasses import dataclass
import copy

# ============================================================
# НАСТРОЙКИ
# ============================================================

MAX_CURVES = 1000

TRAINING_STEPS = 100
TEST_STEPS = 30

DISTANCE_EPS = 1e-5

X_MIN = 0.0
X_MAX = 20.0
GRID_POINTS = 5000

EXPLORATION_RATE = 0.3

random.seed(42)
np.random.seed(42)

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

    def __init__(
        self,
        amplitude,
        frequency,
        phase,
        velocity,
        name=""
    ):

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

        return (
            self.amplitude *
            np.sin(
                self.frequency * x +
                self.phase
            )
        )

    def slope(self, x):

        return (
            self.amplitude *
            self.frequency *
            np.cos(
                self.frequency * x +
                self.phase
            )
        )

    def state(self):

        return np.array([
            self.amplitude,
            self.frequency,
            self.phase,
            self.velocity
        ])

    def copy(self):

        return Trajectory(
            self.amplitude,
            self.frequency,
            self.phase,
            self.velocity
        )

    def __str__(self):

        return (
            f"{self.name}: "
            f"A={self.amplitude:.6f}, "
            f"F={self.frequency:.6f}, "
            f"P={self.phase:.6f}, "
            f"V={self.velocity:.6f}"
        )


# ============================================================
# ДИНАМИЧЕСКАЯ ПАМЯТЬ
# ============================================================

class DynamicMemory:

    def __init__(self):

        # Память взаимодействий
        self.interaction_count = defaultdict(int)

        # Память силы взаимодействий
        self.strength_memory = defaultdict(list)

        # История
        self.history = []

    def key(self, a, b):

        return tuple(sorted([
            a.name,
            b.name
        ]))

    def record(
        self,
        a,
        b,
        intersection,
        strength
    ):

        key = self.key(a, b)

        self.interaction_count[key] += 1

        self.strength_memory[key].append(
            strength
        )

        self.history.append({

            "a": a.name,
            "b": b.name,

            "x": intersection["x"],
            "y": intersection["y"],

            "strength": strength

        })

    def get_frequency(self, a, b):

        key = self.key(a, b)

        return self.interaction_count.get(
            key,
            0
        )

    def get_average_strength(self, a, b):

        key = self.key(a, b)

        values = self.strength_memory.get(
            key,
            []
        )

        if not values:

            return 0.0

        return float(
            np.mean(values)
        )


# ============================================================
# ПОИСК ПЕРЕСЕЧЕНИЙ
# ============================================================

def find_all_intersections(
    curve_a,
    curve_b
):

    x = np.linspace(
        X_MIN,
        X_MAX,
        GRID_POINTS
    )

    difference = (
        curve_a.value(x) -
        curve_b.value(x)
    )

    intersections = []

    for i in range(
        len(x) - 1
    ):

        x1 = x[i]
        x2 = x[i + 1]

        y1 = difference[i]
        y2 = difference[i + 1]

        if y1 * y2 < 0:

            inter_x = (
                x1 +
                (-y1 / (y2 - y1)) *
                (x2 - x1)
            )

            if (

                not intersections

                or

                abs(
                    inter_x -
                    intersections[-1]["x"]
                ) > 1e-4

            ):

                y = curve_a.value(
                    inter_x
                )

                slope_a = curve_a.slope(
                    inter_x
                )

                slope_b = curve_b.slope(
                    inter_x
                )

                intersections.append({

                    "x": inter_x,
                    "y": y,

                    "slope_a": slope_a,
                    "slope_b": slope_b,

                    "error": abs(
                        curve_a.value(
                            inter_x
                        )
                        -
                        curve_b.value(
                            inter_x
                        )
                    )

                })

    return intersections


# ============================================================
# СОЗДАНИЕ НОВОГО СОСТОЯНИЯ
# ============================================================

def create_child(
    curve_a,
    curve_b,
    intersection,
    memory=None
):

    state_a = curve_a.state()
    state_b = curve_b.state()

    average_state = (
        state_a +
        state_b
    ) / 2.0

    x = intersection["x"]
    y = intersection["y"]

    slope_difference = abs(

        intersection["slope_a"] -
        intersection["slope_b"]

    )

    interaction_strength = np.tanh(
        slope_difference
    )

    # ========================================================
    # БАЗОВОЕ ВЗАИМОДЕЙСТВИЕ
    # ========================================================

    position_effect = np.array([

        x * 0.05,

        interaction_strength * 0.1,

        y * 0.05,

        interaction_strength * 0.02

    ])

    # ========================================================
    # ВЛИЯНИЕ ОПЫТА
    # ========================================================

    memory_effect = np.zeros(4)

    if memory is not None:

        frequency = memory.get_frequency(
            curve_a,
            curve_b
        )

        average_strength = (
            memory.get_average_strength(
                curve_a,
                curve_b
            )
        )

        # Чем чаще встречалась пара,
        # тем сильнее изменяется реакция

        experience = np.tanh(
            frequency * 0.1
        )

        memory_effect = np.array([

            experience * 0.5,

            experience * 0.2,

            average_strength * 0.1,

            experience * 0.05

        ])

    # ========================================================
    # ФИНАЛЬНОЕ СОСТОЯНИЕ
    # ========================================================

    new_state = (

        average_state +

        position_effect +

        memory_effect

    )

    # Ограничения

    new_state[0] = max(
        0.01,
        new_state[0]
    )

    new_state[1] = max(
        0.01,
        new_state[1]
    )

    return Trajectory(

        new_state[0],
        new_state[1],
        new_state[2],
        new_state[3]

    )


# ============================================================
# ПРОВЕРКА ДУБЛИКАТОВ
# ============================================================

def find_existing_curve(
    new_curve,
    curves
):

    new_state = new_curve.state()

    for curve in curves:

        distance = np.linalg.norm(

            new_state -
            curve.state()

        )

        if distance < DISTANCE_EPS:

            return True

    return False


# ============================================================
# ВЫБОР ПАРЫ
# ============================================================

def select_pair(
    curves,
    memory
):

    if len(curves) < 2:

        return None, None

    # ========================================================
    # EXPLORATION
    # ========================================================

    if random.random() < EXPLORATION_RATE:

        return random.sample(
            curves,
            2
        )

    # ========================================================
    # ПЕРВАЯ КРИВАЯ
    # ========================================================

    a = random.choice(
        curves
    )

    candidates = [

        c for c in curves

        if c.name != a.name

    ]

    # ========================================================
    # ВЫБОР ПО ОПЫТУ
    # ========================================================

    weights = []

    for c in candidates:

        count = memory.get_frequency(
            a,
            c
        )

        # Система предпочитает
        # уже известные связи

        weight = 1.0 + count

        weights.append(
            weight
        )

    weights = np.array(
        weights
    )

    weights = (
        weights /
        weights.sum()
    )

    index = np.random.choice(

        len(candidates),

        p=weights

    )

    b = candidates[index]

    return a, b


# ============================================================
# ОДИН ШАГ
# ============================================================

def interaction_step(
    curves,
    memory
):

    a, b = select_pair(
        curves,
        memory
    )

    if a is None:

        return 0

    intersections = find_all_intersections(
        a,
        b
    )

    new_states = 0

    for intersection in intersections:

        strength = np.tanh(

            abs(

                intersection["slope_a"] -
                intersection["slope_b"]

            )

        )

        # Записываем опыт

        memory.record(

            a,
            b,

            intersection,

            strength

        )

        child = create_child(

            a,
            b,

            intersection,

            memory

        )

        if len(curves) < MAX_CURVES:

            if not find_existing_curve(
                child,
                curves
            ):

                curves.append(
                    child
                )

                new_states += 1

    return new_states


# ============================================================
# СОЗДАНИЕ СИСТЕМЫ
# ============================================================

def create_initial_system():

    A = Trajectory(
        1.0,
        1.0,
        0.0,
        0.1,
        "A"
    )

    B = Trajectory(
        1.5,
        1.5,
        1.0,
        0.2,
        "B"
    )

    C = Trajectory(
        0.8,
        0.7,
        2.0,
        0.3,
        "C"
    )

    D = Trajectory(
        1.2,
        1.2,
        3.0,
        0.15,
        "D"
    )

    return [
        A,
        B,
        C,
        D
    ]


# ============================================================
# ТЕСТ 1
# ХОЛОДНЫЙ ЗАПУСК
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ТЕСТ 1: ХОЛОДНЫЙ ЗАПУСК")
log.info("#" * 70)

cold_curves = create_initial_system()

cold_memory = DynamicMemory()

cold_new_states = 0

for step in range(
    TRAINING_STEPS
):

    if len(cold_curves) >= MAX_CURVES:

        break

    cold_new_states += interaction_step(

        cold_curves,

        cold_memory

    )


log.info(
    f"Узлов после холодного запуска: "
    f"{len(cold_curves)}"
)

log.info(
    f"Память: "
    f"{len(cold_memory.history)} записей"
)


# ============================================================
# ТЕСТ 2
# СИСТЕМА С ОПЫТОМ
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ТЕСТ 2: СИСТЕМА С ОПЫТОМ")
log.info("#" * 70)

experienced_curves = cold_curves

experienced_memory = cold_memory

before_experience = len(
    experienced_curves
)

experienced_new_states = 0

for step in range(
    TEST_STEPS
):

    experienced_new_states += interaction_step(

        experienced_curves,

        experienced_memory

    )


after_experience = len(
    experienced_curves
)

log.info(
    f"Узлов до продолжения: "
    f"{before_experience}"
)

log.info(
    f"Узлов после продолжения: "
    f"{after_experience}"
)

log.info(
    f"Новых состояний: "
    f"{experienced_new_states}"
)


# ============================================================
# ТЕСТ 3
# СРАВНЕНИЕ С НОВОЙ СИСТЕМОЙ
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ТЕСТ 3: НОВАЯ СИСТЕМА ПРОТИВ СИСТЕМЫ С ОПЫТОМ")
log.info("#" * 70)

# Новая система

fresh_curves = create_initial_system()

fresh_memory = DynamicMemory()

# Система с опытом
# используем уже развитую систему

experienced_copy = [

    curve.copy()

    for curve in experienced_curves

]

# ============================================================
# СРАВНИВАЕМ ОДИНАКОВОЕ ВЗАИМОДЕЙСТВИЕ
# ============================================================

# Берём одинаковые начальные A и B

fresh_a = fresh_curves[0]
fresh_b = fresh_curves[1]

experienced_a = experienced_curves[0]
experienced_b = experienced_curves[1]

# Одинаковое пересечение

intersections = find_all_intersections(

    fresh_a,
    fresh_b

)

if intersections:

    intersection = intersections[0]

    # Без опыта

    child_without_memory = create_child(

        fresh_a,
        fresh_b,

        intersection,

        fresh_memory

    )

    # С опытом

    child_with_memory = create_child(

        experienced_a,
        experienced_b,

        intersection,

        experienced_memory

    )

    difference = np.linalg.norm(

        child_without_memory.state()
        -
        child_with_memory.state()

    )

    log.info("")
    log.info("СОСТОЯНИЕ БЕЗ ОПЫТА:")
    log.info(str(
        child_without_memory
    ))

    log.info("")
    log.info("СОСТОЯНИЕ С ОПЫТОМ:")
    log.info(str(
        child_with_memory
    ))

    log.info("")
    log.info(
        f"РАЗНИЦА СОСТОЯНИЙ: "
        f"{difference:.12f}"
    )


# ============================================================
# ТЕСТ 4
# АДАПТИВНОСТЬ
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ТЕСТ 4: АДАПТИВНОСТЬ К НОВОЙ СТРУКТУРЕ")
log.info("#" * 70)

# Создаём новые траектории,
# которых система раньше не видела

new_X = Trajectory(

    2.5,
    0.9,
    0.4,
    0.2,
    "NEW_X"

)

new_Y = Trajectory(

    1.1,
    1.8,
    2.5,
    0.3,
    "NEW_Y"

)

before = len(
    experienced_memory.history
)

new_intersections = find_all_intersections(

    new_X,
    new_Y

)

for intersection in new_intersections:

    child = create_child(

        new_X,
        new_Y,

        intersection,

        experienced_memory

    )

    experienced_memory.record(

        new_X,
        new_Y,

        intersection,

        np.tanh(

            abs(

                intersection["slope_a"] -
                intersection["slope_b"]

            )

        )

    )

after = len(
    experienced_memory.history
)

log.info(
    f"Новых взаимодействий с неизвестными узлами: "
    f"{after - before}"
)


# ============================================================
# ТЕСТ 5
# ПРОВЕРКА СТАБИЛЬНОСТИ
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ТЕСТ 5: СТАБИЛЬНОСТЬ")
log.info("#" * 70)

states = np.array([

    curve.state()

    for curve in experienced_curves

])

names = [

    "Амплитуда",
    "Частота",
    "Фаза",
    "Скорость"

]

for i, name in enumerate(names):

    log.info("")
    log.info(name)

    log.info(
        f"min = "
        f"{states[:, i].min():.6f}"
    )

    log.info(
        f"max = "
        f"{states[:, i].max():.6f}"
    )

    log.info(
        f"mean = "
        f"{states[:, i].mean():.6f}"
    )

    log.info(
        f"std = "
        f"{states[:, i].std():.6f}"
    )


# ============================================================
# ФИНАЛЬНЫЙ ВЫВОД
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ФИНАЛЬНЫЙ ВЫВОД")
log.info("#" * 70)

if difference > 1e-6:

    log.info(
        "ОПЫТ ИЗМЕНЯЕТ ПОВЕДЕНИЕ СИСТЕМЫ"
    )

else:

    log.info(
        "ОПЫТ НЕ ИЗМЕНЯЕТ ПОВЕДЕНИЕ"
    )

if experienced_new_states > 0:

    log.info(
        "СИСТЕМА ПРОДОЛЖАЕТ АДАПТИРОВАТЬСЯ"
    )

else:

    log.info(
        "СИСТЕМА ДОСТИГЛА НАСЫЩЕНИЯ"
    )

if len(experienced_memory.history) > 0:

    log.info(
        "СИСТЕМА СОХРАНЯЕТ ИСТОРИЮ ВЗАИМОДЕЙСТВИЙ"
    )

log.info("")
log.info(
    "ЭКСПЕРИМЕНТ ЗАВЕРШЕН"
)