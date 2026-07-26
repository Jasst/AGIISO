import numpy as np
import random
import logging
import csv

from collections import defaultdict
from dataclasses import dataclass


# ============================================================
# НАСТРОЙКИ
# ============================================================

MAX_CURVES = 300
STEPS = 100

DISTANCE_EPS = 1e-5

X_MIN = 0.0
X_MAX = 20.0
GRID_POINTS = 20000

# Вероятность исследовать новые связи
EXPLORATION_RATE = 0.30

# Минимальная сила взаимодействия
MIN_INTERACTION_STRENGTH = 0.0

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
# ТРАЕКТОРИЯ = ДИНАМИЧЕСКИЙ УЗЕЛ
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

        # Статистика узла
        self.interaction_count = 0
        self.birth_step = 0

        if name:

            self.name = name

        else:

            Trajectory.counter += 1
            self.name = f"T{Trajectory.counter}"

    # --------------------------------------------------------

    def value(self, x):

        return (
            self.amplitude *
            np.sin(
                self.frequency * x +
                self.phase
            )
        )

    # --------------------------------------------------------

    def slope(self, x):

        return (
            self.amplitude *
            self.frequency *
            np.cos(
                self.frequency * x +
                self.phase
            )
        )

    # --------------------------------------------------------

    def state(self):

        return np.array(
            [
                self.amplitude,
                self.frequency,
                self.phase,
                self.velocity
            ],
            dtype=float
        )

    # --------------------------------------------------------

    def __str__(self):

        return (
            f"{self.name}: "
            f"A={self.amplitude:.6f}, "
            f"F={self.frequency:.6f}, "
            f"P={self.phase:.6f}, "
            f"V={self.velocity:.6f}"
        )


# ============================================================
# ПАМЯТЬ СИСТЕМЫ
# ============================================================

@dataclass
class InteractionRecord:

    parent_a: str
    parent_b: str
    child: str

    x: float
    y: float

    slope_a: float
    slope_b: float

    strength: float
    novelty: float

    step: int


# ============================================================
# ГЛОБАЛЬНАЯ ПАМЯТЬ
# ============================================================

interaction_count = defaultdict(int)

interaction_history = []

node_activity = defaultdict(int)

state_history = []


# ============================================================
# ПОИСК ВСЕХ ПЕРЕСЕЧЕНИЙ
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
        curve_a.value(x)
        -
        curve_b.value(x)
    )

    intersections = []

    # --------------------------------------------------------
    # ПОИСК СМЕНЫ ЗНАКА
    # --------------------------------------------------------

    for i in range(
        len(x) - 1
    ):

        x1 = x[i]
        x2 = x[i + 1]

        y1 = difference[i]
        y2 = difference[i + 1]

        if y1 * y2 < 0:

            intersection_x = (

                x1
                +
                (
                    -y1 /
                    (y2 - y1)
                )
                *
                (x2 - x1)

            )

            # Защита от дублей
            if (

                not intersections

                or

                abs(
                    intersection_x
                    -
                    intersections[-1]["x"]
                )
                >
                1e-4

            ):

                y = curve_a.value(
                    intersection_x
                )

                slope_a = curve_a.slope(
                    intersection_x
                )

                slope_b = curve_b.slope(
                    intersection_x
                )

                error = abs(

                    curve_a.value(
                        intersection_x
                    )

                    -

                    curve_b.value(
                        intersection_x
                    )

                )

                intersections.append(

                    {

                        "x":
                        intersection_x,

                        "y":
                        y,

                        "slope_a":
                        slope_a,

                        "slope_b":
                        slope_b,

                        "error":
                        error

                    }

                )

    return intersections


# ============================================================
# ФОРМУЛА ВЗАИМОДЕЙСТВИЯ
# ============================================================

def interaction_formula(

    curve_a,
    curve_b,
    intersection

):

    state_a = curve_a.state()
    state_b = curve_b.state()

    # --------------------------------------------------------
    # 1. СОСТОЯНИЕ РОДИТЕЛЕЙ
    # --------------------------------------------------------

    average_state = (

        state_a
        +
        state_b

    ) / 2.0

    # --------------------------------------------------------
    # 2. ГЕОМЕТРИЯ ПЕРЕСЕЧЕНИЯ
    # --------------------------------------------------------

    x = intersection["x"]
    y = intersection["y"]

    slope_a = intersection["slope_a"]
    slope_b = intersection["slope_b"]

    # --------------------------------------------------------
    # 3. СИЛА ВЗАИМОДЕЙСТВИЯ
    # --------------------------------------------------------

    slope_difference = abs(

        slope_a
        -
        slope_b

    )

    interaction_strength = np.tanh(
        slope_difference
    )

    # --------------------------------------------------------
    # 4. ДИНАМИЧЕСКОЕ ВЛИЯНИЕ
    # --------------------------------------------------------

    position_effect = np.array(

        [

            # Амплитуда
            x * 0.05,

            # Частота
            interaction_strength * 0.1,

            # Фаза
            y * 0.05,

            # Скорость
            interaction_strength * 0.02

        ],

        dtype=float

    )

    # --------------------------------------------------------
    # 5. НОВОЕ СОСТОЯНИЕ
    # --------------------------------------------------------

    new_state = (

        average_state
        +
        position_effect

    )

    # --------------------------------------------------------
    # ОГРАНИЧЕНИЯ
    # --------------------------------------------------------

    new_state[0] = max(

        0.01,
        new_state[0]

    )

    new_state[1] = max(

        0.01,
        new_state[1]

    )

    return new_state


# ============================================================
# НОВАЯ ТРАЕКТОРИЯ
# ============================================================

def create_child(

    curve_a,
    curve_b,
    intersection,
    step

):

    new_state = interaction_formula(

        curve_a,
        curve_b,
        intersection

    )

    child = Trajectory(

        amplitude=new_state[0],

        frequency=new_state[1],

        phase=new_state[2],

        velocity=new_state[3]

    )

    child.birth_step = step

    return child


# ============================================================
# РАССТОЯНИЕ МЕЖДУ СОСТОЯНИЯМИ
# ============================================================

def state_distance(

    curve_a,
    curve_b

):

    return np.linalg.norm(

        curve_a.state()
        -
        curve_b.state()

    )


# ============================================================
# ПОИСК ДУБЛИКАТА
# ============================================================

def find_existing_curve(

    new_curve,
    curves

):

    closest_curve = None
    closest_distance = float("inf")

    for curve in curves:

        distance = state_distance(

            new_curve,
            curve

        )

        if distance < closest_distance:

            closest_distance = distance
            closest_curve = curve

    if closest_distance < DISTANCE_EPS:

        return (

            True,
            closest_curve,
            closest_distance

        )

    return (

        False,
        closest_curve,
        closest_distance

    )


# ============================================================
# НОВИЗНА СОСТОЯНИЯ
# ============================================================

def calculate_novelty(

    new_curve,
    curves

):

    if len(curves) == 0:

        return 1.0

    distances = []

    for curve in curves:

        distances.append(

            state_distance(

                new_curve,
                curve

            )

        )

    nearest_distance = min(
        distances
    )

    # Нормализованная новизна
    novelty = np.tanh(
        nearest_distance
    )

    return novelty


# ============================================================
# ЗАПИСЬ В ПАМЯТЬ
# ============================================================

def record_interaction(

    parent_a,
    parent_b,
    child,
    intersection,
    novelty,
    step

):

    key = tuple(

        sorted(

            [

                parent_a.name,
                parent_b.name

            ]

        )

    )

    # Частота связи
    interaction_count[key] += 1

    # Активность узлов
    node_activity[
        parent_a.name
    ] += 1

    node_activity[
        parent_b.name
    ] += 1

    # Сила
    strength = np.tanh(

        abs(

            intersection["slope_a"]
            -
            intersection["slope_b"]

        )

    )

    # История
    interaction_history.append(

        InteractionRecord(

            parent_a=parent_a.name,

            parent_b=parent_b.name,

            child=child.name,

            x=intersection["x"],

            y=intersection["y"],

            slope_a=intersection["slope_a"],

            slope_b=intersection["slope_b"],

            strength=strength,

            novelty=novelty,

            step=step

        )

    )


# ============================================================
# ВЫБОР ПАРЫ
# ============================================================

def select_pair(

    curves

):

    if len(curves) < 2:

        return None, None

    # --------------------------------------------------------
    # EXPLORATION
    # --------------------------------------------------------

    if random.random() < EXPLORATION_RATE:

        return random.sample(

            curves,
            2

        )

    # --------------------------------------------------------
    # EXPLOITATION
    # --------------------------------------------------------

    # Выбираем активный узел
    # Но не всегда самый активный
    # чтобы избежать зацикливания

    activity_values = np.array(

        [

            node_activity[
                curve.name
            ]

            +
            1.0

            for curve in curves

        ],

        dtype=float

    )

    # Слабая вероятность выбора
    # пропорционально активности

    probabilities = (

        activity_values
        /
        activity_values.sum()

    )

    curve_a = np.random.choice(

        curves,
        p=probabilities

    )

    candidates = [

        curve

        for curve in curves

        if curve.name
        !=
        curve_a.name

    ]

    # --------------------------------------------------------
    # ВТОРОЙ УЗЕЛ
    # --------------------------------------------------------

    weights = []

    for curve in candidates:

        key = tuple(

            sorted(

                [

                    curve_a.name,
                    curve.name

                ]

            )

        )

        previous_count = (

            interaction_count.get(

                key,
                0

            )

        )

        # ВАЖНО:
        #
        # ранее использованные связи
        # получают небольшой вес,
        # но новые связи получают
        # дополнительное преимущество

        weight = (

            1.0
            /
            (1.0 + previous_count)

        )

        weights.append(

            weight

        )

    weights = np.array(

        weights,
        dtype=float

    )

    probabilities = (

        weights
        /
        weights.sum()

    )

    curve_b = np.random.choice(

        candidates,
        p=probabilities

    )

    return curve_a, curve_b


# ============================================================
# ИНИЦИАЛЬНЫЕ УЗЛЫ
# ============================================================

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


all_curves = [

    A,
    B,
    C,
    D

]


# ============================================================
# СТАТИСТИКА
# ============================================================

total_interactions = 0

total_intersections = 0

total_new_states = 0

total_duplicates = 0


# ============================================================
# ЭВОЛЮЦИЯ
# ============================================================

for step in range(

    STEPS

):

    log.info("")

    log.info(

        "#" * 70

    )

    log.info(

        f"ШАГ ЭВОЛЮЦИИ "
        f"{step + 1}"

    )

    log.info(

        f"КОЛИЧЕСТВО УЗЛОВ: "
        f"{len(all_curves)}"

    )

    # --------------------------------------------------------
    # ОГРАНИЧЕНИЕ
    # --------------------------------------------------------

    if len(all_curves) >= MAX_CURVES:

        log.info(

            "ДОСТИГНУТ MAX_CURVES"

        )

        break

    # --------------------------------------------------------
    # ВЫБОР ПАРЫ
    # --------------------------------------------------------

    curve_a, curve_b = select_pair(

        all_curves

    )

    if curve_a is None:

        break

    log.info(

        f"ВЗАИМОДЕЙСТВИЕ: "
        f"{curve_a.name} × "
        f"{curve_b.name}"

    )

    # --------------------------------------------------------
    # ПОИСК ПЕРЕСЕЧЕНИЙ
    # --------------------------------------------------------

    intersections = find_all_intersections(

        curve_a,
        curve_b

    )

    total_interactions += 1

    total_intersections += len(

        intersections

    )

    log.info(

        f"НАЙДЕНО ПЕРЕСЕЧЕНИЙ: "
        f"{len(intersections)}"

    )

    # --------------------------------------------------------
    # КАЖДОЕ ПЕРЕСЕЧЕНИЕ
    # --------------------------------------------------------

    for intersection in intersections:

        # Создаем потомка
        child = create_child(

            curve_a,
            curve_b,
            intersection,
            step

        )

        # Считаем новизну
        novelty = calculate_novelty(

            child,
            all_curves

        )

        # Запоминаем взаимодействие
        record_interaction(

            curve_a,
            curve_b,
            child,
            intersection,
            novelty,
            step

        )

        # Проверяем дубликат
        exists, existing, distance = (

            find_existing_curve(

                child,
                all_curves

            )

        )

        # ----------------------------------------------------
        # ДУБЛИКАТ
        # ----------------------------------------------------

        if exists:

            total_duplicates += 1

            log.info(

                f"ПОВТОРНОЕ СОСТОЯНИЕ: "
                f"{child.name} → "
                f"{existing.name} "
                f"(d={distance:.2e})"

            )

        # ----------------------------------------------------
        # НОВОЕ СОСТОЯНИЕ
        # ----------------------------------------------------

        else:

            all_curves.append(

                child

            )

            state_history.append(

                child.state()

            )

            total_new_states += 1

            log.info(

                f"НОВОЕ СОСТОЯНИЕ: "
                f"{child}"

            )

            log.info(

                f"НОВИЗНА: "
                f"{novelty:.6f}"

            )

        # ----------------------------------------------------
        # ОГРАНИЧЕНИЕ
        # ----------------------------------------------------

        if len(all_curves) >= MAX_CURVES:

            break

    if len(all_curves) >= MAX_CURVES:

        break


# ============================================================
# ФИНАЛЬНАЯ СИСТЕМА
# ============================================================

log.info("")

log.info(

    "#" * 70

)

log.info(

    "ФИНАЛЬНАЯ СИСТЕМА"

)

log.info(

    "#" * 70

)

log.info(

    f"ИТОГОВОЕ КОЛИЧЕСТВО УЗЛОВ: "
    f"{len(all_curves)}"

)


# ============================================================
# СТАТИСТИКА
# ============================================================

log.info("")

log.info(

    "#" * 70

)

log.info(

    "СТАТИСТИКА ЭВОЛЮЦИИ"

)

log.info(

    "#" * 70

)

log.info(

    f"Всего взаимодействий: "
    f"{total_interactions}"

)

log.info(

    f"Всего пересечений: "
    f"{total_intersections}"

)

log.info(

    f"Новых состояний: "
    f"{total_new_states}"

)

log.info(

    f"Повторных состояний: "
    f"{total_duplicates}"

)


# ============================================================
# СРЕДНЯЯ СИЛА
# ============================================================

if interaction_history:

    strengths = [

        record.strength

        for record
        in interaction_history

    ]

    novelties = [

        record.novelty

        for record
        in interaction_history

    ]

    average_strength = np.mean(

        strengths

    )

    average_novelty = np.mean(

        novelties

    )

    log.info(

        f"Средняя сила взаимодействий: "
        f"{average_strength:.4f}"

    )

    log.info(

        f"Средняя новизна: "
        f"{average_novelty:.4f}"

    )

    log.info(

        f"Уникальных связей: "
        f"{len(interaction_count)}"

    )


# ============================================================
# САМЫЕ АКТИВНЫЕ УЗЛЫ
# ============================================================

log.info("")

log.info(

    "ТОП-10 САМЫХ АКТИВНЫХ УЗЛОВ"

)

sorted_nodes = sorted(

    node_activity.items(),

    key=lambda x: x[1],

    reverse=True

)

for name, count in sorted_nodes[:10]:

    log.info(

        f"{name}: "
        f"{count} взаимодействий"

    )


# ============================================================
# САМЫЕ АКТИВНЫЕ СВЯЗИ
# ============================================================

log.info("")

log.info(

    "ТОП-10 САМЫХ АКТИВНЫХ СВЯЗЕЙ"

)

sorted_pairs = sorted(

    interaction_count.items(),

    key=lambda x: x[1],

    reverse=True

)

for pair, count in sorted_pairs[:10]:

    log.info(

        f"{pair[0]} — "
        f"{pair[1]}: "
        f"{count} взаимодействий"

    )


# ============================================================
# ФИНАЛЬНЫЙ ВЫВОД
# ============================================================

log.info("")

log.info(

    "#" * 70

)

log.info(

    "ВЫВОД"

)

log.info(

    "#" * 70

)

if len(all_curves) >= MAX_CURVES:

    log.info(

        "СИСТЕМА ПРОДОЛЖАЕТ ПОРОЖДАТЬ НОВЫЕ СОСТОЯНИЯ"

    )

    log.info(

        "ДОСТИГНУТ ЛИМИТ MAX_CURVES"

    )

else:

    log.info(

        "СИСТЕМА НЕ ДОСТИГЛА ЛИМИТА"

    )


# ============================================================
# СОХРАНЕНИЕ ИСТОРИИ
# ============================================================

with open(

    "evolution_log.csv",

    "w",

    newline="",

    encoding="utf-8"

) as file:

    writer = csv.writer(file)

    writer.writerow(

        [

            "parent_a",
            "parent_b",
            "child",
            "x",
            "y",
            "slope_a",
            "slope_b",
            "strength",
            "novelty",
            "step"

        ]

    )

    for record in interaction_history:

        writer.writerow(

            [

                record.parent_a,

                record.parent_b,

                record.child,

                record.x,

                record.y,

                record.slope_a,

                record.slope_b,

                record.strength,

                record.novelty,

                record.step

            ]

        )


log.info("")

log.info(

    "ИСТОРИЯ СОХРАНЕНА: "
    "evolution_log.csv"

)

log.info("")

log.info(

    "ЭКСПЕРИМЕНТ ЗАВЕРШЕН"

)