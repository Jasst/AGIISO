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

EVOLUTION_STEPS = 100

TEST_STEPS = 50

DISTANCE_EPS = 1e-5

X_MIN = 0.0
X_MAX = 20.0

GRID_POINTS = 20000

EXPLORATION_RATE = 0.3

RANDOM_SEED = 42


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
        ], dtype=float)


    def __str__(self):

        return (
            f"{self.name}: "
            f"A={self.amplitude:.6f}, "
            f"F={self.frequency:.6f}, "
            f"P={self.phase:.6f}, "
            f"V={self.velocity:.6f}"
        )


# ============================================================
# ИНТЕРСЕКЦИЯ
# ============================================================

@dataclass
class Intersection:

    x: float

    y: float

    slope_a: float

    slope_b: float

    strength: float


# ============================================================
# ПОИСК ВСЕХ ПЕРЕСЕЧЕНИЙ
# ============================================================

def find_all_intersections(curve_a, curve_b):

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


    for i in range(len(x) - 1):

        x1 = x[i]

        x2 = x[i + 1]

        y1 = difference[i]

        y2 = difference[i + 1]


        if y1 * y2 < 0:

            intersection_x = (
                x1
                +
                (
                    -y1
                    /
                    (y2 - y1)
                )
                *
                (x2 - x1)
            )


            if (

                not intersections

                or

                abs(
                    intersection_x
                    -
                    intersections[-1].x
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


                strength = np.tanh(
                    abs(
                        slope_a
                        -
                        slope_b
                    )
                )


                intersections.append(

                    Intersection(

                        x=intersection_x,

                        y=y,

                        slope_a=slope_a,

                        slope_b=slope_b,

                        strength=strength

                    )

                )


    return intersections


# ============================================================
# ДИНАМИЧЕСКАЯ ПАМЯТЬ
# ============================================================

class DynamicMemory:


    def __init__(self):

        # Сколько раз взаимодействовала пара

        self.pair_count = defaultdict(int)


        # Сколько раз участвовал узел

        self.node_count = defaultdict(int)


        # История

        self.history = []


        # Накопленная сила

        self.total_strength = defaultdict(float)


        # Сколько новых состояний создала пара

        self.generated_states = defaultdict(int)


    # --------------------------------------------------------
    # ЗАПИСЬ ОПЫТА
    # --------------------------------------------------------

    def record(

        self,

        curve_a,

        curve_b,

        child,

        intersection

    ):


        pair = tuple(

            sorted(

                [

                    curve_a.name,

                    curve_b.name

                ]

            )

        )


        self.pair_count[pair] += 1


        self.node_count[
            curve_a.name
        ] += 1


        self.node_count[
            curve_b.name
        ] += 1


        self.total_strength[pair] += (

            intersection.strength

        )


        self.generated_states[pair] += 1


        self.history.append({

            "a": curve_a.name,

            "b": curve_b.name,

            "child": child.name,

            "x": intersection.x,

            "y": intersection.y,

            "strength": intersection.strength

        })


    # --------------------------------------------------------
    # СИЛА ПАМЯТИ ПАРЫ
    # --------------------------------------------------------

    def pair_memory(

        self,

        curve_a,

        curve_b

    ):


        pair = tuple(

            sorted(

                [

                    curve_a.name,

                    curve_b.name

                ]

            )

        )


        return self.pair_count.get(

            pair,

            0

        )


    # --------------------------------------------------------
    # СИЛА ПАМЯТИ УЗЛА
    # --------------------------------------------------------

    def node_memory(

        self,

        curve

    ):


        return self.node_count.get(

            curve.name,

            0

        )


# ============================================================
# СОЗДАНИЕ НОВОГО СОСТОЯНИЯ
# ============================================================

def create_child(

    curve_a,

    curve_b,

    intersection,

    memory_strength=0.0

):


    state_a = curve_a.state()


    state_b = curve_b.state()


    average_state = (

        state_a

        +

        state_b

    ) / 2.0


    x = intersection.x


    y = intersection.y


    strength = intersection.strength


    # ========================================================
    # БАЗОВОЕ ВЗАИМОДЕЙСТВИЕ
    # ========================================================

    position_effect = np.array([

        x * 0.05,

        strength * 0.1,

        y * 0.05,

        strength * 0.02

    ])


    # ========================================================
    # ВЛИЯНИЕ ПАМЯТИ
    # ========================================================

    # Чем чаще пара взаимодействовала,
    # тем сильнее меняется её дальнейшее поведение.

    memory_effect = np.array([

        memory_strength * 0.01,

        memory_strength * 0.005,

        memory_strength * 0.002,

        memory_strength * 0.001

    ])


    new_state = (

        average_state

        +

        position_effect

        +

        memory_effect

    )


    # Защита от некорректных значений

    new_state[0] = max(

        0.01,

        new_state[0]

    )


    new_state[1] = max(

        0.01,

        new_state[1]

    )


    return Trajectory(

        amplitude=new_state[0],

        frequency=new_state[1],

        phase=new_state[2],

        velocity=new_state[3]

    )


# ============================================================
# ПРОВЕРКА ДУБЛИКАТА
# ============================================================

def find_existing_curve(

    new_curve,

    curves

):


    new_state = new_curve.state()


    for curve in curves:

        distance = np.linalg.norm(

            new_state

            -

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
    # EXPLOITATION
    # ========================================================

    a = random.choice(

        curves

    )


    candidates = [

        curve

        for curve in curves

        if curve.name != a.name

    ]


    weights = []


    for curve in candidates:


        previous = memory.pair_memory(

            a,

            curve

        )


        # ВАЖНЫЙ МОМЕНТ
        #
        # Чем больше история пары,
        # тем выше вероятность её повторного выбора.

        weight = (

            1.0

            +

            previous

        )


        weights.append(

            weight

        )


    weights = np.array(

        weights,

        dtype=float

    )


    weights /= weights.sum()


    b = np.random.choice(

        candidates,

        p=weights

    )


    return a, b


# ============================================================
# СОЗДАНИЕ НАЧАЛЬНОЙ СИСТЕМЫ
# ============================================================

def create_initial_system():

    return [

        Trajectory(

            1.0,

            1.0,

            0.0,

            0.1,

            "A"

        ),

        Trajectory(

            1.5,

            1.5,

            1.0,

            0.2,

            "B"

        ),

        Trajectory(

            0.8,

            0.7,

            2.0,

            0.3,

            "C"

        ),

        Trajectory(

            1.2,

            1.2,

            3.0,

            0.15,

            "D"

        )

    ]


# ============================================================
# ОДИН ШАГ ЭВОЛЮЦИИ
# ============================================================

def evolution_step(

    curves,

    memory,

    stats

):


    if len(curves) >= MAX_CURVES:

        return


    curve_a, curve_b = select_pair(

        curves,

        memory

    )


    if curve_a is None:

        return


    intersections = find_all_intersections(

        curve_a,

        curve_b

    )


    stats["interactions"] += 1


    stats["intersections"] += len(

        intersections

    )


    for intersection in intersections:


        # Получаем память пары

        previous_memory = memory.pair_memory(

            curve_a,

            curve_b

        )


        # Создаём дочерний узел

        child = create_child(

            curve_a,

            curve_b,

            intersection,

            memory_strength=previous_memory

        )


        # Проверяем новизну

        exists = find_existing_curve(

            child,

            curves

        )


        # Записываем опыт

        memory.record(

            curve_a,

            curve_b,

            child,

            intersection

        )


        if exists:

            stats["duplicates"] += 1

            stats["repeated_states"] += 1


        else:

            curves.append(

                child

            )

            stats["new_states"] += 1


        if len(curves) >= MAX_CURVES:

            break


# ============================================================
# ЗАПУСК ЭВОЛЮЦИИ
# ============================================================

def run_evolution(

    steps

):


    curves = create_initial_system()


    memory = DynamicMemory()


    stats = {

        "interactions": 0,

        "intersections": 0,

        "new_states": 0,

        "duplicates": 0,

        "repeated_states": 0

    }


    for step in range(steps):


        if len(curves) >= MAX_CURVES:

            break


        evolution_step(

            curves,

            memory,

            stats

        )


    return (

        curves,

        memory,

        stats

    )


# ============================================================
# ТЕСТ 1
# ХОЛОДНЫЙ ЗАПУСК
# ============================================================

log.info("")

log.info("#" * 70)

log.info("ТЕСТ 1: ХОЛОДНЫЙ ЗАПУСК")

log.info("#" * 70)


random.seed(

    RANDOM_SEED

)


np.random.seed(

    RANDOM_SEED

)


cold_curves, cold_memory, cold_stats = run_evolution(

    EVOLUTION_STEPS

)


log.info(

    f"Узлов: {len(cold_curves)}"

)


log.info(

    f"Взаимодействий: "

    f"{cold_stats['interactions']}"

)


log.info(

    f"Новых состояний: "

    f"{cold_stats['new_states']}"

)


log.info(

    f"Повторов: "

    f"{cold_stats['repeated_states']}"

)


# ============================================================
# ТЕСТ 2
# ПОВТОРНАЯ ФАЗА
# ============================================================

log.info("")

log.info("#" * 70)

log.info("ТЕСТ 2: ПРОДОЛЖЕНИЕ ПОСЛЕ ОПЫТА")

log.info("#" * 70)


before_memory = len(

    cold_memory.history

)


before_nodes = len(

    cold_curves

)


for step in range(TEST_STEPS):


    if len(cold_curves) >= MAX_CURVES:

        break


    evolution_step(

        cold_curves,

        cold_memory,

        cold_stats

    )


after_memory = len(

    cold_memory.history

)


after_nodes = len(

    cold_curves

)


log.info(

    f"Узлов до повторной фазы: "

    f"{before_nodes}"

)


log.info(

    f"Узлов после повторной фазы: "

    f"{after_nodes}"

)


log.info(

    f"Новых записей памяти: "

    f"{after_memory - before_memory}"

)


# ============================================================
# АНАЛИЗ ПАМЯТИ
# ============================================================

log.info("")

log.info("#" * 70)

log.info("АНАЛИЗ ДИНАМИЧЕСКОЙ ПАМЯТИ")

log.info("#" * 70)


log.info(

    f"Уникальных пар: "

    f"{len(cold_memory.pair_count)}"

)


log.info(

    f"Всего записей памяти: "

    f"{len(cold_memory.history)}"

)


if cold_memory.pair_count:


    sorted_pairs = sorted(

        cold_memory.pair_count.items(),

        key=lambda x: x[1],

        reverse=True

    )


    log.info("")

    log.info(

        "ТОП-10 ПОВТОРЯЮЩИХСЯ СВЯЗЕЙ:"

    )


    for pair, count in sorted_pairs[:10]:


        log.info(

            f"{pair[0]} — {pair[1]}: "

            f"{count}"

        )


# ============================================================
# ТЕСТ 3
# ПРОВЕРКА ВЛИЯНИЯ ПАМЯТИ
# ============================================================

log.info("")

log.info("#" * 70)

log.info("ТЕСТ 3: ВЛИЯНИЕ ПАМЯТИ НА СОСТОЯНИЕ")

log.info("#" * 70)


A = Trajectory(

    1.0,

    1.0,

    0.0,

    0.1,

    "TEST_A"

)


B = Trajectory(

    1.5,

    1.5,

    1.0,

    0.2,

    "TEST_B"

)


intersections = find_all_intersections(

    A,

    B

)


if intersections:


    intersection = intersections[0]


    # Состояние без памяти

    child_without_memory = create_child(

        A,

        B,

        intersection,

        memory_strength=0.0

    )


    # Состояние после 100 взаимодействий

    child_with_memory = create_child(

        A,

        B,

        intersection,

        memory_strength=100.0

    )


    state_without = (

        child_without_memory.state()

    )


    state_with = (

        child_with_memory.state()

    )


    memory_difference = np.linalg.norm(

        state_with

        -

        state_without

    )


    log.info("")

    log.info(

        "СОСТОЯНИЕ БЕЗ ОПЫТА:"

    )


    log.info(

        str(child_without_memory)

    )


    log.info("")

    log.info(

        "СОСТОЯНИЕ ПОСЛЕ ОПЫТА:"

    )


    log.info(

        str(child_with_memory)

    )


    log.info("")

    log.info(

        "РАЗНИЦА: "

        f"{memory_difference:.12f}"

    )


# ============================================================
# ТЕСТ 4
# ПРОВЕРКА СХОДИМОСТИ
# ============================================================

log.info("")

log.info("#" * 70)

log.info("ТЕСТ 4: ПРОВЕРКА СХОДИМОСТИ")

log.info("#" * 70)


# Распределение амплитуд

amplitudes = np.array([

    curve.amplitude

    for curve in cold_curves

])


frequencies = np.array([

    curve.frequency

    for curve in cold_curves

])


phases = np.array([

    curve.phase

    for curve in cold_curves

])


log.info("")

log.info(

    "АМПЛИТУДА:"

)


log.info(

    f"min = {amplitudes.min():.6f}"

)


log.info(

    f"max = {amplitudes.max():.6f}"

)


log.info(

    f"mean = {amplitudes.mean():.6f}"

)


log.info(

    f"std = {amplitudes.std():.6f}"

)


log.info("")

log.info(

    "ЧАСТОТА:"

)


log.info(

    f"min = {frequencies.min():.6f}"

)


log.info(

    f"max = {frequencies.max():.6f}"

)


log.info(

    f"mean = {frequencies.mean():.6f}"

)


log.info(

    f"std = {frequencies.std():.6f}"

)


log.info("")

log.info(

    "ФАЗА:"

)


log.info(

    f"min = {phases.min():.6f}"

)


log.info(

    f"max = {phases.max():.6f}"

)


log.info(

    f"mean = {phases.mean():.6f}"

)


log.info(

    f"std = {phases.std():.6f}"

)


# ============================================================
# ФИНАЛЬНЫЙ ВЫВОД
# ============================================================

log.info("")

log.info("#" * 70)

log.info("ФИНАЛЬНЫЙ ВЫВОД")

log.info("#" * 70)


if (

    memory_difference > 1e-10

):


    log.info(

        "ПАМЯТЬ ВЛИЯЕТ НА НОВЫЕ СОСТОЯНИЯ"

    )


    log.info(

        "СИСТЕМА ЗАВИСИТ ОТ ПРЕДЫДУЩЕГО ОПЫТА"

    )


else:


    log.info(

        "ПАМЯТЬ НЕ ВЛИЯЕТ НА СОСТОЯНИЯ"

    )


if (

    len(cold_curves) >= MAX_CURVES

):


    log.info(

        "СИСТЕМА ПРОДОЛЖАЕТ ПОРОЖДАТЬ НОВЫЕ УЗЛЫ"

    )


if (

    len(cold_memory.pair_count) > 0

):


    log.info(

        "СФОРМИРОВАНА ДИНАМИЧЕСКАЯ СЕТЬ СВЯЗЕЙ"

    )


log.info("")

log.info(

    "ВАЖНО:"

)


log.info(

    "ЭТО ЕЩЁ НЕ ОБУЧЕННАЯ НЕЙРОННАЯ СЕТЬ."

)


log.info(

    "ЭТО ТЕСТ ДИНАМИЧЕСКОЙ СИСТЕМЫ, "

    "ГДЕ ОПЫТ ИЗМЕНЯЕТ БУДУЩУЮ ДИНАМИКУ."

)