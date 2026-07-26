import numpy as np
import matplotlib.pyplot as plt
import logging
import itertools
from dataclasses import dataclass


# ============================================================
# НАСТРОЙКА ЛОГА
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    handlers=[
        logging.FileHandler(
            "evolution.log",
            mode="w",
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# ============================================================
# ТРАЕКТОРИЯ
# ============================================================

@dataclass
class Trajectory:

    amplitude: float
    frequency: float
    phase: float
    velocity: float
    name: str

    def value(self, x):
        """
        Основная траектория:

        y(x) = A * sin(F*x + P)
        """

        return self.amplitude * np.sin(
            self.frequency * x + self.phase
        )

    def slope(self, x):
        """
        Производная:

        dy/dx = A * F * cos(F*x + P)
        """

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

    def describe(self):

        return (
            f"{self.name}: "
            f"A={self.amplitude:.6f}, "
            f"F={self.frequency:.6f}, "
            f"P={self.phase:.6f}, "
            f"V={self.velocity:.6f}"
        )


# ============================================================
# ПОИСК РЕАЛЬНОГО ПЕРЕСЕЧЕНИЯ
# ============================================================

def find_intersection(curve_a, curve_b, x_grid):

    y_a = curve_a.value(x_grid)
    y_b = curve_b.value(x_grid)

    difference = y_a - y_b

    candidates = []

    for i in range(len(x_grid) - 1):

        left = difference[i]
        right = difference[i + 1]

        # Настоящее пересечение:
        # знак разности изменился
        if left * right <= 0:

            x1 = x_grid[i]
            x2 = x_grid[i + 1]

            # Линейная интерполяция
            if right != left:

                x_intersection = (
                    x1
                    - left *
                    (x2 - x1) /
                    (right - left)
                )

            else:

                x_intersection = x1

            y_intersection = curve_a.value(
                x_intersection
            )

            candidates.append(
                (
                    x_intersection,
                    y_intersection
                )
            )

    if not candidates:

        return None

    # Берём первое найденное пересечение
    return candidates[0]


# ============================================================
# ОЦЕНКА СИЛЫ ВЗАИМОДЕЙСТВИЯ
# ============================================================

def calculate_interaction_strength(
    curve_a,
    curve_b,
    x
):

    slope_a = curve_a.slope(x)
    slope_b = curve_b.slope(x)

    slope_difference = abs(
        slope_a - slope_b
    )

    # Чем сильнее отличаются направления,
    # тем сильнее взаимодействие
    strength = slope_difference

    return (
        strength,
        slope_a,
        slope_b
    )


# ============================================================
# РОЖДЕНИЕ НОВОЙ ТРАЕКТОРИИ
# ============================================================

def create_new_trajectory(
    curve_a,
    curve_b,
    x,
    strength,
    generation
):

    state_a = curve_a.state()
    state_b = curve_b.state()

    logger.info("")
    logger.info(
        "=============================="
    )
    logger.info(
        "РОЖДЕНИЕ НОВОЙ ТРАЕКТОРИИ"
    )
    logger.info(
        "=============================="
    )

    logger.info(
        f"Родители: "
        f"{curve_a.name} × {curve_b.name}"
    )

    logger.info(
        f"Состояние A: {state_a}"
    )

    logger.info(
        f"Состояние B: {state_b}"
    )

    logger.info(
        f"Сила взаимодействия: "
        f"{strength:.6f}"
    )

    # ========================================================
    # НОВОЕ ПРАВИЛО
    #
    # Мы не просто усредняем параметры.
    #
    # Мы добавляем влияние точки пересечения
    # и разницы наклонов.
    # ========================================================

    alpha = 0.5

    # Среднее состояние родителей
    base_state = (
        state_a * alpha
        +
        state_b * (1 - alpha)
    )

    # Влияние самой точки пересечения
    intersection_effect = np.array([

        np.sin(x) * 0.05,

        np.cos(x) * 0.05,

        np.sin(strength) * 0.05,

        strength * 0.01

    ])

    # Небольшая контролируемая мутация
    mutation = np.random.normal(
        loc=0.0,
        scale=0.01,
        size=4
    )

    new_state = (
        base_state
        +
        intersection_effect
        +
        mutation
    )

    # Ограничиваем параметры,
    # чтобы система не улетала в бесконечность

    new_state[0] = np.clip(
        new_state[0],
        0.1,
        5.0
    )

    new_state[1] = np.clip(
        new_state[1],
        0.1,
        5.0
    )

    new_state[3] = np.clip(
        new_state[3],
        -2.0,
        2.0
    )

    new_name = f"T{generation}"

    new_curve = Trajectory(

        amplitude=new_state[0],

        frequency=new_state[1],

        phase=new_state[2],

        velocity=new_state[3],

        name=new_name

    )

    logger.info("")
    logger.info(
        "НОВАЯ ТРАЕКТОРИЯ:"
    )

    logger.info(
        new_curve.describe()
    )

    logger.info(
        f"Формула:"
    )

    logger.info(
        f"{new_name}(x) = "
        f"{new_curve.amplitude:.4f} "
        f"* sin("
        f"{new_curve.frequency:.4f}x + "
        f"{new_curve.phase:.4f}"
        f")"
    )

    return new_curve


# ============================================================
# ПОИСК ЛУЧШЕГО ВЗАИМОДЕЙСТВИЯ
# ============================================================

def find_best_interaction(
    trajectories,
    x_grid,
    used_pairs
):

    possible_interactions = []

    for curve_a, curve_b in itertools.combinations(
        trajectories,
        2
    ):

        pair_name = tuple(
            sorted([
                curve_a.name,
                curve_b.name
            ])
        )

        # Не используем одну и ту же пару
        # бесконечно
        if pair_name in used_pairs:

            continue

        intersection = find_intersection(
            curve_a,
            curve_b,
            x_grid
        )

        if intersection is None:

            logger.info(
                f"{curve_a.name} × "
                f"{curve_b.name}: "
                f"пересечения нет"
            )

            continue

        x, y = intersection

        strength, slope_a, slope_b = (
            calculate_interaction_strength(
                curve_a,
                curve_b,
                x
            )
        )

        logger.info("")
        logger.info(
            "ПРОВЕРКА ВЗАИМОДЕЙСТВИЯ"
        )

        logger.info(
            f"{curve_a.name} × "
            f"{curve_b.name}"
        )

        logger.info(
            f"X = {x:.6f}"
        )

        logger.info(
            f"Y = {y:.6f}"
        )

        logger.info(
            f"Наклон {curve_a.name}: "
            f"{slope_a:.6f}"
        )

        logger.info(
            f"Наклон {curve_b.name}: "
            f"{slope_b:.6f}"
        )

        logger.info(
            f"Разница наклонов: "
            f"{strength:.6f}"
        )

        possible_interactions.append({

            "a": curve_a,

            "b": curve_b,

            "x": x,

            "y": y,

            "strength": strength,

            "pair": pair_name

        })

    if not possible_interactions:

        return None

    # Выбираем наиболее сильное взаимодействие

    best = max(
        possible_interactions,
        key=lambda item:
        item["strength"]
    )

    logger.info("")
    logger.info(
        "============================================"
    )

    logger.info(
        "ВЫБРАНО ЛУЧШЕЕ ВЗАИМОДЕЙСТВИЕ"
    )

    logger.info(
        "============================================"
    )

    logger.info(
        f"{best['a'].name} × "
        f"{best['b'].name}"
    )

    logger.info(
        f"Сила: "
        f"{best['strength']:.6f}"
    )

    return best


# ============================================================
# ГЛАВНАЯ ЭВОЛЮЦИЯ
# ============================================================

def evolve(
    initial_trajectories,
    steps=10
):

    trajectories = list(
        initial_trajectories
    )

    used_pairs = set()

    x_grid = np.linspace(
        0,
        10,
        10000
    )

    generation = len(
        trajectories
    ) + 1

    for step in range(steps):

        logger.info("")
        logger.info("")
        logger.info(
            "############################################"
        )

        logger.info(
            f"ШАГ ЭВОЛЮЦИИ {step + 1}"
        )

        logger.info(
            "############################################"
        )

        logger.info(
            f"Количество траекторий: "
            f"{len(trajectories)}"
        )

        for curve in trajectories:

            logger.info(
                curve.describe()
            )

        best = find_best_interaction(

            trajectories,

            x_grid,

            used_pairs

        )

        if best is None:

            logger.info("")
            logger.info(
                "БОЛЬШЕ НЕТ НОВЫХ ВЗАИМОДЕЙСТВИЙ"
            )

            break

        # Запоминаем пару
        used_pairs.add(
            best["pair"]
        )

        new_curve = create_new_trajectory(

            best["a"],

            best["b"],

            best["x"],

            best["strength"],

            generation

        )

        trajectories.append(
            new_curve
        )

        generation += 1

    return trajectories


# ============================================================
# ИСХОДНЫЕ ТРАЕКТОРИИ
# ============================================================

initial_trajectories = [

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
# ЗАПУСК
# ============================================================

final_trajectories = evolve(

    initial_trajectories,

    steps=10

)


# ============================================================
# ФИНАЛЬНЫЙ ЛОГ
# ============================================================

logger.info("")
logger.info("")
logger.info(
    "############################################"
)

logger.info(
    "ФИНАЛЬНАЯ СИСТЕМА"
)

logger.info(
    "############################################"
)

for curve in final_trajectories:

    logger.info(
        curve.describe()
    )


# ============================================================
# ВИЗУАЛИЗАЦИЯ
# ============================================================

x = np.linspace(
    0,
    10,
    5000
)

plt.figure(
    figsize=(14, 8)
)

for curve in final_trajectories:

    plt.plot(

        x,

        curve.value(x),

        label=curve.name

    )

plt.title(
    "Эволюция системы траекторий"
)

plt.xlabel(
    "X"
)

plt.ylabel(
    "Y"
)

plt.grid(
    True
)

plt.legend()

plt.show()