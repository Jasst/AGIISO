import numpy as np
import matplotlib.pyplot as plt
import logging
from dataclasses import dataclass


# ============================================================
# НАСТРОЙКИ
# ============================================================

SEED = 42
np.random.seed(SEED)

X_MIN = 0.0
X_MAX = 20.0
POINTS = 10000

STEPS = 20

# Минимальное расстояние для признания пересечением
INTERSECTION_THRESHOLD = 0.03

# Сила случайного изменения
NOISE = 0.03


# ============================================================
# ЛОГИ
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s"
)

logger = logging.getLogger()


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

        return (
            self.amplitude *
            np.sin(
                self.frequency * x
                + self.phase
            )
        )

    def slope(self, x):

        return (
            self.amplitude *
            self.frequency *
            np.cos(
                self.frequency * x
                + self.phase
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
            f"A={self.amplitude:.5f}, "
            f"F={self.frequency:.5f}, "
            f"P={self.phase:.5f}, "
            f"V={self.velocity:.5f}"
        )


# ============================================================
# ПОИСК ЛУЧШЕГО ПЕРЕСЕЧЕНИЯ
# ============================================================

def find_intersection(curve_a, curve_b, x):

    y_a = curve_a.value(x)
    y_b = curve_b.value(x)

    distance = np.abs(y_a - y_b)

    index = np.argmin(distance)

    x_intersection = x[index]

    y_intersection = (
        y_a[index]
        + y_b[index]
    ) / 2

    slope_a = curve_a.slope(
        x_intersection
    )

    slope_b = curve_b.slope(
        x_intersection
    )

    distance_value = distance[index]

    return {
        "x": x_intersection,
        "y": y_intersection,
        "slope_a": slope_a,
        "slope_b": slope_b,
        "distance": distance_value
    }


# ============================================================
# СИЛА ВЗАИМОДЕЙСТВИЯ
# ============================================================

def interaction_strength(intersection):

    slope_difference = abs(
        intersection["slope_a"]
        -
        intersection["slope_b"]
    )

    curvature_energy = (
        abs(
            intersection["slope_a"]
        )
        +
        abs(
            intersection["slope_b"]
        )
    )

    strength = (

        slope_difference
        +
        curvature_energy

    )

    return strength


# ============================================================
# РОЖДЕНИЕ НОВОЙ ТРАЕКТОРИИ
# ============================================================

def create_new_trajectory(
    curve_a,
    curve_b,
    intersection,
    name
):

    state_a = curve_a.state()
    state_b = curve_b.state()

    x = intersection["x"]
    y = intersection["y"]

    slope_a = intersection["slope_a"]
    slope_b = intersection["slope_b"]

    # --------------------------------------------------------
    # 1. БАЗОВОЕ СОСТОЯНИЕ
    # --------------------------------------------------------

    base_state = (

        state_a
        +
        state_b

    ) / 2


    # --------------------------------------------------------
    # 2. ТОЧКА ПЕРЕСЕЧЕНИЯ
    # --------------------------------------------------------

    # Положение пересечения влияет
    # на фазу новой траектории

    phase_shift = (

        x * 0.1
        +
        y * 0.05

    )


    # --------------------------------------------------------
    # 3. РАЗНИЦА НАПРАВЛЕНИЙ
    # --------------------------------------------------------

    slope_difference = (

        slope_a
        -
        slope_b

    )


    # --------------------------------------------------------
    # 4. ДИНАМИЧЕСКОЕ ИЗМЕНЕНИЕ
    # --------------------------------------------------------

    new_amplitude = (

        base_state[0]
        *
        (
            1
            +
            0.1
            *
            np.tanh(
                abs(slope_difference)
            )
        )

    )


    new_frequency = (

        base_state[1]
        *
        (
            1
            +
            0.1
            *
            np.tanh(
                x
                /
                10
            )
        )

    )


    new_phase = (

        base_state[2]
        +
        phase_shift
        +
        0.2
        *
        np.tanh(
            slope_difference
        )

    )


    new_velocity = (

        base_state[3]
        +
        0.05
        *
        np.tanh(
            slope_difference
        )

    )


    # --------------------------------------------------------
    # 5. КОНТРОЛИРУЕМАЯ СЛУЧАЙНОСТЬ
    # --------------------------------------------------------

    noise = np.random.normal(
        0,
        NOISE,
        size=4
    )

    new_state = np.array([

        new_amplitude,
        new_frequency,
        new_phase,
        new_velocity

    ])

    new_state += noise


    # --------------------------------------------------------
    # ЗАЩИТА ОТ НЕВОЗМОЖНЫХ ЗНАЧЕНИЙ
    # --------------------------------------------------------

    new_state[0] = max(
        0.1,
        abs(new_state[0])
    )

    new_state[1] = max(
        0.1,
        abs(new_state[1])
    )


    return Trajectory(

        amplitude=new_state[0],
        frequency=new_state[1],
        phase=new_state[2],
        velocity=new_state[3],
        name=name

    )


# ============================================================
# ВЫБОР ПАРЫ
# ============================================================

def choose_interaction(
    trajectories,
    x,
    used_pairs
):

    candidates = []


    for i in range(
        len(trajectories)
    ):

        for j in range(
            i + 1,
            len(trajectories)
        ):

            a = trajectories[i]

            b = trajectories[j]

            pair_key = (
                a.name,
                b.name
            )


            if pair_key in used_pairs:

                continue


            intersection = find_intersection(
                a,
                b,
                x
            )


            strength = interaction_strength(
                intersection
            )


            candidates.append({

                "a": a,
                "b": b,
                "intersection": intersection,
                "strength": strength,
                "pair": pair_key

            })


    if not candidates:

        return None


    # --------------------------------------------------------
    # ВАЖНО:
    #
    # Мы больше не берём всегда
    # одну и ту же пару.
    #
    # Выбираем одну из сильнейших,
    # но с элементом случайности.
    # --------------------------------------------------------

    candidates.sort(

        key=lambda item:
        item["strength"],

        reverse=True

    )


    top_count = min(
        3,
        len(candidates)
    )


    selected = np.random.choice(
        candidates[:top_count]
    )


    return selected


# ============================================================
# ИНИЦИАЛЬНАЯ СИСТЕМА
# ============================================================

trajectories = [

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
# ОСНОВНОЙ ЦИКЛ ЭВОЛЮЦИИ
# ============================================================

x = np.linspace(
    X_MIN,
    X_MAX,
    POINTS
)


used_pairs = set()


for step in range(
    STEPS
):

    logger.info("")
    logger.info("=" * 60)
    logger.info(
        f"ШАГ ЭВОЛЮЦИИ {step + 1}"
    )
    logger.info("=" * 60)


    logger.info(
        f"Количество траекторий: "
        f"{len(trajectories)}"
    )


    for trajectory in trajectories:

        logger.info(
            trajectory.describe()
        )


    result = choose_interaction(

        trajectories,
        x,
        used_pairs

    )


    if result is None:

        logger.info(
            "Нет новых пар для взаимодействия"
        )

        break


    curve_a = result["a"]

    curve_b = result["b"]

    intersection = result["intersection"]

    strength = result["strength"]


    used_pairs.add(
        result["pair"]
    )


    logger.info("")
    logger.info(
        "ВЫБРАНО ВЗАИМОДЕЙСТВИЕ:"
    )

    logger.info(
        f"{curve_a.name} × "
        f"{curve_b.name}"
    )

    logger.info(
        f"X = "
        f"{intersection['x']:.6f}"
    )

    logger.info(
        f"Y = "
        f"{intersection['y']:.6f}"
    )

    logger.info(
        f"Наклон {curve_a.name}: "
        f"{intersection['slope_a']:.6f}"
    )

    logger.info(
        f"Наклон {curve_b.name}: "
        f"{intersection['slope_b']:.6f}"
    )

    logger.info(
        f"СИЛА = "
        f"{strength:.6f}"
    )


    new_name = (
        f"T{len(trajectories) + 1}"
    )


    new_trajectory = create_new_trajectory(

        curve_a,
        curve_b,
        intersection,
        new_name

    )


    logger.info("")
    logger.info(
        "РОЖДЕНА НОВАЯ ТРАЕКТОРИЯ:"
    )

    logger.info(
        new_trajectory.describe()
    )


    trajectories.append(
        new_trajectory
    )


# ============================================================
# ФИНАЛЬНАЯ СИСТЕМА
# ============================================================

logger.info("")
logger.info("=" * 60)
logger.info(
    "ФИНАЛЬНАЯ СИСТЕМА"
)
logger.info("=" * 60)


for trajectory in trajectories:

    logger.info(
        trajectory.describe()
    )


# ============================================================
# ВИЗУАЛИЗАЦИЯ
# ============================================================

plt.figure(
    figsize=(15, 8)
)


for trajectory in trajectories:

    plt.plot(

        x,
        trajectory.value(x),

        label=trajectory.name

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

plt.grid(True)

plt.legend()

plt.show()