import numpy as np
from dataclasses import dataclass


# ============================================================
# ТРАЕКТОРИЯ
# ============================================================

@dataclass
class Trajectory:

    amplitude: float
    frequency: float
    phase: float
    velocity: float
    name: str = ""

    # --------------------------------------------------------

    def value(self, x):

        return (
            self.amplitude
            *
            np.sin(
                self.frequency * x
                +
                self.phase
            )
        )

    # --------------------------------------------------------

    def slope(self, x):

        return (
            self.amplitude
            *
            self.frequency
            *
            np.cos(
                self.frequency * x
                +
                self.phase
            )
        )

    # --------------------------------------------------------

    def state(self):

        return np.array([

            self.amplitude,
            self.frequency,
            self.phase,
            self.velocity

        ], dtype=float)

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
# ПОИСК ВСЕХ ПЕРЕСЕЧЕНИЙ
# ============================================================

def find_all_intersections(

    curve_a,
    curve_b,

    x_min=0.0,
    x_max=20.0,

    samples=100000,

    tolerance=1e-8

):

    x_grid = np.linspace(

        x_min,
        x_max,
        samples

    )

    difference = (

        curve_a.value(x_grid)

        -

        curve_b.value(x_grid)

    )

    intersections = []

    for i in range(

        len(x_grid) - 1

    ):

        x1 = x_grid[i]

        x2 = x_grid[i + 1]

        y1 = difference[i]

        y2 = difference[i + 1]

        # ----------------------------------------------------
        # СМЕНА ЗНАКА = ПЕРЕСЕЧЕНИЕ
        # ----------------------------------------------------

        if y1 * y2 < 0:

            # Линейная интерполяция
            x = (

                x1

                -

                y1
                *
                (x2 - x1)
                /
                (y2 - y1)

            )

            error = abs(

                curve_a.value(x)

                -

                curve_b.value(x)

            )

            if error < tolerance:

                if not intersections:

                    intersections.append(x)

                else:

                    if (

                        abs(

                            x
                            -
                            intersections[-1]

                        )

                        >

                        1e-5

                    ):

                        intersections.append(x)

    return intersections


# ============================================================
# СОЗДАНИЕ НОВОГО СОСТОЯНИЯ
# ============================================================

def create_child(

    curve_a,
    curve_b,

    x,
    child_name

):

    # --------------------------------------------------------
    # ТОЧКА ПЕРЕСЕЧЕНИЯ
    # --------------------------------------------------------

    y = curve_a.value(x)

    slope_a = curve_a.slope(x)

    slope_b = curve_b.slope(x)

    slope_difference = abs(

        slope_a
        -
        slope_b

    )

    # --------------------------------------------------------
    # СОСТОЯНИЯ
    # --------------------------------------------------------

    state_a = curve_a.state()

    state_b = curve_b.state()

    average_state = (

        state_a
        +
        state_b

    ) / 2.0

    # --------------------------------------------------------
    # ВЛИЯНИЕ ГЕОМЕТРИИ
    # --------------------------------------------------------

    position_effect = np.array([

        x * 0.05,

        slope_difference * 0.03,

        y * 0.05,

        slope_difference * 0.02

    ])

    # --------------------------------------------------------
    # НОВОЕ СОСТОЯНИЕ
    # --------------------------------------------------------

    new_state = (

        average_state
        +
        position_effect

    )

    return Trajectory(

        amplitude=new_state[0],

        frequency=new_state[1],

        phase=new_state[2],

        velocity=new_state[3],

        name=child_name

    )


# ============================================================
# ПОЛУЧИТЬ ВСЕХ ДЕТЕЙ
# ============================================================

def generate_children(

    curve_a,
    curve_b

):

    intersections = find_all_intersections(

        curve_a,
        curve_b

    )

    children = []

    for index, x in enumerate(

        intersections,
        start=1

    ):

        child = create_child(

            curve_a,
            curve_b,

            x,

            child_name=(

                f"("
                f"{curve_a.name}"
                f"×"
                f"{curve_b.name}"
                f")"
                f"#{index}"

            )

        )

        children.append(

            (

                child,
                x

            )

        )

    return children


# ============================================================
# СРАВНЕНИЕ ДВУХ СОСТОЯНИЙ
# ============================================================

def state_distance(

    trajectory_a,
    trajectory_b

):

    return np.linalg.norm(

        trajectory_a.state()
        -
        trajectory_b.state()

    )


# ============================================================
# ПОИСК ПОХОЖИХ СОСТОЯНИЙ
# ============================================================

def find_similar_pairs(

    trajectories,

    threshold=0.15

):

    similar_pairs = []

    for i in range(

        len(trajectories)

    ):

        for j in range(

            i + 1,
            len(trajectories)

        ):

            distance = state_distance(

                trajectories[i],
                trajectories[j]

            )

            if distance < threshold:

                similar_pairs.append(

                    (

                        trajectories[i],
                        trajectories[j],
                        distance

                    )

                )

    return similar_pairs


# ============================================================
# ПЕЧАТЬ ПОКОЛЕНИЯ
# ============================================================

def print_generation(

    title,
    trajectories

):

    print()

    print("#" * 80)

    print(title)

    print("#" * 80)

    print()

    for trajectory in trajectories:

        print(trajectory)


# ============================================================
# ИСХОДНЫЕ ТРАЕКТОРИИ
# ============================================================

A = Trajectory(

    amplitude=1.0,
    frequency=1.0,
    phase=0.0,
    velocity=0.1,
    name="A"

)

B = Trajectory(

    amplitude=1.5,
    frequency=1.5,
    phase=1.0,
    velocity=0.2,
    name="B"

)

C = Trajectory(

    amplitude=0.8,
    frequency=0.7,
    phase=2.0,
    velocity=0.3,
    name="C"

)


# ============================================================
# ЭКСПЕРИМЕНТ
# ============================================================

print()

print("#" * 80)

print("ЭКСПЕРИМЕНТ: A × B → МНОЖЕСТВО СОСТОЯНИЙ")

print("#" * 80)


# ============================================================
# ШАГ 1
# A × B
# ============================================================

children_ab = generate_children(

    A,
    B

)


print()

print(

    f"A × B "
    f"ПОРОДИЛО "
    f"{len(children_ab)} "
    f"СОСТОЯНИЙ"

)


generation_1 = []


for child, x in children_ab:

    generation_1.append(child)

    print()

    print(

        f"{child.name}"

    )

    print(

        f"X = {x:.6f}"

    )

    print(child)


# ============================================================
# ШАГ 2
# КАЖДЫЙ РЕЗУЛЬТАТ × C
# ============================================================

print()

print("#" * 80)

print(

    "КАЖДОЕ СОСТОЯНИЕ "
    "ВЗАИМОДЕЙСТВУЕТ С C"

)

print("#" * 80)


generation_2 = []


for parent in generation_1:

    print()

    print("-" * 80)

    print(

        f"РОДИТЕЛЬ: "
        f"{parent.name}"

    )

    print(parent)

    print()

    children = generate_children(

        parent,
        C

    )

    print(

        f"НАЙДЕНО "
        f"{len(children)} "
        f"ПЕРЕСЕЧЕНИЙ"

    )

    for child, x in children:

        generation_2.append(child)

        print()

        print(

            f"{child.name}"

        )

        print(

            f"X = {x:.6f}"

        )

        print(child)


# ============================================================
# АНАЛИЗ РАЗМЕРА ГРАФА
# ============================================================

print()

print("#" * 80)

print("АНАЛИЗ РОСТА ГРАФА")

print("#" * 80)

print()

print(

    f"Поколение 0: "
    f"3 исходные траектории"

)

print(

    f"Поколение 1: "
    f"{len(generation_1)} "
    f"новых состояний"

)

print(

    f"Поколение 2: "
    f"{len(generation_2)} "
    f"новых состояний"

)


# ============================================================
# ПОИСК ПОХОЖИХ СОСТОЯНИЙ
# ============================================================

print()

print("#" * 80)

print("ПОИСК ПОХОЖИХ СОСТОЯНИЙ")

print("#" * 80)


similar_pairs = find_similar_pairs(

    generation_2,

    threshold=0.15

)


print()

print(

    f"НАЙДЕНО ПОХОЖИХ ПАР: "
    f"{len(similar_pairs)}"

)


for a, b, distance in similar_pairs:

    print()

    print(

        f"{a.name}"

    )

    print(

        "≈"

    )

    print(

        f"{b.name}"

    )

    print(

        f"РАССТОЯНИЕ = "
        f"{distance:.12f}"

    )


# ============================================================
# ПОИСК УНИКАЛЬНЫХ СОСТОЯНИЙ
# ============================================================

print()

print("#" * 80)

print("ОЦЕНКА УНИКАЛЬНОСТИ")

print("#" * 80)


unique_states = []


for trajectory in generation_2:

    is_duplicate = False

    for existing in unique_states:

        distance = state_distance(

            trajectory,
            existing

        )

        if distance < 0.15:

            is_duplicate = True

            break

    if not is_duplicate:

        unique_states.append(

            trajectory

        )


print()

print(

    f"ВСЕГО СОСТОЯНИЙ: "
    f"{len(generation_2)}"

)

print(

    f"УНИКАЛЬНЫХ КЛАСТЕРОВ: "
    f"{len(unique_states)}"

)

print(

    f"ОБЪЕДИНЕНО ПОХОЖИХ: "

    f"{len(generation_2) - len(unique_states)}"

)


# ============================================================
# ФИНАЛЬНЫЙ ВЫВОД
# ============================================================

print()

print("#" * 80)

print("ФИНАЛЬНЫЙ ВЫВОД")

print("#" * 80)

print()


if len(generation_2) > len(generation_1):

    print(

        "ГРАФ СОСТОЯНИЙ РАСТЁТ"

    )

    print()

    print(

        "ОДНА ПАРА МОЖЕТ ПОРОЖДАТЬ "
        "НЕСКОЛЬКО ВЕТВЕЙ"

    )

    print()

    print(

        "ВЗАИМОДЕЙСТВИЯ ОБРАЗУЮТ "
        "МНОГОШАГОВОЕ ПРОСТРАНСТВО"

    )


if len(unique_states) < len(generation_2):

    print()

    print(

        "НАЙДЕНЫ ПОХОЖИЕ СОСТОЯНИЯ"

    )

    print()

    print(

        "ВОЗМОЖНО СЖАТИЕ ГРАФА "
        "ЧЕРЕЗ ОБЪЕДИНЕНИЕ ПОХОЖИХ "
        "ТРАЕКТОРИЙ"

    )

else:

    print()

    print(

        "ВСЕ СОСТОЯНИЯ РАЗЛИЧНЫ"

    )