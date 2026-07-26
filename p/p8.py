import numpy as np


# ============================================================
# ТРАЕКТОРИЯ
# ============================================================

class Trajectory:

    def __init__(
        self,
        amplitude,
        frequency,
        phase,
        velocity,
        name=""
    ):
        self.amplitude = amplitude
        self.frequency = frequency
        self.phase = phase
        self.velocity = velocity
        self.name = name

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

        return np.array([
            self.amplitude,
            self.frequency,
            self.phase,
            self.velocity
        ])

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

    # Сетка поиска
    x_grid = np.linspace(
        x_min,
        x_max,
        samples
    )

    # Разность функций
    difference = (
        curve_a.value(x_grid)
        -
        curve_b.value(x_grid)
    )

    intersections = []

    # --------------------------------------------------------
    # ИЩЕМ СМЕНУ ЗНАКА
    # --------------------------------------------------------

    for i in range(
        len(x_grid) - 1
    ):

        x1 = x_grid[i]
        x2 = x_grid[i + 1]

        y1 = difference[i]
        y2 = difference[i + 1]

        # Если есть смена знака,
        # значит между x1 и x2 есть пересечение
        if y1 * y2 < 0:

            # Линейная интерполяция
            x_intersection = (
                x1
                -
                y1 *
                (x2 - x1)
                /
                (y2 - y1)
            )

            error = abs(
                curve_a.value(
                    x_intersection
                )
                -
                curve_b.value(
                    x_intersection
                )
            )

            if error < tolerance:

                # Убираем дубликаты
                if not intersections:

                    intersections.append(
                        x_intersection
                    )

                else:

                    if abs(
                        x_intersection
                        -
                        intersections[-1]
                    ) > 1e-5:

                        intersections.append(
                            x_intersection
                        )

    return intersections


# ============================================================
# СОЗДАНИЕ НОВОЙ ТРАЕКТОРИИ
# ДЛЯ КОНКРЕТНОЙ ТОЧКИ ПЕРЕСЕЧЕНИЯ
# ============================================================

def create_child(
    curve_a,
    curve_b,
    x
):

    # --------------------------------------------------------
    # ГЕОМЕТРИЯ В ТОЧКЕ ПЕРЕСЕЧЕНИЯ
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

        # Влияние координаты X
        x * 0.05,

        # Влияние разницы наклонов
        slope_difference * 0.03,

        # Влияние координаты Y
        y * 0.05,

        # Влияние силы взаимодействия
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

        name=f"{curve_a.name}×{curve_b.name}"

    )


# ============================================================
# АНАЛИЗ ОДНОЙ ПАРЫ
# ============================================================

def analyze_pair(
    curve_a,
    curve_b
):

    print()
    print("#" * 70)
    print(
        f"АНАЛИЗ ПАРЫ: "
        f"{curve_a.name} × {curve_b.name}"
    )
    print("#" * 70)

    # --------------------------------------------------------
    # ИЩЕМ ВСЕ ПЕРЕСЕЧЕНИЯ
    # --------------------------------------------------------

    intersections = find_all_intersections(
        curve_a,
        curve_b
    )

    print()
    print(
        f"НАЙДЕНО ПЕРЕСЕЧЕНИЙ: "
        f"{len(intersections)}"
    )

    # --------------------------------------------------------
    # СОЗДАЁМ НОВУЮ ТРАЕКТОРИЮ
    # ДЛЯ КАЖДОГО ПЕРЕСЕЧЕНИЯ
    # --------------------------------------------------------

    children = []

    for index, x in enumerate(
        intersections,
        start=1
    ):

        y = curve_a.value(x)

        slope_a = curve_a.slope(x)

        slope_b = curve_b.slope(x)

        slope_difference = abs(
            slope_a
            -
            slope_b
        )

        child = create_child(
            curve_a,
            curve_b,
            x
        )

        children.append(child)

        print()
        print("-" * 70)

        print(
            f"ПЕРЕСЕЧЕНИЕ #{index}"
        )

        print(
            f"X = {x:.12f}"
        )

        print(
            f"Y = {y:.12f}"
        )

        print(
            f"Наклон {curve_a.name} = "
            f"{slope_a:.12f}"
        )

        print(
            f"Наклон {curve_b.name} = "
            f"{slope_b:.12f}"
        )

        print(
            f"Разница наклонов = "
            f"{slope_difference:.12f}"
        )

        print()

        print(
            "НОВАЯ ТРАЕКТОРИЯ:"
        )

        print(child)

        print()

        print(
            "СОСТОЯНИЕ:"
        )

        print(
            child.state()
        )

    return children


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
# ГЛАВНЫЙ ЭКСПЕРИМЕНТ
# ============================================================

children = analyze_pair(
    A,
    B
)


# ============================================================
# ПРОВЕРКА:
# ОДНА ПАРА → РАЗНЫЕ СОСТОЯНИЯ?
# ============================================================

print()
print("#" * 70)
print("ПРОВЕРКА РАЗНООБРАЗИЯ СОСТОЯНИЙ")
print("#" * 70)


states = [

    child.state()

    for child in children

]


different_states = False


for i in range(
    len(states)
):

    for j in range(
        i + 1,
        len(states)
    ):

        difference = np.linalg.norm(
            states[i]
            -
            states[j]
        )

        print()

        print(
            f"Состояние "
            f"{i + 1} "
            f"↔ "
            f"{j + 1}"
        )

        print(
            f"Разница = "
            f"{difference:.12f}"
        )

        if difference > 1e-10:

            different_states = True


# ============================================================
# ФИНАЛЬНЫЙ ВЫВОД
# ============================================================

print()
print("#" * 70)
print("ФИНАЛЬНЫЙ ВЫВОД")
print("#" * 70)

if len(children) == 0:

    print()
    print(
        "ПЕРЕСЕЧЕНИЙ НЕ НАЙДЕНО"
    )

elif len(children) == 1:

    print()
    print(
        "НАЙДЕНО ТОЛЬКО ОДНО ПЕРЕСЕЧЕНИЕ"
    )

    print()
    print(
        "НУЖНО УВЕЛИЧИТЬ ДИАПАЗОН "
        "ИЛИ ИЗМЕНИТЬ ПАРАМЕТРЫ"
    )

elif different_states:

    print()
    print(
        "ОДНА ПАРА ТРАЕКТОРИЙ"
    )

    print(
        "ПОРОЖДАЕТ НЕСКОЛЬКО "
        "РАЗНЫХ СОСТОЯНИЙ"
    )

    print()
    print(
        "ГИПОТЕЗА ПОДТВЕРЖДЕНА:"
    )

    print(
        "РАЗНЫЕ ТОЧКИ ПЕРЕСЕЧЕНИЯ"
    )

    print(
        "→"
    )

    print(
        "РАЗНЫЕ НОВЫЕ ТРАЕКТОРИИ"
    )

else:

    print()
    print(
        "ПЕРЕСЕЧЕНИЙ НЕСКОЛЬКО,"
    )

    print(
        "НО СОСТОЯНИЯ СОВПАДАЮТ"
    )