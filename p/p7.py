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

    def copy(self):

        return Trajectory(
            self.amplitude,
            self.frequency,
            self.phase,
            self.velocity,
            self.name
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
# ТОЧНОЕ ЧИСЛЕННОЕ ПЕРЕСЕЧЕНИЕ
# ============================================================

def find_intersection(curve_a, curve_b):

    # Большая сетка поиска
    x = np.linspace(
        0,
        20,
        100000
    )

    difference = (
        curve_a.value(x)
        -
        curve_b.value(x)
    )

    # Ищем точку минимальной разницы
    index = np.argmin(
        np.abs(difference)
    )

    # Защита от выхода за границы
    if index == 0:

        left = 0

    else:

        left = index - 1

    if index == len(x) - 1:

        right = index

    else:

        right = index + 1

    # Локальное уточнение
    local_x = np.linspace(
        x[left],
        x[right],
        1000
    )

    local_difference = np.abs(
        curve_a.value(local_x)
        -
        curve_b.value(local_x)
    )

    local_index = np.argmin(
        local_difference
    )

    intersection_x = (
        local_x[local_index]
    )

    y = curve_a.value(
        intersection_x
    )

    slope_a = curve_a.slope(
        intersection_x
    )

    slope_b = curve_b.slope(
        intersection_x
    )

    real_difference = abs(
        curve_a.value(intersection_x)
        -
        curve_b.value(intersection_x)
    )

    return (
        intersection_x,
        y,
        slope_a,
        slope_b,
        real_difference
    )


# ============================================================
# ВЗАИМОДЕЙСТВИЕ ДВУХ ТРАЕКТОРИЙ
# ============================================================

def interact(curve_a, curve_b):

    print()
    print("=" * 70)
    print("ВЗАИМОДЕЙСТВИЕ")
    print("=" * 70)

    print(
        f"{curve_a.name} × {curve_b.name}"
    )

    # --------------------------------------------------------
    # 1. НАХОДИМ ПЕРЕСЕЧЕНИЕ
    # --------------------------------------------------------

    (
        x,
        y,
        slope_a,
        slope_b,
        intersection_error
    ) = find_intersection(
        curve_a,
        curve_b
    )

    print()
    print("ТОЧКА ВЗАИМОДЕЙСТВИЯ")

    print(
        f"X = {x:.12f}"
    )

    print(
        f"Y = {y:.12f}"
    )

    print(
        f"Ошибка пересечения = "
        f"{intersection_error:.12e}"
    )

    # --------------------------------------------------------
    # 2. ГЕОМЕТРИЯ ПЕРЕСЕЧЕНИЯ
    # --------------------------------------------------------

    slope_difference = abs(
        slope_a -
        slope_b
    )

    print()
    print("ГЕОМЕТРИЯ")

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

    # --------------------------------------------------------
    # 3. СОСТОЯНИЯ
    # --------------------------------------------------------

    state_a = curve_a.state()
    state_b = curve_b.state()

    print()
    print(
        f"СОСТОЯНИЕ {curve_a.name}"
    )

    print(state_a)

    print()
    print(
        f"СОСТОЯНИЕ {curve_b.name}"
    )

    print(state_b)

    # --------------------------------------------------------
    # 4. БАЗОВОЕ СРЕДНЕЕ
    # --------------------------------------------------------

    average_state = (
        state_a +
        state_b
    ) / 2

    # --------------------------------------------------------
    # 5. ГЕОМЕТРИЧЕСКОЕ ВЛИЯНИЕ
    # --------------------------------------------------------

    position_effect = np.array([

        # Влияние X
        x * 0.05,

        # Влияние разницы наклонов
        slope_difference * 0.03,

        # Влияние Y
        y * 0.05,

        # Влияние взаимодействия
        slope_difference * 0.02

    ])

    # --------------------------------------------------------
    # 6. НОВОЕ СОСТОЯНИЕ
    # --------------------------------------------------------

    new_state = (
        average_state
        +
        position_effect
    )

    new_curve = Trajectory(

        amplitude=new_state[0],

        frequency=new_state[1],

        phase=new_state[2],

        velocity=new_state[3],

        name=f"({curve_a.name} × {curve_b.name})"

    )

    print()
    print("НОВАЯ ТРАЕКТОРИЯ")

    print(new_curve)

    print()
    print("СОСТОЯНИЕ НОВОЙ ТРАЕКТОРИИ")

    print(new_state)

    return new_curve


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
# ПУТЬ 1
#
# (A × B) × C
# ============================================================

print()
print("#" * 70)
print("ПУТЬ 1: (A × B) × C")
print("#" * 70)

AB = interact(
    A,
    B
)

ABC_1 = interact(
    AB,
    C
)


# ============================================================
# ПУТЬ 2
#
# A × (B × C)
# ============================================================

print()
print("#" * 70)
print("ПУТЬ 2: A × (B × C)")
print("#" * 70)

BC = interact(
    B,
    C
)

ABC_2 = interact(
    A,
    BC
)


# ============================================================
# СРАВНЕНИЕ
# ============================================================

print()
print("#" * 70)
print("ФИНАЛЬНОЕ СРАВНЕНИЕ")
print("#" * 70)

state_1 = ABC_1.state()

state_2 = ABC_2.state()

print()
print(
    "(A × B) × C:"
)

print(state_1)

print()
print(
    "A × (B × C):"
)

print(state_2)


# ------------------------------------------------------------
# ПОЭЛЕМЕНТНАЯ РАЗНИЦА
# ------------------------------------------------------------

component_difference = (
    state_1 -
    state_2
)

print()
print(
    "РАЗНИЦА ПО КОМПОНЕНТАМ:"
)

print(
    component_difference
)


# ------------------------------------------------------------
# ОБЩАЯ РАЗНИЦА
# ------------------------------------------------------------

total_difference = np.linalg.norm(
    component_difference
)

print()
print(
    "НОРМА РАЗНИЦЫ:"
)

print(
    f"{total_difference:.12f}"
)


# ============================================================
# ВЫВОД
# ============================================================

print()

if total_difference > 1e-10:

    print(
        "РЕЗУЛЬТАТ:"
    )

    print(
        "ОПЕРАЦИЯ НЕАССОЦИАТИВНА"
    )

    print()
    print(
        "ПОРЯДОК ВЗАИМОДЕЙСТВИЯ "
        "ВЛИЯЕТ НА ФИНАЛЬНОЕ СОСТОЯНИЕ"
    )

else:

    print(
        "РЕЗУЛЬТАТЫ СОВПАЛИ"
    )