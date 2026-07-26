import numpy as np
import logging
from dataclasses import dataclass


# ============================================================
# НАСТРОЙКА ЛОГА
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s"
)

log = logging.getLogger(__name__)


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

    # --------------------------------------------------------
    # Значение траектории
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
    # Наклон траектории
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
    # Состояние траектории
    # --------------------------------------------------------

    def state(self):

        return np.array([

            self.amplitude,
            self.frequency,
            self.phase,
            self.velocity

        ])


# ============================================================
# ПОИСК ПЕРЕСЕЧЕНИЯ
# ============================================================

def find_intersection(
    curve_a,
    curve_b
):

    # Диапазон поиска
    x_values = np.linspace(

        0,
        20,
        20000

    )


    # Разница между кривыми
    difference = (

        curve_a.value(x_values)

        -

        curve_b.value(x_values)

    )


    # Ищем минимальную разницу
    index = np.argmin(

        np.abs(difference)

    )


    # Координата пересечения
    x = x_values[index]


    # Значение в точке пересечения
    y = curve_a.value(x)


    # Наклоны двух кривых
    slope_a = curve_a.slope(x)

    slope_b = curve_b.slope(x)


    # Разница наклонов
    slope_difference = abs(

        slope_a
        -
        slope_b

    )


    return (

        x,
        y,
        slope_a,
        slope_b,
        slope_difference

    )


# ============================================================
# ВЗАИМОДЕЙСТВИЕ ДВУХ ТРАЕКТОРИЙ
# ============================================================

def interact(

    curve_a,
    curve_b,
    new_name

):


    # --------------------------------------------------------
    # НАХОДИМ ПЕРЕСЕЧЕНИЕ
    # --------------------------------------------------------

    (

        x,
        y,
        slope_a,
        slope_b,
        slope_difference

    ) = find_intersection(

        curve_a,
        curve_b

    )


    # --------------------------------------------------------
    # ЛОГ
    # --------------------------------------------------------

    log.info("")

    log.info(
        "=" * 60
    )

    log.info(
        "ВЗАИМОДЕЙСТВИЕ"
    )

    log.info(
        "=" * 60
    )


    log.info(

        f"{curve_a.name} × "
        f"{curve_b.name}"

    )


    log.info(

        f"X = {x:.8f}"

    )


    log.info(

        f"Y = {y:.8f}"

    )


    log.info(

        f"Наклон "
        f"{curve_a.name}: "
        f"{slope_a:.8f}"

    )


    log.info(

        f"Наклон "
        f"{curve_b.name}: "
        f"{slope_b:.8f}"

    )


    log.info(

        f"Разница наклонов: "
        f"{slope_difference:.8f}"

    )


    # ========================================================
    # СИЛА ВЗАИМОДЕЙСТВИЯ
    # ========================================================

    interaction_strength = np.tanh(

        slope_difference

    )


    log.info(

        f"Сила взаимодействия: "
        f"{interaction_strength:.8f}"

    )


    # ========================================================
    # СОСТОЯНИЯ
    # ========================================================

    state_a = curve_a.state()

    state_b = curve_b.state()


    log.info("")

    log.info(

        f"Состояние "
        f"{curve_a.name}: "
        f"{state_a}"

    )


    log.info(

        f"Состояние "
        f"{curve_b.name}: "
        f"{state_b}"

    )


    # ========================================================
    # БАЗОВОЕ СМЕШИВАНИЕ
    # ========================================================

    base_state = (

        state_a
        +
        state_b

    ) / 2


    # ========================================================
    # ВЛИЯНИЕ ПЕРЕСЕЧЕНИЯ
    # ========================================================

    intersection_effect = np.array([

        # Влияние координаты Y
        y * 0.1,


        # Влияние силы
        interaction_strength * 0.1,


        # Влияние координаты X
        x * 0.05,


        # Влияние наклонов
        slope_difference * 0.01

    ])


    # ========================================================
    # НОВОЕ СОСТОЯНИЕ
    # ========================================================

    new_state = (

        base_state
        +
        intersection_effect

    )


    # ========================================================
    # ОГРАНИЧЕНИЯ
    # ========================================================

    new_state[0] = max(

        0.01,
        new_state[0]

    )


    new_state[1] = max(

        0.01,
        new_state[1]

    )


    # ========================================================
    # НОВАЯ ТРАЕКТОРИЯ
    # ========================================================

    new_curve = Trajectory(

        amplitude=new_state[0],

        frequency=new_state[1],

        phase=new_state[2],

        velocity=new_state[3],

        name=new_name

    )


    # ========================================================
    # ЛОГ НОВОЙ ТРАЕКТОРИИ
    # ========================================================

    log.info("")

    log.info(

        "НОВАЯ ТРАЕКТОРИЯ"

    )


    log.info(

        f"{new_name}: "

        f"A={new_curve.amplitude:.8f}, "

        f"F={new_curve.frequency:.8f}, "

        f"P={new_curve.phase:.8f}, "

        f"V={new_curve.velocity:.8f}"

    )


    return new_curve


# ============================================================
# ТЕСТ ПОВТОРЯЕМОСТИ
# ============================================================

def test_repeatability(

    curve_a,
    curve_b

):


    log.info("")

    log.info(
        "#" * 60
    )

    log.info(

        "ТЕСТ ПОВТОРЯЕМОСТИ"

    )

    log.info(
        "#" * 60
    )


    # Первый запуск
    result_1 = interact(

        curve_a,
        curve_b,
        "TEST_1"

    )


    # Второй запуск
    result_2 = interact(

        curve_a,
        curve_b,
        "TEST_2"

    )


    # Разница состояний
    difference = np.linalg.norm(

        result_1.state()
        -
        result_2.state()

    )


    log.info("")

    log.info(

        "РАЗНИЦА МЕЖДУ РЕЗУЛЬТАТАМИ: "

        f"{difference:.12f}"

    )


    if difference < 1e-10:

        log.info(

            "РЕЗУЛЬТАТ ДЕТЕРМИНИРОВАН"

        )

    else:

        log.info(

            "РЕЗУЛЬТАТ НЕ ДЕТЕРМИНИРОВАН"

        )


# ============================================================
# ТЕСТ ПОРЯДКА ВЗАИМОДЕЙСТВИЙ
# ============================================================

def test_order(

    A,
    B,
    C

):


    log.info("")

    log.info(
        "#" * 60
    )

    log.info(

        "ТЕСТ ПОРЯДКА ВЗАИМОДЕЙСТВИЙ"

    )

    log.info(
        "#" * 60
    )


    # ========================================================
    # ВАРИАНТ 1
    #
    # (A + B) + C
    # ========================================================

    AB = interact(

        A,
        B,
        "AB"

    )


    ABC_1 = interact(

        AB,
        C,
        "ABC_1"

    )


    # ========================================================
    # ВАРИАНТ 2
    #
    # A + (B + C)
    # ========================================================

    BC = interact(

        B,
        C,
        "BC"

    )


    ABC_2 = interact(

        A,
        BC,
        "ABC_2"

    )


    # ========================================================
    # СРАВНЕНИЕ
    # ========================================================

    state_1 = ABC_1.state()

    state_2 = ABC_2.state()


    difference = np.linalg.norm(

        state_1
        -
        state_2

    )


    log.info("")

    log.info(

        "(A + B) + C:"

    )


    log.info(

        f"{state_1}"

    )


    log.info("")

    log.info(

        "A + (B + C):"

    )


    log.info(

        f"{state_2}"

    )


    log.info("")

    log.info(

        f"РАЗНИЦА: "
        f"{difference:.12f}"

    )


    if difference < 1e-10:

        log.info("")

        log.info(

            "ПОРЯДОК НЕ ИМЕЕТ ЗНАЧЕНИЯ"

        )

    else:

        log.info("")

        log.info(

            "ПОРЯДОК ВЗАИМОДЕЙСТВИЙ "
            "ИМЕЕТ ЗНАЧЕНИЕ"

        )


# ============================================================
# СОЗДАЁМ ИСХОДНЫЕ ТРАЕКТОРИИ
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


D = Trajectory(

    amplitude=1.2,

    frequency=1.2,

    phase=3.0,

    velocity=0.15,

    name="D"

)


# ============================================================
# ЗАПУСК ТЕСТА ПОВТОРЯЕМОСТИ
# ============================================================

test_repeatability(

    A,
    B

)


# ============================================================
# ДОПОЛНИТЕЛЬНЫЙ ТЕСТ
# ============================================================

test_repeatability(

    A,
    C

)


# ============================================================
# ТЕСТ ПОРЯДКА
# ============================================================

test_order(

    A,
    B,
    C

)


# ============================================================
# ЦЕПОЧКА ВЗАИМОДЕЙСТВИЙ
# ============================================================

log.info("")

log.info(
    "#" * 60
)

log.info(

    "ЦЕПОЧКА ВЗАИМОДЕЙСТВИЙ"

)

log.info(

    "#" * 60
)


E = interact(

    A,
    B,
    "E"

)


F = interact(

    E,
    C,
    "F"

)


G = interact(

    F,
    D,
    "G"

)


# ============================================================
# ФИНАЛЬНЫЙ РЕЗУЛЬТАТ
# ============================================================

log.info("")

log.info(
    "#" * 60
)

log.info(

    "ФИНАЛЬНАЯ ТРАЕКТОРИЯ"

)

log.info(
    "#" * 60
)


log.info(

    f"{G.name}: "

    f"A={G.amplitude:.8f}, "

    f"F={G.frequency:.8f}, "

    f"P={G.phase:.8f}, "

    f"V={G.velocity:.8f}"

)