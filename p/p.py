import numpy as np
import matplotlib.pyplot as plt
import logging


# =====================================================
# ЛОГИРОВАНИЕ
# =====================================================

logging.basicConfig(
    filename="trajectory_log.txt",
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    encoding="utf-8"
)

logger = logging.getLogger()


def log(message):
    print(message)
    logger.info(message)


# =====================================================
# ТРАЕКТОРИЯ
# =====================================================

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

    # ---------------------------------------------
    # ФУНКЦИЯ КРИВОЙ
    # ---------------------------------------------

    def value(self, x):

        return (
            self.amplitude *
            np.sin(
                self.frequency * x
                + self.phase
            )
        )

    # ---------------------------------------------
    # ПРОИЗВОДНАЯ
    # ---------------------------------------------
    #
    # Производная показывает наклон кривой.
    #
    # Чем больше значение,
    # тем круче кривая идёт вверх.
    #
    # Чем меньше,
    # тем круче идёт вниз.
    #

    def slope(self, x):

        return (
            self.amplitude *
            self.frequency *
            np.cos(
                self.frequency * x
                + self.phase
            )
        )

    # ---------------------------------------------
    # СОСТОЯНИЕ ТРАЕКТОРИИ
    # ---------------------------------------------

    def parameters(self):

        return np.array([
            self.amplitude,
            self.frequency,
            self.phase,
            self.velocity
        ])

    # ---------------------------------------------
    # ОПИСАНИЕ
    # ---------------------------------------------

    def describe(self):

        return (
            f"{self.name}: "
            f"amplitude={self.amplitude:.6f}, "
            f"frequency={self.frequency:.6f}, "
            f"phase={self.phase:.6f}, "
            f"velocity={self.velocity:.6f}"
        )


# =====================================================
# ПОИСК НАСТОЯЩЕГО ПЕРЕСЕЧЕНИЯ
# =====================================================

def find_real_intersection(
    curve_a,
    curve_b,
    x
):

    y_a = curve_a.value(x)

    y_b = curve_b.value(x)

    difference = y_a - y_b


    # ---------------------------------------------
    # ИЩЕМ МОМЕНТ, ГДЕ РАЗНОСТЬ МЕНЯЕТ ЗНАК
    # ---------------------------------------------

    crossing_indices = np.where(

        difference[:-1] *
        difference[1:] < 0

    )[0]


    # Если пересечений нет
    if len(crossing_indices) == 0:

        log(
            f"ПЕРЕСЕЧЕНИЕ НЕ НАЙДЕНО: "
            f"{curve_a.name} × {curve_b.name}"
        )

        return None


    # Берём первое пересечение
    index = crossing_indices[0]


    # ---------------------------------------------
    # ЛИНЕЙНАЯ ИНТЕРПОЛЯЦИЯ
    # ---------------------------------------------
    #
    # Уточняем положение точки пересечения
    #

    x1 = x[index]

    x2 = x[index + 1]

    d1 = difference[index]

    d2 = difference[index + 1]


    intersection_x = (

        x1
        - d1 *
        (x2 - x1)
        /
        (d2 - d1)

    )


    intersection_y = (

        curve_a.value(
            intersection_x
        )

        +

        curve_b.value(
            intersection_x
        )

    ) / 2


    # ---------------------------------------------
    # УГЛЫ / НАКЛОНЫ В ТОЧКЕ ВСТРЕЧИ
    # ---------------------------------------------

    slope_a = curve_a.slope(
        intersection_x
    )

    slope_b = curve_b.slope(
        intersection_x
    )


    log("")
    log("============================================")
    log("НАСТОЯЩЕЕ ПЕРЕСЕЧЕНИЕ")
    log("============================================")

    log(
        f"{curve_a.name} × {curve_b.name}"
    )

    log(
        f"X = {intersection_x:.6f}"
    )

    log(
        f"Y = {intersection_y:.6f}"
    )

    log(
        f"Наклон {curve_a.name}: "
        f"{slope_a:.6f}"
    )

    log(
        f"Наклон {curve_b.name}: "
        f"{slope_b:.6f}"
    )

    log(
        f"Разница наклонов: "
        f"{abs(slope_a - slope_b):.6f}"
    )


    return {

        "x": intersection_x,

        "y": intersection_y,

        "slope_a": slope_a,

        "slope_b": slope_b

    }


# =====================================================
# ОПЕРАТОР ВЗАИМОДЕЙСТВИЯ
# =====================================================

def interact(

    curve_a,

    curve_b,

    intersection,

    new_name

):

    log("")
    log("============================================")
    log("РОЖДЕНИЕ НОВОЙ ТРАЕКТОРИИ")
    log("============================================")


    # ---------------------------------------------
    # СОСТОЯНИЯ
    # ---------------------------------------------

    state_a = curve_a.parameters()

    state_b = curve_b.parameters()


    log(
        f"Состояние {curve_a.name}: "
        f"{state_a}"
    )

    log(
        f"Состояние {curve_b.name}: "
        f"{state_b}"
    )


    # ---------------------------------------------
    # ТОЧКА ПЕРЕСЕЧЕНИЯ
    # ---------------------------------------------

    x_cross = intersection["x"]

    y_cross = intersection["y"]


    slope_a = intersection["slope_a"]

    slope_b = intersection["slope_b"]


    # ---------------------------------------------
    # НОВОЕ СОСТОЯНИЕ
    # ---------------------------------------------
    #
    # ВАЖНО:
    #
    # Мы больше не используем
    #
    # new_state = (a + b) / 2
    #
    # напрямую.
    #
    # Теперь геометрия пересечения
    # влияет на рождение новой кривой.
    #


    # Амплитуда зависит от положения
    # точки пересечения

    new_amplitude = (

        (
            curve_a.amplitude
            +
            curve_b.amplitude
        ) / 2

        +

        y_cross * 0.1

    )


    # Частота зависит от разницы
    # наклонов двух кривых

    new_frequency = (

        (
            curve_a.frequency
            +
            curve_b.frequency
        ) / 2

        +

        abs(
            slope_a - slope_b
        ) * 0.05

    )


    # Фаза зависит от положения
    # пересечения на горизонтальной оси

    new_phase = (

        (
            curve_a.phase
            +
            curve_b.phase
        ) / 2

        +

        x_cross * 0.1

    )


    # Скорость зависит от геометрии
    # столкновения

    new_velocity = (

        (
            curve_a.velocity
            +
            curve_b.velocity
        ) / 2

        +

        (
            slope_a
            +
            slope_b
        ) * 0.01

    )


    # ---------------------------------------------
    # СОЗДАЁМ НОВУЮ КРИВУЮ
    # ---------------------------------------------

    new_curve = Trajectory(

        amplitude=new_amplitude,

        frequency=new_frequency,

        phase=new_phase,

        velocity=new_velocity,

        name=new_name

    )


    log("")
    log("НОВОЕ СОСТОЯНИЕ:")

    log(
        new_curve.describe()
    )


    return new_curve


# =====================================================
# СОЗДАЁМ ПРОСТРАНСТВО
# =====================================================

x = np.linspace(

    0,

    20,

    20000

)


# =====================================================
# СОЗДАЁМ A
# =====================================================

curve_a = Trajectory(

    amplitude=1.0,

    frequency=1.0,

    phase=0.0,

    velocity=0.1,

    name="A"

)


# =====================================================
# СОЗДАЁМ B
# =====================================================

curve_b = Trajectory(

    amplitude=1.5,

    frequency=1.5,

    phase=1.0,

    velocity=0.2,

    name="B"

)


# =====================================================
# A + B → C
# =====================================================

intersection_ab = find_real_intersection(

    curve_a,

    curve_b,

    x

)


if intersection_ab is not None:

    curve_c = interact(

        curve_a,

        curve_b,

        intersection_ab,

        "C"

    )


# =====================================================
# СОЗДАЁМ D
# =====================================================

curve_d = Trajectory(

    amplitude=0.8,

    frequency=0.7,

    phase=2.0,

    velocity=0.3,

    name="D"

)


# =====================================================
# C + D → E
# =====================================================

intersection_cd = find_real_intersection(

    curve_c,

    curve_d,

    x

)


if intersection_cd is not None:

    curve_e = interact(

        curve_c,

        curve_d,

        intersection_cd,

        "E"

    )


# =====================================================
# ЛОГ ФИНАЛЬНОЙ СИСТЕМЫ
# =====================================================

log("")
log("")
log("============================================")
log("ФИНАЛЬНАЯ СИСТЕМА")
log("============================================")

log(curve_a.describe())

log(curve_b.describe())

log(curve_c.describe())

log(curve_d.describe())

if intersection_cd is not None:

    log(curve_e.describe())


# =====================================================
# ВИЗУАЛИЗАЦИЯ
# =====================================================

plt.figure(

    figsize=(14, 8)

)


plt.plot(

    x,

    curve_a.value(x),

    label="A"

)


plt.plot(

    x,

    curve_b.value(x),

    label="B"

)


plt.plot(

    x,

    curve_c.value(x),

    label="C = A × B"

)


plt.plot(

    x,

    curve_d.value(x),

    label="D"

)


if intersection_cd is not None:

    plt.plot(

        x,

        curve_e.value(x),

        label="E = C × D"

    )


# Показываем точку A × B

if intersection_ab is not None:

    plt.scatter(

        intersection_ab["x"],

        intersection_ab["y"],

        s=120,

        label="A × B"

    )


# Показываем точку C × D

if intersection_cd is not None:

    plt.scatter(

        intersection_cd["x"],

        intersection_cd["y"],

        s=120,

        label="C × D"

    )


plt.axhline(

    0,

    linewidth=0.5

)


plt.grid(True)

plt.legend()

plt.title(

    "Динамическая система взаимодействующих траекторий"

)


plt.xlabel(

    "Пространственная координата X"

)


plt.ylabel(

    "Состояние Y"

)


plt.show()