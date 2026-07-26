import numpy as np
import matplotlib.pyplot as plt
import logging


# =====================================================
# ЛОГИРОВАНИЕ
# =====================================================

logging.basicConfig(
    filename="dynamic_trajectory_log.txt",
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
        name
    ):

        self.amplitude = amplitude
        self.frequency = frequency
        self.phase = phase
        self.velocity = velocity
        self.name = name

    # ---------------------------------------------
    # КРИВАЯ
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
    # НАКЛОН
    # ---------------------------------------------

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
    # СОСТОЯНИЕ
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
            f"A={self.amplitude:.5f}, "
            f"F={self.frequency:.5f}, "
            f"P={self.phase:.5f}, "
            f"V={self.velocity:.5f}"
        )


# =====================================================
# ПОИСК ВСЕХ ПЕРЕСЕЧЕНИЙ
# =====================================================

def find_intersections(
    curve_a,
    curve_b,
    x
):

    y_a = curve_a.value(x)

    y_b = curve_b.value(x)

    difference = y_a - y_b


    # Места, где разность меняет знак
    indices = np.where(

        difference[:-1] *
        difference[1:] < 0

    )[0]


    intersections = []


    for index in indices:

        x1 = x[index]

        x2 = x[index + 1]

        d1 = difference[index]

        d2 = difference[index + 1]


        # Уточнение точки пересечения

        intersection_x = (

            x1
            -
            d1 *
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


        slope_a = curve_a.slope(
            intersection_x
        )


        slope_b = curve_b.slope(
            intersection_x
        )


        intersections.append({

            "x": intersection_x,

            "y": intersection_y,

            "slope_a": slope_a,

            "slope_b": slope_b

        })


    return intersections


# =====================================================
# СОЗДАНИЕ НОВОЙ ТРАЕКТОРИИ
# =====================================================

def create_child(

    curve_a,

    curve_b,

    intersection,

    child_name

):

    x_cross = intersection["x"]

    y_cross = intersection["y"]

    slope_a = intersection["slope_a"]

    slope_b = intersection["slope_b"]


    # ---------------------------------------------
    # РАЗНИЦА НАКЛОНОВ
    # ---------------------------------------------

    slope_difference = abs(

        slope_a
        -
        slope_b

    )


    # ---------------------------------------------
    # НОВАЯ АМПЛИТУДА
    # ---------------------------------------------

    new_amplitude = (

        (
            curve_a.amplitude
            +
            curve_b.amplitude
        ) / 2

        +

        y_cross * 0.1

    )


    # ---------------------------------------------
    # НОВАЯ ЧАСТОТА
    # ---------------------------------------------

    new_frequency = (

        (
            curve_a.frequency
            +
            curve_b.frequency
        ) / 2

        +

        slope_difference * 0.05

    )


    # ---------------------------------------------
    # НОВАЯ ФАЗА
    # ---------------------------------------------

    new_phase = (

        (
            curve_a.phase
            +
            curve_b.phase
        ) / 2

        +

        x_cross * 0.1

    )


    # ---------------------------------------------
    # НОВАЯ СКОРОСТЬ
    # ---------------------------------------------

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


    return Trajectory(

        amplitude=new_amplitude,

        frequency=new_frequency,

        phase=new_phase,

        velocity=new_velocity,

        name=child_name

    )


# =====================================================
# ПОИСК ЛУЧШЕГО ВЗАИМОДЕЙСТВИЯ
# =====================================================

def find_best_interaction(

    trajectories,

    x

):

    best = None


    # Перебираем все пары

    for i in range(

        len(trajectories)

    ):

        for j in range(

            i + 1,

            len(trajectories)

        ):


            curve_a = trajectories[i]

            curve_b = trajectories[j]


            intersections = find_intersections(

                curve_a,

                curve_b,

                x

            )


            # Если пересечений нет

            if len(intersections) == 0:

                continue


            # Берём первое пересечение

            intersection = intersections[0]


            # Сила взаимодействия
            #
            # Чем сильнее отличаются наклоны,
            # тем сильнее событие

            interaction_strength = abs(

                intersection["slope_a"]

                -

                intersection["slope_b"]

            )


            if (

                best is None

                or

                interaction_strength
                >
                best["strength"]

            ):

                best = {

                    "curve_a": curve_a,

                    "curve_b": curve_b,

                    "intersection": intersection,

                    "strength": interaction_strength

                }


    return best


# =====================================================
# ИСХОДНЫЕ ТРАЕКТОРИИ
# =====================================================

trajectories = [

    Trajectory(

        amplitude=1.0,

        frequency=1.0,

        phase=0.0,

        velocity=0.1,

        name="A"

    ),

    Trajectory(

        amplitude=1.5,

        frequency=1.5,

        phase=1.0,

        velocity=0.2,

        name="B"

    ),

    Trajectory(

        amplitude=0.8,

        frequency=0.7,

        phase=2.0,

        velocity=0.3,

        name="C"

    ),

    Trajectory(

        amplitude=1.2,

        frequency=1.2,

        phase=3.0,

        velocity=0.15,

        name="D"

    )

]


# =====================================================
# ПРОСТРАНСТВО
# =====================================================

x = np.linspace(

    0,

    20,

    20000

)


# =====================================================
# ДИНАМИЧЕСКАЯ ЭВОЛЮЦИЯ
# =====================================================

NUMBER_OF_STEPS = 10


for step in range(

    NUMBER_OF_STEPS

):


    log("")

    log("============================================")

    log(

        f"ШАГ ЭВОЛЮЦИИ {step + 1}"

    )

    log("============================================")


    # ---------------------------------------------
    # ПОКАЗЫВАЕМ ТЕКУЩУЮ СИСТЕМУ
    # ---------------------------------------------

    log(

        f"Количество траекторий: "
        f"{len(trajectories)}"

    )


    for trajectory in trajectories:

        log(

            trajectory.describe()

        )


    # ---------------------------------------------
    # ИЩЕМ ЛУЧШЕЕ ВЗАИМОДЕЙСТВИЕ
    # ---------------------------------------------

    interaction = find_best_interaction(

        trajectories,

        x

    )


    # Если взаимодействий нет

    if interaction is None:

        log(

            "ВЗАИМОДЕЙСТВИЙ НЕ НАЙДЕНО"

        )

        break


    curve_a = interaction["curve_a"]

    curve_b = interaction["curve_b"]

    intersection = interaction["intersection"]

    strength = interaction["strength"]


    log("")

    log("ВЫБРАНО ВЗАИМОДЕЙСТВИЕ:")


    log(

        f"{curve_a.name} × "
        f"{curve_b.name}"

    )


    log(

        f"X = "
        f"{intersection['x']:.6f}"

    )


    log(

        f"Y = "
        f"{intersection['y']:.6f}"

    )


    log(

        f"СИЛА = "
        f"{strength:.6f}"

    )


    # ---------------------------------------------
    # РОЖДАЕМ НОВУЮ ТРАЕКТОРИЮ
    # ---------------------------------------------

    child_name = (

        f"T{len(trajectories)}"

    )


    child = create_child(

        curve_a,

        curve_b,

        intersection,

        child_name

    )


    log("")

    log(

        "РОЖДЕНА НОВАЯ ТРАЕКТОРИЯ:"

    )


    log(

        child.describe()

    )


    # ---------------------------------------------
    # ДОБАВЛЯЕМ ЕЁ В СИСТЕМУ
    # ---------------------------------------------

    trajectories.append(

        child

    )


# =====================================================
# ФИНАЛЬНЫЙ СОСТАВ
# =====================================================

log("")

log("============================================")

log("ФИНАЛЬНАЯ СИСТЕМА")

log("============================================")


for trajectory in trajectories:

    log(

        trajectory.describe()

    )


# =====================================================
# ВИЗУАЛИЗАЦИЯ
# =====================================================

plt.figure(

    figsize=(16, 10)

)


for trajectory in trajectories:

    plt.plot(

        x,

        trajectory.value(x),

        label=trajectory.name

    )


plt.axhline(

    0,

    linewidth=0.5

)


plt.grid(True)


plt.legend(

    ncol=2

)


plt.title(

    "Динамическая сеть взаимодействующих траекторий"

)


plt.xlabel(

    "X"

)


plt.ylabel(

    "Y"


)


plt.show()