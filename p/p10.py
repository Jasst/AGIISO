import numpy as np
import random
import logging
from dataclasses import dataclass

# ============================================================
# НАСТРОЙКИ ЭКСПЕРИМЕНТА
# ============================================================

MAX_CURVES = 300          # лимит траекторий
STEPS = 100               # количество шагов эволюции
DISTANCE_EPS = 1e-5       # порог уникальности состояний
X_MIN = 0.0
X_MAX = 20.0
GRID_POINTS = 20000       # точек для поиска пересечений

# Для воспроизводимости
random.seed(42)

# Настройка логирования (вместо print)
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

    def __init__(self, amplitude, frequency, phase, velocity, name=""):
        self.amplitude = amplitude
        self.frequency = frequency
        self.phase = phase
        self.velocity = velocity

        if name:
            self.name = name
        else:
            Trajectory.counter += 1
            self.name = f"T{Trajectory.counter}"

    def value(self, x):
        return self.amplitude * np.sin(self.frequency * x + self.phase)

    def slope(self, x):
        return self.amplitude * self.frequency * np.cos(self.frequency * x + self.phase)

    def state(self):
        return np.array([self.amplitude, self.frequency, self.phase, self.velocity], dtype=float)

    def __str__(self):
        return (f"{self.name}: A={self.amplitude:.6f}, F={self.frequency:.6f}, "
                f"P={self.phase:.6f}, V={self.velocity:.6f}")


# ============================================================
# ПОИСК ВСЕХ ПЕРЕСЕЧЕНИЙ (с учётом касаний)
# ============================================================

def find_all_intersections(curve_a, curve_b):
    x = np.linspace(X_MIN, X_MAX, GRID_POINTS)
    difference = curve_a.value(x) - curve_b.value(x)

    intersections = []

    # Проход по сетке для поиска смены знака
    for i in range(len(x) - 1):
        x1, x2 = x[i], x[i + 1]
        y1, y2 = difference[i], difference[i + 1]

        if y1 * y2 < 0:   # есть корень
            # Линейная интерполяция для уточнения
            inter_x = x1 + (-y1 / (y2 - y1)) * (x2 - x1)

            # Проверка дубликатов (близкие по x)
            if (not intersections) or (abs(inter_x - intersections[-1]["x"]) > 1e-4):
                y = curve_a.value(inter_x)
                slope_a = curve_a.slope(inter_x)
                slope_b = curve_b.slope(inter_x)
                error = abs(curve_a.value(inter_x) - curve_b.value(inter_x))

                intersections.append({
                    "x": inter_x,
                    "y": y,
                    "slope_a": slope_a,
                    "slope_b": slope_b,
                    "error": error
                })

    # Дополнительная проверка на касания (где разность близка к нулю, но знак не меняется)
    # Ищем точки, где |difference| < 1e-6 и производная разности близка к нулю
    # (упрощённо – можно пропустить для производительности)
    # Здесь для полноты добавим простой проход:
    for i in range(len(x)):
        if abs(difference[i]) < 1e-6:
            # Проверяем, не добавлена ли уже точка рядом
            if (not intersections) or (abs(x[i] - intersections[-1]["x"]) > 1e-4):
                y = curve_a.value(x[i])
                slope_a = curve_a.slope(x[i])
                slope_b = curve_b.slope(x[i])
                # Проверка: если наклоны почти равны – это касание
                if abs(slope_a - slope_b) < 1e-6:
                    intersections.append({
                        "x": x[i],
                        "y": y,
                        "slope_a": slope_a,
                        "slope_b": slope_b,
                        "error": 0.0
                    })

    return intersections


# ============================================================
# СОЗДАНИЕ НОВОЙ ТРАЕКТОРИИ (исправлено)
# ============================================================

def create_child(curve_a, curve_b, intersection):
    state_a = curve_a.state()
    state_b = curve_b.state()
    average_state = (state_a + state_b) / 2.0

    x = intersection["x"]
    y = intersection["y"]
    slope_a = intersection["slope_a"]
    slope_b = intersection["slope_b"]
    slope_difference = abs(slope_a - slope_b)

    # НОРМАЛИЗОВАННАЯ СИЛА (как в p6)
    interaction_strength = np.tanh(slope_difference)

    # Влияние пересечения (коэффициенты подобраны эмпирически)
    position_effect = np.array([
        x * 0.05,                     # влияние положения X на амплитуду
        interaction_strength * 0.1,   # влияние силы на частоту
        y * 0.05,                     # влияние Y на фазу
        interaction_strength * 0.02   # влияние силы на скорость
    ])

    new_state = average_state + position_effect

    # ОГРАНИЧЕНИЯ (амплитуда и частота не могут быть отрицательными или нулевыми)
    new_state[0] = max(0.01, new_state[0])
    new_state[1] = max(0.01, new_state[1])

    return Trajectory(new_state[0], new_state[1], new_state[2], new_state[3])


# ============================================================
# ПРОВЕРКА СУЩЕСТВУЮЩЕГО СОСТОЯНИЯ
# ============================================================

def find_existing_curve(new_curve, curves):
    new_state = new_curve.state()
    for curve in curves:
        distance = np.linalg.norm(new_state - curve.state())
        if distance < DISTANCE_EPS:
            return True, curve, distance
    return False, None, None


# ============================================================
# ВЗАИМОДЕЙСТВИЕ (все пересечения)
# ============================================================

def interact_all_intersections(curve_a, curve_b):
    intersections = find_all_intersections(curve_a, curve_b)
    children = []
    for inter in intersections:
        children.append(create_child(curve_a, curve_b, inter))
    return intersections, children


# ============================================================
# ИСХОДНЫЕ ТРАЕКТОРИИ
# ============================================================

A = Trajectory(1.0, 1.0, 0.0, 0.1, "A")
B = Trajectory(1.5, 1.5, 1.0, 0.2, "B")
C = Trajectory(0.8, 0.7, 2.0, 0.3, "C")
D = Trajectory(1.2, 1.2, 3.0, 0.15, "D")

all_curves = [A, B, C, D]

# ============================================================
# СТАТИСТИКА
# ============================================================

total_interactions = 0
total_intersections = 0
total_new_states = 0
total_duplicates = 0


# ============================================================
# ГЛАВНЫЙ ЦИКЛ ЭВОЛЮЦИИ
# ============================================================

for step in range(STEPS):
    log.info("")
    log.info("#" * 70)
    log.info(f"ШАГ ЭВОЛЮЦИИ {step + 1}")
    log.info("#" * 70)
    log.info(f"Количество траекторий: {len(all_curves)}")

    if len(all_curves) >= MAX_CURVES:
        log.info("ДОСТИГНУТ ЛИМИТ ТРАЕКТОРИЙ")
        break

    # Выбираем две разные случайные траектории
    curve_a, curve_b = random.sample(all_curves, 2)
    log.info(f"ВЫБРАНО ВЗАИМОДЕЙСТВИЕ: {curve_a.name} × {curve_b.name}")

    intersections, children = interact_all_intersections(curve_a, curve_b)
    total_interactions += 1
    total_intersections += len(intersections)
    log.info(f"НАЙДЕНО ПЕРЕСЕЧЕНИЙ: {len(intersections)}")

    for idx, child in enumerate(children):
        inter = intersections[idx]
        log.info("")
        log.info(f"ПЕРЕСЕЧЕНИЕ #{idx + 1}: X={inter['x']:.6f}, Y={inter['y']:.6f}")
        log.info(f"НОВАЯ ТРАЕКТОРИЯ: {child}")

        exists, existing, dist = find_existing_curve(child, all_curves)
        if exists:
            total_duplicates += 1
            log.info(f"СОСТОЯНИЕ УЖЕ СУЩЕСТВУЕТ (ближайшая: {existing.name}, расстояние: {dist:.2e})")
        else:
            all_curves.append(child)
            total_new_states += 1
            log.info(f"НОВОЕ УНИКАЛЬНОЕ СОСТОЯНИЕ, всего траекторий: {len(all_curves)}")

        if len(all_curves) >= MAX_CURVES:
            log.info("ДОСТИГНУТ MAX_CURVES")
            break

    if len(all_curves) >= MAX_CURVES:
        break


# ============================================================
# ФИНАЛЬНАЯ СИСТЕМА
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ФИНАЛЬНАЯ СИСТЕМА")
log.info("#" * 70)
log.info(f"Количество траекторий: {len(all_curves)}")
for curve in all_curves:
    log.info(str(curve))


# ============================================================
# СТАТИСТИКА
# ============================================================

log.info("")
log.info("#" * 70)
log.info("СТАТИСТИКА ЭВОЛЮЦИИ")
log.info("#" * 70)
log.info(f"Всего взаимодействий: {total_interactions}")
log.info(f"Всего найдено пересечений: {total_intersections}")
log.info(f"Новых уникальных состояний: {total_new_states}")
log.info(f"Повторных состояний: {total_duplicates}")


# ============================================================
# ВЫВОД
# ============================================================

log.info("")
log.info("#" * 70)
log.info("ВЫВОД")
log.info("#" * 70)
if len(all_curves) >= MAX_CURVES:
    log.info("СИСТЕМА ПРОДОЛЖАЕТ ПОРОЖДАТЬ НОВЫЕ СОСТОЯНИЯ")
    log.info("ДОСТИГНУТ ЛИМИТ MAX_CURVES")
    log.info("Это означает, что за данный эксперимент система не продемонстрировала насыщение")
else:
    log.info("СИСТЕМА НЕ ДОСТИГЛА ЛИМИТА")
    log.info("Нужно увеличить количество шагов и повторить эксперимент")