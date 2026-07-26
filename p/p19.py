# -*- coding: utf-8 -*-
"""
P20: ЧЕСТНАЯ ПРОВЕРКА ПРЕДСТАВЛЕНИЯ (с учётом разбора P18)
============================================================
Исправлены все 6 проблем, найденных в разборе P18:

  1. Корреляция (cx*ny) заменена на расстояние + похожесть:
         D_i(x) = (1/2w) * ∫(curve_x(t) - node_i(t))^2 dt
         S_i(x) = exp(-D_i(x) / sigma)

  2. x больше НЕ влияет дважды. Теперь x кодируется ТОЛЬКО через
     амплитуду и фазу входной волны. Окно интегрирования ФИКСИРОВАНО
     (не сдвигается вместе с x) -- частота curve_x тоже фиксирована,
     так что нет нужды "гоняться" окном за меняющимся периодом.

  3. Сырое x убрано из признаков ПОЛНОСТЬЮ. Модель обязана
     извлекать всё из популяции.

  4. Pointwise и smoothed теперь используют ОДНУ И ТУ ЖЕ архитектуру:
     вектор из N чисел (по одному на узел), без агрегации в
     "среднее/std/top" -- разница только в способе вычисления
     самого числа на узел (точечная невязка vs оконное расстояние).

  5. (Адресность) Признак -- это вектор длины len(population),
     каждый элемент = отклик КОНКРЕТНОГО узла. Идентичность
     узлов не уничтожается агрегацией.

  6. Population строится независимо от задачи (это неизбежно в
     нынешней архитектуре и не чинится в этом файле -- это
     фиксируется как известное ограничение, а не скрывается).

Кроме того, добавлен ПРЕ-ТЕСТ, предложенный в разборе:
    прежде чем гонять readout, проверяем -- вообще ли
    представление ведёт себя разумно:

        x1 ≈ x2   =>  State(x1) ≈ State(x2)   (непрерывность)
        x1 far x2 =>  State(x1) far State(x2) (различимость)

    Если это не выполняется -- никакой readout не поможет,
    и дальше можно не тратить время на регрессию.
"""

import numpy as np

np.random.seed(42)

# ============================================================
# 1. БАЗОВЫЙ КЛАСС И ПОПУЛЯЦИЯ (не меняем -- фиксируем контекст)
# ============================================================

class Trajectory:
    counter = 0

    def __init__(self, amplitude, frequency, phase, velocity, name=""):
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
        return self.amplitude * np.sin(self.frequency * x + self.phase)

    def slope(self, x):
        return self.amplitude * self.frequency * np.cos(self.frequency * x + self.phase)

    def state(self):
        return np.array([self.amplitude, self.frequency, self.phase, self.velocity])


def find_intersections(a, b, x_grid):
    diff = a.value(x_grid) - b.value(x_grid)
    idx = np.where(diff[:-1] * diff[1:] < 0)[0]
    points = []
    for i in idx:
        x1, x2 = x_grid[i], x_grid[i + 1]
        d1, d2 = diff[i], diff[i + 1]
        xi = x1 - d1 * (x2 - x1) / (d2 - d1)
        yi = a.value(xi)
        points.append((xi, yi, a.slope(xi), b.slope(xi)))
    return points


def create_child(a, b, inter):
    xi, yi, sa, sb = inter
    sd = abs(sa - sb)
    strength = np.tanh(sd)
    base = (a.state() + b.state()) / 2
    effect = np.array([yi * 0.1, strength * 0.1, xi * 0.05, sd * 0.01])
    new_state = base + effect
    new_state[0] = max(0.01, new_state[0])
    new_state[1] = max(0.01, new_state[1])
    return Trajectory(*new_state)


def build_population(n_steps=150, max_size=120, x_grid=None, seed=42):
    # ПРИМЕЧАНИЕ (пункт 6 разбора): используется только первое
    # найденное пересечение (inters[0]), поэтому результат зависит
    # от направления сканирования x_grid. Это известное ограничение,
    # в этом файле НЕ исправляется -- population идентична P17/P18/P19
    # специально, чтобы менялась только читающая часть, а не то, что
    # мы читаем.
    rng = np.random.RandomState(seed)
    x_grid = x_grid if x_grid is not None else np.linspace(0, 20, 4000)

    pop = [
        Trajectory(1.0, 1.0, 0.0, 0.1, "A"),
        Trajectory(1.5, 1.5, 1.0, 0.2, "B"),
        Trajectory(0.8, 0.7, 2.0, 0.3, "C"),
        Trajectory(1.2, 1.2, 3.0, 0.15, "D"),
    ]
    memory = {}
    for step in range(n_steps):
        if len(pop) >= max_size:
            break
        i, j = rng.choice(len(pop), size=2, replace=False)
        a, b = pop[i], pop[j]
        inters = find_intersections(a, b, x_grid)
        if not inters:
            continue
        inter = inters[0]
        child = create_child(a, b, inter)
        key = tuple(sorted([a.name, b.name]))
        memory[key] = memory.get(key, 0) + 1
        dup = any(np.linalg.norm(child.state() - c.state()) < 1e-4 for c in pop)
        if not dup:
            pop.append(child)
    return pop, memory


# ============================================================
# 2. КОДИРОВАНИЕ ВХОДА -- x влияет ТОЛЬКО на входную волну,
#    один раз, монотонно. Никакого влияния на область измерения.
# ============================================================

def encode_input(x):
    return Trajectory(amplitude=1.0 + 0.3 * x, frequency=1.0, phase=0.1 * x, velocity=0.0, name="X")

# ФИКСИРОВАННОЕ окно измерения -- не зависит от x
EVAL_WINDOW = np.linspace(0.0, 12.0, 400)


# ============================================================
# 3. ДВА СПОСОБА ПОЛУЧИТЬ ОТКЛИК УЗЛА -- ОДНА АРХИТЕКТУРА
# ============================================================

SIGMA = 1.0  # масштаб для similarity в сглаженном варианте

def node_response_pointwise(curve_x, node):
    """Точечная невязка в ОДНОЙ фиксированной точке (t=0)."""
    return curve_x.value(0.0) - node.value(0.0)

def node_response_smoothed(curve_x, node):
    """Оконное расстояние -> похожесть, окно ФИКСИРОВАНО (не едет за x)."""
    cx = curve_x.value(EVAL_WINDOW)
    ny = node.value(EVAL_WINDOW)
    d = np.trapezoid((cx - ny) ** 2, EVAL_WINDOW) / (EVAL_WINDOW[-1] - EVAL_WINDOW[0])
    return np.exp(-d / SIGMA)


def state_vector(x, population, response_fn):
    """
    Вектор длины len(population): один отклик на узел.
    Никакой агрегации, никакой примеси сырого x.
    """
    curve_x = encode_input(x)
    return np.array([response_fn(curve_x, node) for node in population])


# ============================================================
# 4. ПРЕ-ТЕСТ: устойчиво ли представление?
# ============================================================
#
#   x1 ≈ x2   =>  ||State(x1) - State(x2)|| МАЛО
#   |x1-x2| большое  =>  ||State(x1) - State(x2)|| БОЛЬШОЕ
#
# Проверяем через корреляцию |Δx| и ||ΔState||.
# Хорошее представление: сильная положительная монотонная связь.
# ============================================================

def representation_consistency_test(population, response_fn, name):
    rng = np.random.RandomState(7)
    xs = np.sort(rng.uniform(-6, 6, 60))

    states = np.array([state_vector(x, population, response_fn) for x in xs])

    dx_list, dstate_list = [], []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            dx_list.append(abs(xs[i] - xs[j]))
            dstate_list.append(np.linalg.norm(states[i] - states[j]))

    dx_arr = np.array(dx_list)
    dstate_arr = np.array(dstate_list)

    corr = np.corrcoef(dx_arr, dstate_arr)[0, 1]

    # локальная проверка: для близких x (|Δx|<0.1) насколько мало ||ΔState||
    close_mask = dx_arr < 0.1
    far_mask = dx_arr > 5.0

    close_dstate = dstate_arr[close_mask].mean() if close_mask.any() else float("nan")
    far_dstate = dstate_arr[far_mask].mean() if far_mask.any() else float("nan")

    print(f"\n--- Тест устойчивости представления: {name} ---")
    print(f"  Корреляция |Δx| и ||ΔState||           : {corr:.4f}")
    print(f"  Среднее ||ΔState|| для близких x (Δx<0.1) : {close_dstate:.5f}")
    print(f"  Среднее ||ΔState|| для далёких x (Δx>5)   : {far_dstate:.5f}")

    if corr > 0.5 and close_dstate < far_dstate * 0.3:
        verdict = "ПРЕДСТАВЛЕНИЕ ВЕДЁТ СЕБЯ РАЗУМНО (непрерывно и различимо)"
    elif corr < 0.15:
        verdict = "ПРЕДСТАВЛЕНИЕ ПРАКТИЧЕСКИ ХАОТИЧНО (нет связи x и State)"
    else:
        verdict = "ПРЕДСТАВЛЕНИЕ ЧАСТИЧНО СВЯЗНО, НО НЕНАДЁЖНО"

    print(f"  ВЫВОД: {verdict}")
    return corr, close_dstate, far_dstate


# ============================================================
# 5. READOUT: ridge-регрессия (т.к. признаков может быть больше,
#    чем обучающих точек -- обычный МНК переобучится тривиально)
# ============================================================

def fit_ridge(F, y, alpha=1.0):
    F1 = np.hstack([F, np.ones((F.shape[0], 1))])
    n_features = F1.shape[1]
    I = np.eye(n_features)
    I[-1, -1] = 0.0  # не регуляризуем смещение
    w = np.linalg.solve(F1.T @ F1 + alpha * I, F1.T @ y)
    return w

def predict_ridge(F, w):
    F1 = np.hstack([F, np.ones((F.shape[0], 1))])
    return F1 @ w

def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))

def fit_poly_baseline(x, y, degree):
    return np.polyfit(x, y, degree)

def predict_poly(x, coeffs):
    return np.polyval(coeffs, x)


# ============================================================
# 6. ЗАДАЧИ
# ============================================================

def task_linear(x, noise=0.05, rng=None):
    base = 2 * x + 1
    if noise and rng is not None:
        base = base + rng.normal(0, noise, size=np.shape(x))
    return base

def task_periodic(x, noise=0.05, rng=None):
    base = np.sin(x) + 0.3 * x
    if noise and rng is not None:
        base = base + rng.normal(0, noise, size=np.shape(x))
    return base


def run_comparison(task_fn, task_name, population):
    rng = np.random.RandomState(1)
    x_train = np.linspace(-4, 4, 40)
    x_extrap = np.linspace(4.5, 8, 25)

    y_train = task_fn(x_train, rng=rng)
    y_extrap = task_fn(x_extrap, noise=0.0, rng=None)

    print(f"\n{'='*70}\nЗАДАЧА: {task_name}\n{'='*70}")

    results = {}
    for name, fn in [("pointwise", node_response_pointwise),
                      ("smoothed", node_response_smoothed)]:
        F_train = np.array([state_vector(x, population, fn) for x in x_train])
        F_extrap = np.array([state_vector(x, population, fn) for x in x_extrap])

        w = fit_ridge(F_train, y_train, alpha=5.0)
        pred_train = predict_ridge(F_train, w)
        pred_extrap = predict_ridge(F_extrap, w)

        train_mse = mse(y_train, pred_train)
        extrap_mse = mse(y_extrap, pred_extrap)
        results[name] = {"train": train_mse, "extrap": extrap_mse}
        print(f"  {name:10s} (только популяция, ridge): train MSE = {train_mse:.5f}   extrap MSE = {extrap_mse:.5f}")

    lin_coeffs = fit_poly_baseline(x_train, y_train, 1)
    quad_coeffs = fit_poly_baseline(x_train, y_train, 2)
    const = y_train.mean()

    results["linear baseline"] = {
        "train": mse(y_train, predict_poly(x_train, lin_coeffs)),
        "extrap": mse(y_extrap, predict_poly(x_extrap, lin_coeffs)),
    }
    results["constant baseline"] = {
        "train": mse(y_train, np.full_like(y_train, const)),
        "extrap": mse(y_extrap, np.full_like(y_extrap, const)),
    }
    print(f"  {'linear':10s} baseline (видит x)         : train MSE = {results['linear baseline']['train']:.5f}   extrap MSE = {results['linear baseline']['extrap']:.5f}")
    print(f"  {'constant':10s} baseline                   : train MSE = {results['constant baseline']['train']:.5f}   extrap MSE = {results['constant baseline']['extrap']:.5f}")

    return results


# ============================================================
# ГЛАВНЫЙ ЗАПУСК
# ============================================================

if __name__ == "__main__":

    x_grid = np.linspace(-10, 10, 6000)
    print("Строим популяцию (та же самая, что в P17/P18/P19)...")
    population, memory = build_population(n_steps=150, max_size=120, x_grid=x_grid)
    print(f"Популяция: {len(population)} узлов, {len(memory)} связей")

    print("\n" + "#" * 70)
    print("ШАГ 1: ПРЕ-ТЕСТ УСТОЙЧИВОСТИ ПРЕДСТАВЛЕНИЯ (до всякой регрессии)")
    print("#" * 70)

    representation_consistency_test(population, node_response_pointwise, "pointwise")
    representation_consistency_test(population, node_response_smoothed, "smoothed")

    print("\n" + "#" * 70)
    print("ШАГ 2: ЕСЛИ ПРЕДСТАВЛЕНИЕ ХОТЬ КАК-ТО СВЯЗНО -- ПРОБУЕМ READOUT")
    print("#" * 70)

    run_comparison(task_linear, "y = 2x + 1", population)
    run_comparison(task_periodic, "y = sin(x) + 0.3x", population)