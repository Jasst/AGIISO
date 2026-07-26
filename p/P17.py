# -*- coding: utf-8 -*-
"""
P17: ЗАКРЫВАЮЩИЙ ЭКСПЕРИМЕНТ
============================================================
Вопрос, который мы проверяем (честно, без предвзятости):

    Даёт ли механизм "траектории + пересечения + память"
    (p.py ... P16.py) РЕАЛЬНОЕ предсказательное преимущество
    над тривиальными базовыми методами?

    Или же вся конструкция — это просто генератор
    разнообразных чисел, который выглядит сложно,
    но не несёт вычислительной пользы?

Это единственный тип эксперимента, который может закрыть
вопрос "имеет ли идея право на жизнь" — не рассуждение,
а сравнение с baseline на задаче предсказания.

Дизайн:
  1. Строим популяцию траекторий тем же способом, что и в p10-p16
     (эволюция через пересечения + память).
  2. Каждое входное число x кодируем как ещё одну траекторию.
  3. "Читаем" популяцию: считаем пересечения curve_x со всеми
     узлами популяции -> получаем ФИКСИРОВАННЫЙ вектор признаков
     (не зависит от размера популяции).
  4. Обучаем ЛИНЕЙНЫЙ readout поверх этих признаков (это единственная
     часть, которая реально "учится" в смысле минимизации ошибки).
  5. Сравниваем с baseline-ами:
       - constant  (просто среднее y)
       - linear    (y = a*x + b)
       - quadratic (y = a*x^2 + b*x + c)
  6. Смотрим на train / interpolation-test / extrapolation-test.

Если признаки системы не дают преимущества над linear/quadratic
regression -- значит вся "динамическая память" не создаёт полезного
представления для предсказания, и это надо прямо сказать.
"""

import numpy as np

np.random.seed(42)

# ============================================================
# 1. БАЗОВЫЙ КЛАСС (как в p10-p16, без изменений в физике)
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


# ============================================================
# 2. СТРОИМ ПОПУЛЯЦИЮ (та же эволюция, что и в p10/p11)
# ============================================================

def build_population(n_steps=150, max_size=120, x_grid=None, seed=42):
    rng = np.random.RandomState(seed)
    x_grid = x_grid if x_grid is not None else np.linspace(0, 20, 4000)

    pop = [
        Trajectory(1.0, 1.0, 0.0, 0.1, "A"),
        Trajectory(1.5, 1.5, 1.0, 0.2, "B"),
        Trajectory(0.8, 0.7, 2.0, 0.3, "C"),
        Trajectory(1.2, 1.2, 3.0, 0.15, "D"),
    ]

    memory = {}  # (a,b) -> count, средняя сила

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

        # отбрасываем дубликаты (как в p10)
        dup = any(np.linalg.norm(child.state() - c.state()) < 1e-4 for c in pop)
        if not dup:
            pop.append(child)

    return pop, memory


# ============================================================
# 3. ЧТЕНИЕ ПОПУЛЯЦИИ ДЛЯ ВХОДА x -> ФИКСИРОВАННЫЙ ВЕКТОР ПРИЗНАКОВ
# ============================================================

def encode_input(x):
    # входное число превращается в траекторию
    return Trajectory(amplitude=1.0, frequency=1.0 + 0.15 * x, phase=0.0, velocity=0.0, name="X")

def extract_features(x, population, x_grid):
    curve_x = encode_input(x)
    ys, strengths = [], []
    for node in population:
        inters = find_intersections(curve_x, node, x_grid)
        for (xi, yi, sa, sb) in inters:
            ys.append(yi)
            strengths.append(np.tanh(abs(sa - sb)))

    if not ys:
        return np.array([0.0, 0.0, 0.0, 0.0, x])

    ys = np.array(ys)
    strengths = np.array(strengths)

    feats = np.array([
        len(ys),                              # число пересечений
        ys.mean(),                            # среднее Y пересечений
        ys.std() if len(ys) > 1 else 0.0,     # разброс
        np.average(ys, weights=strengths + 1e-8),  # взвешенное по силе
        x,                                     # сырое x тоже даём системе -- честное сравнение
    ])
    return feats


def build_feature_matrix(xs, population, x_grid):
    return np.array([extract_features(x, population, x_grid) for x in xs])


# ============================================================
# 4. ОБУЧЕНИЕ ЛИНЕЙНОГО READOUT (метод наименьших квадратов)
# ============================================================

def fit_linear(F, y):
    F1 = np.hstack([F, np.ones((F.shape[0], 1))])
    w, *_ = np.linalg.lstsq(F1, y, rcond=None)
    return w

def predict_linear(F, w):
    F1 = np.hstack([F, np.ones((F.shape[0], 1))])
    return F1 @ w

def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


# ============================================================
# 5. BASELINE-Ы
# ============================================================

def fit_poly_baseline(x, y, degree):
    coeffs = np.polyfit(x, y, degree)
    return coeffs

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


def run_experiment(task_fn, task_name, population, x_grid):
    rng = np.random.RandomState(1)

    x_train = np.linspace(-4, 4, 40)
    x_test_interp = np.linspace(-4, 4, 25) + 0.05     # внутри диапазона обучения
    x_test_extrap = np.linspace(4.5, 8, 25)            # ЗА пределами обучения

    y_train = task_fn(x_train, rng=rng)
    y_test_interp = task_fn(x_test_interp, noise=0.0, rng=None)
    y_test_extrap = task_fn(x_test_extrap, noise=0.0, rng=None)

    # --- признаки системы ---
    F_train = build_feature_matrix(x_train, population, x_grid)
    F_interp = build_feature_matrix(x_test_interp, population, x_grid)
    F_extrap = build_feature_matrix(x_test_extrap, population, x_grid)

    w = fit_linear(F_train, y_train)
    pred_train_sys = predict_linear(F_train, w)
    pred_interp_sys = predict_linear(F_interp, w)
    pred_extrap_sys = predict_linear(F_extrap, w)

    # --- baseline: константа ---
    const = y_train.mean()

    # --- baseline: линейная регрессия на голом x ---
    lin_coeffs = fit_poly_baseline(x_train, y_train, 1)

    # --- baseline: квадратичная регрессия на голом x ---
    quad_coeffs = fit_poly_baseline(x_train, y_train, 2)

    results = {
        "task": task_name,
        "train": {
            "system": mse(y_train, pred_train_sys),
            "constant": mse(y_train, np.full_like(y_train, const)),
            "linear": mse(y_train, predict_poly(x_train, lin_coeffs)),
            "quadratic": mse(y_train, predict_poly(x_train, quad_coeffs)),
        },
        "interp": {
            "system": mse(y_test_interp, pred_interp_sys),
            "constant": mse(y_test_interp, np.full_like(y_test_interp, const)),
            "linear": mse(y_test_interp, predict_poly(x_test_interp, lin_coeffs)),
            "quadratic": mse(y_test_interp, predict_poly(x_test_interp, quad_coeffs)),
        },
        "extrap": {
            "system": mse(y_test_extrap, pred_extrap_sys),
            "constant": mse(y_test_extrap, np.full_like(y_test_extrap, const)),
            "linear": mse(y_test_extrap, predict_poly(x_test_extrap, lin_coeffs)),
            "quadratic": mse(y_test_extrap, predict_poly(x_test_extrap, quad_coeffs)),
        },
    }
    return results


def print_results(res):
    print()
    print("=" * 70)
    print(f"ЗАДАЧА: {res['task']}")
    print("=" * 70)
    for split in ["train", "interp", "extrap"]:
        print(f"\n--- {split} ---")
        row = res[split]
        for method, value in row.items():
            print(f"  {method:10s}: MSE = {value:.6f}")

        best = min(row, key=row.get)
        print(f"  => лучший метод: {best}")


# ============================================================
# ГЛАВНЫЙ ЗАПУСК
# ============================================================

if __name__ == "__main__":

    x_grid = np.linspace(-10, 10, 6000)

    print("Строим популяцию траекторий (эволюция, как в p10-p16)...")
    population, memory = build_population(n_steps=150, max_size=120, x_grid=x_grid)
    print(f"Популяция построена: {len(population)} узлов, {len(memory)} уникальных связей")

    res_linear = run_experiment(task_linear, "y = 2x + 1 (линейная)", population, x_grid)
    print_results(res_linear)

    res_periodic = run_experiment(task_periodic, "y = sin(x) + 0.3x (периодическая)", population, x_grid)
    print_results(res_periodic)

    # ========================================================
    # ИТОГОВЫЙ ВЕРДИКТ
    # ========================================================

    print()
    print("#" * 70)
    print("ИТОГОВЫЙ ВЕРДИКТ")
    print("#" * 70)

    def verdict(res):
        extrap = res["extrap"]
        sys_mse = extrap["system"]
        best_baseline = min(extrap["linear"], extrap["quadratic"], extrap["constant"])
        gain = (best_baseline - sys_mse) / best_baseline * 100
        print(f"\n{res['task']}:")
        print(f"  MSE системы на экстраполяции      = {sys_mse:.6f}")
        print(f"  Лучший baseline на экстраполяции  = {best_baseline:.6f}")
        if sys_mse < best_baseline * 0.9:
            print(f"  -> Система ЛУЧШЕ baseline на {gain:.1f}% (реальное преимущество)")
        elif sys_mse < best_baseline * 1.1:
            print(f"  -> Система ПРИМЕРНО РАВНА baseline (нет доказанного преимущества)")
        else:
            print(f"  -> Система ХУЖЕ baseline на {-gain:.1f}% (преимущества нет)")

    verdict(res_linear)
    verdict(res_periodic)