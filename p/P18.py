# -*- coding: utf-8 -*-
"""
P18: ПРОВЕРКА ГИПОТЕЗЫ О СГЛАЖИВАНИИ
============================================================
Гипотеза (сформулирована в конце P17):

    Точечное пересечение синусоид -- разрывная, немонотонная
    функция входа x. Именно поэтому readout переобучается и
    не работает на экстраполяции.

    Если заменить точечный признак на СГЛАЖЕННЫЙ (интеграл
    разницы двух волн по окну вокруг x), сигнал должен стать
    более монотонным -> обобщение за пределы обучающего
    диапазона должно улучшиться.

Это ПРОВЕРКА гипотезы, а не её принятие. Сравниваем два
способа читать одну и ту же популяцию:

    A) СТАРЫЙ способ (P17): точка пересечения -> Y, сила и т.д.
    B) НОВЫЙ способ (P18):  интеграл |curve_x(t) - node(t)| по
                             окну t in [x-w, x+w] -> гладкая мера
                             "похожести" входа на каждый узел.

Если B даёт extrapolation MSE ниже, чем A, и хотя бы сравнимую
с baseline -- гипотеза о сглаживании подтверждена.
Если нет -- проблема не в точечности признака, а глубже
(например, в самой хаотичной геометрии популяции).
"""

import numpy as np

np.random.seed(42)

# ============================================================
# 1. БАЗОВЫЙ КЛАСС (без изменений, тот же что в P17)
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
# 2. ПОПУЛЯЦИЯ (идентична P17 -- та же самая база для сравнения)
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


def encode_input(x):
    return Trajectory(amplitude=1.0, frequency=1.0 + 0.15 * x, phase=0.0, velocity=0.0, name="X")


# ============================================================
# 3A. СТАРЫЙ СПОСОБ ЧТЕНИЯ (P17) -- точечные пересечения
# ============================================================

def extract_features_pointwise(x, population, x_grid):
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

    return np.array([
        len(ys),
        ys.mean(),
        ys.std() if len(ys) > 1 else 0.0,
        np.average(ys, weights=strengths + 1e-8),
        x,
    ])


# ============================================================
# 3B. НОВЫЙ СПОСОБ ЧТЕНИЯ (P18) -- сглаженный, оконный
# ============================================================
#
# Вместо "в какой именно точке волны встретились" считаем:
#
#   overlap(x, node) = ∫ curve_x(t) * node(t) dt   по окну вокруг x
#
# Это гладкая, непрерывная функция x (корреляция двух волн
# в окне), а не точка пересечения. Она не "перепрыгивает" при
# малом сдвиге x -- меняется плавно.
# ============================================================

WINDOW = 2.0        # ширина окна вокруг x
WINDOW_POINTS = 200  # точек внутри окна

def extract_features_smoothed(x, population, x_grid=None):
    t = np.linspace(x - WINDOW, x + WINDOW, WINDOW_POINTS)
    curve_x = encode_input(x)
    cx = curve_x.value(t)

    overlaps = []
    energies = []
    for node in population:
        ny = node.value(t)
        # корреляция (скалярное произведение, нормированное шириной окна)
        overlap = np.trapezoid(cx * ny, t) / (2 * WINDOW)
        overlaps.append(overlap)
        energies.append(np.trapezoid(ny ** 2, t) / (2 * WINDOW))

    overlaps = np.array(overlaps)
    energies = np.array(energies)

    # сортируем по силе отклика -- top-K самых "резонирующих" узлов
    order = np.argsort(-np.abs(overlaps))
    top = overlaps[order[:10]]

    return np.array([
        overlaps.mean(),
        overlaps.std(),
        top.mean() if len(top) else 0.0,
        energies.mean(),
        x,
    ])


def build_matrix(xs, population, x_grid, fn):
    return np.array([fn(x, population, x_grid) for x in xs])


# ============================================================
# 4. READOUT + BASELINE (без изменений)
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

def fit_poly_baseline(x, y, degree):
    return np.polyfit(x, y, degree)

def predict_poly(x, coeffs):
    return np.polyval(coeffs, x)


# ============================================================
# 5. ЗАДАЧИ (те же, что в P17 -- для честного сравнения)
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


# ============================================================
# 6. ЭКСПЕРИМЕНТ: СТАРЫЙ vs НОВЫЙ СПОСОБ ЧТЕНИЯ
# ============================================================

def run_comparison(task_fn, task_name, population, x_grid):
    rng = np.random.RandomState(1)

    x_train = np.linspace(-4, 4, 40)
    x_extrap = np.linspace(4.5, 8, 25)

    y_train = task_fn(x_train, rng=rng)
    y_extrap = task_fn(x_extrap, noise=0.0, rng=None)

    results = {"task": task_name}

    for method_name, fn in [("pointwise (P17)", extract_features_pointwise),
                             ("smoothed (P18)", extract_features_smoothed)]:
        F_train = build_matrix(x_train, population, x_grid, fn)
        F_extrap = build_matrix(x_extrap, population, x_grid, fn)

        w = fit_linear(F_train, y_train)
        pred_train = predict_linear(F_train, w)
        pred_extrap = predict_linear(F_extrap, w)

        results[method_name] = {
            "train": mse(y_train, pred_train),
            "extrap": mse(y_extrap, pred_extrap),
        }

    # baseline-ы (не зависят от способа чтения популяции)
    lin_coeffs = fit_poly_baseline(x_train, y_train, 1)
    quad_coeffs = fit_poly_baseline(x_train, y_train, 2)
    const = y_train.mean()

    results["linear baseline"] = {
        "train": mse(y_train, predict_poly(x_train, lin_coeffs)),
        "extrap": mse(y_extrap, predict_poly(x_extrap, lin_coeffs)),
    }
    results["quadratic baseline"] = {
        "train": mse(y_train, predict_poly(x_train, quad_coeffs)),
        "extrap": mse(y_extrap, predict_poly(x_extrap, quad_coeffs)),
    }
    results["constant baseline"] = {
        "train": mse(y_train, np.full_like(y_train, const)),
        "extrap": mse(y_extrap, np.full_like(y_extrap, const)),
    }

    return results


def print_comparison(res):
    print()
    print("=" * 70)
    print(f"ЗАДАЧА: {res['task']}")
    print("=" * 70)
    for method, vals in res.items():
        if method == "task":
            continue
        print(f"  {method:22s}: train MSE = {vals['train']:>10.5f}   extrap MSE = {vals['extrap']:>10.5f}")


# ============================================================
# ГЛАВНЫЙ ЗАПУСК
# ============================================================

if __name__ == "__main__":

    x_grid = np.linspace(-10, 10, 6000)

    print("Строим популяцию (идентична P17, тот же seed)...")
    population, memory = build_population(n_steps=150, max_size=120, x_grid=x_grid)
    print(f"Популяция: {len(population)} узлов, {len(memory)} связей")

    res1 = run_comparison(task_linear, "y = 2x + 1", population, x_grid)
    print_comparison(res1)

    res2 = run_comparison(task_periodic, "y = sin(x) + 0.3x", population, x_grid)
    print_comparison(res2)

    print()
    print("#" * 70)
    print("ВЕРДИКТ ПО ГИПОТЕЗЕ О СГЛАЖИВАНИИ")
    print("#" * 70)

    for res in [res1, res2]:
        old = res["pointwise (P17)"]["extrap"]
        new = res["smoothed (P18)"]["extrap"]
        best_base = min(res["linear baseline"]["extrap"],
                         res["quadratic baseline"]["extrap"],
                         res["constant baseline"]["extrap"])
        print(f"\n{res['task']}:")
        print(f"  точечный признак (P17)  extrap MSE = {old:.5f}")
        print(f"  сглаженный признак (P18) extrap MSE = {new:.5f}")
        print(f"  лучший baseline          extrap MSE = {best_base:.5f}")

        if new < old * 0.9:
            print(f"  -> Сглаживание ПОМОГЛО (ошибка снизилась в {old/new:.1f} раз)")
        elif new < old * 1.1:
            print(f"  -> Сглаживание НЕ ИЗМЕНИЛО ситуацию")
        else:
            print(f"  -> Сглаживание УХУДШИЛО результат")

        if new < best_base:
            print(f"  -> И сглаженный признак ОБОГНАЛ лучший baseline!")
        else:
            print(f"  -> Но baseline всё ещё лучше сглаженного признака")