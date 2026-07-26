# -*- coding: utf-8 -*-
"""
P21: ОБРАТИМОСТЬ ПРЕДСТАВЛЕНИЯ (State(x) -> x)
============================================================
Разбор P20 указал на подмену понятий: связное представление
(x1≈x2 => State близки) НЕ ТО ЖЕ САМОЕ, что удобное для
вычислений представление. P20 доказал первое. Не доказал второе.

Прежде чем снова пытаться предсказывать y=2x+1 или sin(x),
нужен более базовый тест:

    State(x) -> readout -> x̂

Если система не может восстановить даже САМ x из своего
представления -- бессмысленно требовать от неё что-то более
сложное. Если может -- тогда неудача с 2x+1/sin(x) означает
проблему READOUT (представление негладкое для линейной функции
конкретно), а не проблему представления вообще.

Дополнительно исправлены 3 технических замечания из разбора:

  1. encode_input был немонотонным (amplitude = 1+0.3x уходит
     в отрицательные числа при x<-3.33, что эквивалентно
     фазовому сдвигу на pi -- разные x кодируются одинаково).
     Исправлено: amplitude = exp(0.1*x) > 0 всегда.

  2. pointwise и smoothed были в разных диапазонах значений
     ([-10,10] и [0,1]) -- нечестное сравнение для одной ridge.
     Исправлено: обе архитектуры теперь строго
         D_i(x) -> S_i(x) = exp(-D_i(x)/sigma) in (0,1]
     Единственная разница -- точка vs окно интегрирования.

  3. alpha=5.0 был выбран произвольно. Исправлено: перебор
     сетки alpha, выбор по отдельной валидационной выборке
     (не по train и не по extrap -- честно).
"""

import numpy as np

np.random.seed(42)

# ============================================================
# 1. БАЗОВЫЙ КЛАСС И ПОПУЛЯЦИЯ (не меняем -- тот же контекст)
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
        sa = a.value(xi + 1e-6) - a.value(xi - 1e-6)
        sb = b.value(xi + 1e-6) - b.value(xi - 1e-6)
        points.append((xi, yi, sa, sb))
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
        child = create_child(a, b, inters[0])
        key = tuple(sorted([a.name, b.name]))
        memory[key] = memory.get(key, 0) + 1
        dup = any(np.linalg.norm(child.state() - c.state()) < 1e-4 for c in pop)
        if not dup:
            pop.append(child)
    return pop, memory


# ============================================================
# 2. ИСПРАВЛЕННОЕ КОДИРОВАНИЕ ВХОДА (замечание №1 из разбора)
# ============================================================

def encode_input(x):
    """amplitude = exp(0.1x) > 0 всегда -- монотонно, без скрытых pi-сдвигов."""
    return Trajectory(amplitude=np.exp(0.1 * x), frequency=1.0, phase=0.1 * x,
                       velocity=0.0, name="X")

EVAL_WINDOW = np.linspace(0.0, 12.0, 400)
SIGMA = 1.0

# ============================================================
# 3. СИММЕТРИЧНАЯ АРХИТЕКТУРА (замечание №2 из разбора)
#    Обе версии: distance -> similarity в (0, 1]. Единственная
#    разница -- одна точка (t=0) против интеграла по окну.
# ============================================================

def node_response_pointwise(curve_x, node):
    d = (curve_x.value(0.0) - node.value(0.0)) ** 2
    return np.exp(-d / SIGMA)

def node_response_smoothed(curve_x, node):
    cx = curve_x.value(EVAL_WINDOW)
    ny = node.value(EVAL_WINDOW)
    d = np.trapezoid((cx - ny) ** 2, EVAL_WINDOW) / (EVAL_WINDOW[-1] - EVAL_WINDOW[0])
    return np.exp(-d / SIGMA)


def state_vector(x, population, response_fn):
    curve_x = encode_input(x)
    return np.array([response_fn(curve_x, node) for node in population])


# ============================================================
# 4. RIDGE С ВЫБОРОМ ALPHA ПО ВАЛИДАЦИИ (замечание №3 из разбора)
# ============================================================

def fit_ridge(F, y, alpha):
    F1 = np.hstack([F, np.ones((F.shape[0], 1))])
    n = F1.shape[1]
    I = np.eye(n)
    I[-1, -1] = 0.0
    w = np.linalg.solve(F1.T @ F1 + alpha * I, F1.T @ y)
    return w

def predict_ridge(F, w):
    F1 = np.hstack([F, np.ones((F.shape[0], 1))])
    return F1 @ w

def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))

def fit_ridge_with_alpha_search(F_train, y_train, F_val, y_val,
                                  alphas=(0.001, 0.01, 0.1, 1, 5, 10, 50, 100, 500)):
    best_alpha, best_val_mse, best_w = None, np.inf, None
    for alpha in alphas:
        w = fit_ridge(F_train, y_train, alpha)
        val_mse = mse(y_val, predict_ridge(F_val, w))
        if val_mse < best_val_mse:
            best_val_mse, best_alpha, best_w = val_mse, alpha, w
    return best_w, best_alpha, best_val_mse


def fit_poly_baseline(x, y, degree):
    return np.polyfit(x, y, degree)

def predict_poly(x, coeffs):
    return np.polyval(coeffs, x)


# ============================================================
# 5. ГЛАВНЫЙ ТЕСТ: State(x) -> x  (P21)
# ============================================================

def run_reversibility_test(population):
    rng = np.random.RandomState(3)

    # train / validation (для подбора alpha) / interpolation-test / extrapolation-test
    x_train = np.linspace(-4, 4, 40)
    x_val   = rng.uniform(-4, 4, 15)
    x_interp = np.linspace(-4, 4, 25) + 0.05
    x_extrap = np.linspace(4.5, 8, 25)

    y_train, y_val = x_train.copy(), x_val.copy()
    y_interp, y_extrap = x_interp.copy(), x_extrap.copy()

    print("=" * 70)
    print("P21: МОЖНО ЛИ ВОССТАНОВИТЬ x ИЗ State(x)?")
    print("=" * 70)

    results = {}
    for name, fn in [("pointwise", node_response_pointwise),
                      ("smoothed", node_response_smoothed)]:

        F_train = np.array([state_vector(x, population, fn) for x in x_train])
        F_val = np.array([state_vector(x, population, fn) for x in x_val])
        F_interp = np.array([state_vector(x, population, fn) for x in x_interp])
        F_extrap = np.array([state_vector(x, population, fn) for x in x_extrap])

        w, best_alpha, val_mse = fit_ridge_with_alpha_search(F_train, y_train, F_val, y_val)

        pred_train = predict_ridge(F_train, w)
        pred_interp = predict_ridge(F_interp, w)
        pred_extrap = predict_ridge(F_extrap, w)

        r = {
            "alpha": best_alpha,
            "train": mse(y_train, pred_train),
            "interp": mse(y_interp, pred_interp),
            "extrap": mse(y_extrap, pred_extrap),
        }
        results[name] = r

        print(f"\n--- {name} ---")
        print(f"  выбранный alpha (по валидации) = {best_alpha}")
        print(f"  train  MSE (State(x) -> x)  = {r['train']:.5f}")
        print(f"  interp MSE (State(x) -> x)  = {r['interp']:.5f}")
        print(f"  extrap MSE (State(x) -> x)  = {r['extrap']:.5f}")

    # тривиальный ориентир: если бы readout ничего не знал и просто
    # угадывал среднее x_train
    const = y_train.mean()
    const_train = mse(y_train, np.full_like(y_train, const))
    const_interp = mse(y_interp, np.full_like(y_interp, const))
    const_extrap = mse(y_extrap, np.full_like(y_extrap, const))
    print(f"\n--- constant (просто среднее x_train, не видит State) ---")
    print(f"  train  MSE = {const_train:.5f}")
    print(f"  interp MSE = {const_interp:.5f}")
    print(f"  extrap MSE = {const_extrap:.5f}")

    return results, (const_train, const_interp, const_extrap)


def verdict(results, const_mse):
    print()
    print("#" * 70)
    print("ВЕРДИКТ P21")
    print("#" * 70)
    for name, r in results.items():
        print(f"\n{name}:")
        # обратимо ли представление на train/interp (внутри диапазона)?
        if r["train"] < const_mse[0] * 0.1 and r["interp"] < const_mse[1] * 0.1:
            print(f"  -> ВНУТРИ диапазона обучения: x ВОССТАНАВЛИВАЕТСЯ хорошо "
                  f"(train MSE={r['train']:.4f} << constant={const_mse[0]:.4f})")
        else:
            print(f"  -> ВНУТРИ диапазона обучения: x восстанавливается ПЛОХО "
                  f"(train MSE={r['train']:.4f} vs constant={const_mse[0]:.4f})")

        if r["extrap"] < const_mse[2] * 0.5:
            print(f"  -> ЗА пределами диапазона: x всё ещё восстанавливается разумно")
        else:
            print(f"  -> ЗА пределами диапазона: восстановление x ЛОМАЕТСЯ "
                  f"(extrap MSE={r['extrap']:.4f} vs constant={const_mse[2]:.4f})")


if __name__ == "__main__":
    x_grid = np.linspace(-10, 10, 6000)
    print("Строим популяцию (150 шагов эволюции, та же схема, что в P17-P20)...")
    population, memory = build_population(n_steps=150, max_size=120, x_grid=x_grid)
    print(f"Популяция: {len(population)} узлов, {len(memory)} связей\n")

    results, const_mse = run_reversibility_test(population)
    verdict(results, const_mse)

    print()
    print("#" * 70)
    print("ЧТО ДАЛЬШЕ")
    print("#" * 70)
    print("""
Если x восстанавливается хорошо внутри диапазона, но ломается на
экстраполяции -- значит представление обратимо ЛОКАЛЬНО, но не
глобально монотонно (типичное следствие использования sin/cos в
основе State). Тогда следующий тест (P22) -- проверить, восстанавливается
ли x^2 и sin(x) тем же readout, чтобы понять, для каких классов функций
представление вообще пригодно, прежде чем возвращаться к 2x+1.
""")