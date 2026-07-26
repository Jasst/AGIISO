# -*- coding: utf-8 -*-
"""
P22: КАРТА ИНФОРМАТИВНОСТИ State(x)
============================================================
Из разбора P21:

  1. Вывод "ломается на экстраполяции" был математически неточен --
     smoothed extrap MSE=0.34 против constant=40.17 -- это
     представление РАБОТАЕТ (RMSE ~0.6 против RMSE ~6.3), просто
     хуже, чем внутри диапазона. Формулировка исправлена ниже.

  2. P21 проверял только ЛИНЕЙНУЮ обратимость. Нужно различать:
       Уровень 1: State(x1) != State(x2)               -- различимость (P20 подтвердил)
       Уровень 2: State(x) -> x нелинейным readout      -- не проверялось
       Уровень 3: State(x) -> x линейным readout        -- P21 проверил

  3. Нужна диагностика: не "вымирает" ли популяция на краях
     диапазона (сколько узлов реально "видят" вход x).

Этот файл строит таблицу:

    Задача \ Readout |  linear  | polynomial(PCA) |  small MLP
    x                |    ?     |        ?         |     ?
    x^2              |    ?     |        ?         |     ?
    sin(x)           |    ?     |        ?         |     ?
    exp(0.1x)        |    ?     |        ?         |     ?
    2x+1             |    ?     |        ?         |     ?

и отдельно печатает диагностику "живости" State на x = -8..8.
"""

import numpy as np

np.random.seed(42)

# ============================================================
# 1. ПОПУЛЯЦИЯ (без изменений, тот же контекст, что в P17-P21)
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


def encode_input(x):
    return Trajectory(amplitude=np.exp(0.1 * x), frequency=1.0, phase=0.1 * x,
                       velocity=0.0, name="X")

EVAL_WINDOW = np.linspace(0.0, 12.0, 400)
SIGMA = 1.0

def node_response_smoothed(curve_x, node):
    cx = curve_x.value(EVAL_WINDOW)
    ny = node.value(EVAL_WINDOW)
    d = np.trapezoid((cx - ny) ** 2, EVAL_WINDOW) / (EVAL_WINDOW[-1] - EVAL_WINDOW[0])
    return np.exp(-d / SIGMA)

def node_response_pointwise(curve_x, node):
    d = (curve_x.value(0.0) - node.value(0.0)) ** 2
    return np.exp(-d / SIGMA)

def state_vector(x, population, response_fn):
    curve_x = encode_input(x)
    return np.array([response_fn(curve_x, node) for node in population])


# ============================================================
# 2. ДИАГНОСТИКА "ЖИВОСТИ" ПРЕДСТАВЛЕНИЯ (замечание из разбора)
# ============================================================

def inspect_state(x, population, response_fn, name):
    state = state_vector(x, population, response_fn)
    print(f"  x={x:>5} | min={state.min():.5f} max={state.max():.5f} "
          f"mean={state.mean():.5f} std={state.std():.5f} | "
          f">0.5: {np.sum(state > 0.5):3d}  >0.1: {np.sum(state > 0.1):3d}  >0.01: {np.sum(state > 0.01):3d}")


# ============================================================
# 3. READOUT-Ы: LINEAR / POLYNOMIAL(PCA) / SMALL MLP
# ============================================================

def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))

# --- 3A. Линейный ridge, alpha по k-fold CV внутри train ---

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

def cv_select_alpha(F, y, alphas, k=5, seed=0):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, k)
    best_alpha, best_score = None, np.inf
    for alpha in alphas:
        scores = []
        for i in range(k):
            val_idx = folds[i]
            train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
            w = fit_ridge(F[train_idx], y[train_idx], alpha)
            scores.append(mse(y[val_idx], predict_ridge(F[val_idx], w)))
        avg = np.mean(scores)
        if avg < best_score:
            best_score, best_alpha = avg, alpha
    return best_alpha

def readout_linear(F_train, y_train, F_test):
    alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100]
    alpha = cv_select_alpha(F_train, y_train, alphas)
    w = fit_ridge(F_train, y_train, alpha)
    return predict_ridge(F_train, w), predict_ridge(F_test, w), alpha


# --- 3B. Полиномиальный readout: PCA до 5 компонент + степень 2 ---

def pca_fit(F, n_components=5):
    mean = F.mean(axis=0)
    Fc = F - mean
    U, S, Vt = np.linalg.svd(Fc, full_matrices=False)
    components = Vt[:n_components]
    return mean, components

def pca_transform(F, mean, components):
    return (F - mean) @ components.T

def poly_features(Z, degree=2):
    # Z: (n, k) -> [Z, Z^2, попарные произведения] для degree=2
    n, k = Z.shape
    feats = [Z]
    feats.append(Z ** 2)
    for i in range(k):
        for j in range(i + 1, k):
            feats.append((Z[:, i] * Z[:, j])[:, None])
    return np.hstack(feats)

def readout_polynomial(F_train, y_train, F_test):
    mean, components = pca_fit(F_train, n_components=5)
    Z_train = pca_transform(F_train, mean, components)
    Z_test = pca_transform(F_test, mean, components)
    P_train = poly_features(Z_train)
    P_test = poly_features(Z_test)

    alphas = [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100]
    alpha = cv_select_alpha(P_train, y_train, alphas)
    w = fit_ridge(P_train, y_train, alpha)
    return predict_ridge(P_train, w), predict_ridge(P_test, w), alpha


# --- 3C. Маленький MLP (numpy, ручной градиентный спуск) ---

def train_mlp(F_train, y_train, hidden=12, epochs=3000, lr=0.05, weight_decay=1e-3, seed=0):
    rng = np.random.RandomState(seed)
    # нормализация входа -- важно для сходимости
    mu, sigma = F_train.mean(axis=0), F_train.std(axis=0) + 1e-8
    Xn = (F_train - mu) / sigma
    y = y_train.reshape(-1, 1)

    n_in = Xn.shape[1]
    W1 = rng.randn(n_in, hidden) * 0.3
    b1 = np.zeros((1, hidden))
    W2 = rng.randn(hidden, 1) * 0.3
    b2 = np.zeros((1, 1))

    n = Xn.shape[0]
    for epoch in range(epochs):
        H = np.tanh(Xn @ W1 + b1)
        pred = H @ W2 + b2
        err = pred - y

        dW2 = H.T @ err / n + weight_decay * W2
        db2 = err.mean(axis=0, keepdims=True)
        dH = err @ W2.T * (1 - H ** 2)
        dW1 = Xn.T @ dH / n + weight_decay * W1
        db1 = dH.mean(axis=0, keepdims=True)

        W1 -= lr * dW1; b1 -= lr * db1
        W2 -= lr * dW2; b2 -= lr * db2

    return (W1, b1, W2, b2, mu, sigma)

def predict_mlp(F, params):
    W1, b1, W2, b2, mu, sigma = params
    Xn = (F - mu) / sigma
    H = np.tanh(Xn @ W1 + b1)
    return (H @ W2 + b2).ravel()

def readout_mlp(F_train, y_train, F_test):
    params = train_mlp(F_train, y_train)
    return predict_mlp(F_train, params), predict_mlp(F_test, params), None


# ============================================================
# 4. ЦЕЛЕВЫЕ ФУНКЦИИ
# ============================================================

TARGETS = {
    "x":         lambda x: x,
    "x^2":       lambda x: x ** 2,
    "sin(x)":    lambda x: np.sin(x),
    "exp(0.1x)": lambda x: np.exp(0.1 * x),
    "2x+1":      lambda x: 2 * x + 1,
}


# ============================================================
# 5. ГЛАВНЫЙ ЗАПУСК
# ============================================================

if __name__ == "__main__":

    x_grid = np.linspace(-10, 10, 6000)
    print("Строим популяцию (150 шагов эволюции, тот же seed, что в P17-P21)...")
    population, memory = build_population(n_steps=150, max_size=120, x_grid=x_grid)
    print(f"Популяция: {len(population)} узлов, {len(memory)} связей\n")

    # --------------------------------------------------------
    # Диагностика "живости" представления на краях диапазона
    # --------------------------------------------------------
    print("=" * 78)
    print("ДИАГНОСТИКА: сколько узлов реально 'откликается' на вход x")
    print("=" * 78)
    for name, fn in [("smoothed", node_response_smoothed), ("pointwise", node_response_pointwise)]:
        print(f"\n--- {name} (популяция из {len(population)} узлов) ---")
        for x in [-8, -4, 0, 4, 8]:
            inspect_state(x, population, fn, name)

    # --------------------------------------------------------
    # Карта информативности
    # --------------------------------------------------------
    x_train = np.linspace(-4, 4, 40)
    x_extrap = np.linspace(4.5, 8, 25)

    F_train_smooth = np.array([state_vector(x, population, node_response_smoothed) for x in x_train])
    F_extrap_smooth = np.array([state_vector(x, population, node_response_smoothed) for x in x_extrap])

    print("\n" + "=" * 78)
    print("КАРТА ИНФОРМАТИВНОСТИ State(x) [smoothed], extrapolation MSE")
    print("=" * 78)
    print(f"{'задача':<12}{'linear':>14}{'polynomial':>14}{'MLP':>14}{'best baseline':>16}")

    table = {}
    for task_name, f in TARGETS.items():
        y_train = f(x_train)
        y_extrap = f(x_extrap)

        _, pred_lin, alpha_lin = readout_linear(F_train_smooth, y_train, F_extrap_smooth)
        _, pred_poly, alpha_poly = readout_polynomial(F_train_smooth, y_train, F_extrap_smooth)
        _, pred_mlp, _ = readout_mlp(F_train_smooth, y_train, F_extrap_smooth)

        mse_lin = mse(y_extrap, pred_lin)
        mse_poly = mse(y_extrap, pred_poly)
        mse_mlp = mse(y_extrap, pred_mlp)

        # честный ориентир: линейная/квадратичная регрессия НА САМОМ x (видит вход напрямую)
        lin_x = np.polyfit(x_train, y_train, 1)
        quad_x = np.polyfit(x_train, y_train, 2)
        base_lin = mse(y_extrap, np.polyval(lin_x, x_extrap))
        base_quad = mse(y_extrap, np.polyval(quad_x, x_extrap))
        best_base = min(base_lin, base_quad)

        table[task_name] = (mse_lin, mse_poly, mse_mlp, best_base)
        print(f"{task_name:<12}{mse_lin:>14.5f}{mse_poly:>14.5f}{mse_mlp:>14.5f}{best_base:>16.5f}")

    print("\n" + "#" * 78)
    print("ИНТЕРПРЕТАЦИЯ")
    print("#" * 78)
    for task_name, (lin, poly, mlp, base) in table.items():
        best_readout = min(lin, poly, mlp)
        best_name = ["linear", "polynomial", "MLP"][[lin, poly, mlp].index(best_readout)]
        gap = best_readout / base if base > 0 else float("inf")
        print(f"\n{task_name}:")
        print(f"  лучший readout над State = {best_name} (MSE={best_readout:.5f})")
        print(f"  baseline на голом x       = {base:.5f}")
        if best_readout < base * 1.2:
            print(f"  -> State(x)-readout СРАВНИМ или ЛУЧШЕ прямого baseline")
        else:
            print(f"  -> baseline на голом x всё ещё лучше в {gap:.1f} раз")