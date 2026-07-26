# -*- coding: utf-8 -*-
"""
P23: СТАТИЧЕСКОЕ ПРЕДСТАВЛЕНИЕ ПРОТИВ ДИНАМИЧЕСКОГО
============================================================
До сих пор (P17-P22) узлы были "независимыми измерителями":

    State(x) = [S_1(x), S_2(x), ..., S_N(x)]

где S_i(x) = похожесть входа X на узел i, узлы НЕ взаимодействуют
друг с другом во время обработки входа. Это статический банк
нелинейных признаков, а не сеть.

Гипотеза (из разбора P22):

    Если дать узлам взаимодействовать друг с другом ПОСЛЕ того,
    как вход их возбудил -- через матрицу связей W_ij -- итоговое
    состояние после нескольких шагов распространения будет более
    полезным представлением, чем "сырой" одномоментный отклик.

Формально:

    a(0) = S(x)                                   -- статический отклик (уже было)
    a(t+1) = alpha*a(t) + beta*S(x) + gamma*(W @ a(t))   -- распространение
    State_dynamic(x) = a(T)                        -- после T шагов

Сравниваем: readout(a(0)) против readout(a(T)) на одних и тех же
задачах, с одинаковым типом readout (linear ridge, CV по alpha).

Если a(T) даёт систематически меньшую ошибку -- взаимодействие
узлов добавляет вычислительную способность. Если нет -- статическое
представление ничем не хуже, и вся "динамика" пока декоративна.
"""

import numpy as np

np.random.seed(42)

# ============================================================
# 1. ПОПУЛЯЦИЯ (без изменений)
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

def state_vector(x, population, response_fn):
    curve_x = encode_input(x)
    return np.array([response_fn(curve_x, node) for node in population])


# ============================================================
# 2. МАТРИЦА СВЯЗЕЙ МЕЖДУ УЗЛАМИ (W_ij)
# ============================================================
#
# Связь между узлом i и узлом j = их собственная похожесть друг
# на друга (тем же способом similarity, но node-vs-node, а не
# input-vs-node). Строится ОДИН РАЗ, не зависит от x.
# ============================================================

def build_connectivity(population, sigma=1.0):
    n = len(population)
    W = np.zeros((n, n))
    for i in range(n):
        vi = population[i].value(EVAL_WINDOW)
        for j in range(n):
            if i == j:
                continue
            vj = population[j].value(EVAL_WINDOW)
            d = np.trapezoid((vi - vj) ** 2, EVAL_WINDOW) / (EVAL_WINDOW[-1] - EVAL_WINDOW[0])
            W[i, j] = np.exp(-d / sigma)
    # нормируем строки, чтобы распространение не взрывалось
    row_sums = W.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    W = W / row_sums
    return W


# ============================================================
# 3. ДИНАМИЧЕСКОЕ РАСПРОСТРАНЕНИЕ
# ============================================================

def dynamic_state(x, population, W, T=20, alpha=0.7, beta=0.5, gamma=0.4):
    s = state_vector(x, population, node_response_smoothed)  # S(x), фиксировано
    a = s.copy()
    for t in range(T):
        a = alpha * a + beta * s + gamma * (W @ a)
        # мягкая нормализация, чтобы не улетало (узлы -- похожести, держим в разумных пределах)
        a = np.clip(a, -5, 5)
    return a


# ============================================================
# 4. READOUT (linear ridge, CV по alpha -- как в P22)
# ============================================================

def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))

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
    alphas = [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100]
    alpha = cv_select_alpha(F_train, y_train, alphas)
    w = fit_ridge(F_train, y_train, alpha)
    return predict_ridge(F_test, w), alpha


# ============================================================
# 5. ЗАДАЧИ ДЛЯ СРАВНЕНИЯ (репрезентативные из P22)
# ============================================================

TASKS = {
    "2x+1":       lambda x: 2 * x + 1,
    "sin(x)":     lambda x: np.sin(x),
    "exp(0.1x)":  lambda x: np.exp(0.1 * x),
}


def run_static_vs_dynamic(population, W):
    x_train = np.linspace(-4, 4, 40)
    x_extrap = np.linspace(4.5, 8, 25)

    print("Строим статические и динамические State(x) для train/extrap...")
    F_static_train = np.array([state_vector(x, population, node_response_smoothed) for x in x_train])
    F_static_extrap = np.array([state_vector(x, population, node_response_smoothed) for x in x_extrap])

    F_dyn_train = np.array([dynamic_state(x, population, W) for x in x_train])
    F_dyn_extrap = np.array([dynamic_state(x, population, W) for x in x_extrap])

    print(f"{'задача':<12}{'static extrap':>16}{'dynamic extrap':>18}{'лучше?':>12}")
    results = {}
    for name, f in TASKS.items():
        y_train = f(x_train)
        y_extrap = f(x_extrap)

        pred_static, alpha_s = readout_linear(F_static_train, y_train, F_static_extrap)
        pred_dyn, alpha_d = readout_linear(F_dyn_train, y_train, F_dyn_extrap)

        mse_static = mse(y_extrap, pred_static)
        mse_dyn = mse(y_extrap, pred_dyn)

        results[name] = (mse_static, mse_dyn)
        tag = "ДИНАМИКА ЛУЧШЕ" if mse_dyn < mse_static * 0.9 else (
              "СТАТИКА ЛУЧШЕ" if mse_static < mse_dyn * 0.9 else "ПРИМЕРНО РАВНО")
        print(f"{name:<12}{mse_static:>16.5f}{mse_dyn:>18.5f}{tag:>12}")

    return results


if __name__ == "__main__":
    x_grid = np.linspace(-10, 10, 6000)
    print("Строим популяцию (та же, что в P17-P22)...")
    population, memory = build_population(n_steps=150, max_size=120, x_grid=x_grid)
    print(f"Популяция: {len(population)} узлов, {len(memory)} связей")

    print("\nСтроим матрицу связей между узлами (W_ij, node-vs-node similarity)...")
    W = build_connectivity(population)
    print(f"W построена: {W.shape}, средняя связь = {W[W>0].mean():.4f}")

    print()
    print("=" * 70)
    print("P23: СТАТИЧЕСКОЕ State(x) ПРОТИВ ДИНАМИЧЕСКОГО State_T(x)")
    print("=" * 70)
    results = run_static_vs_dynamic(population, W)

    print()
    print("#" * 70)
    print("ВЕРДИКТ")
    print("#" * 70)
    wins_dyn = sum(1 for s, d in results.values() if d < s * 0.9)
    wins_static = sum(1 for s, d in results.values() if s < d * 0.9)
    print(f"\nДинамика выиграла в {wins_dyn} из {len(results)} задач")
    print(f"Статика выиграла в {wins_static} из {len(results)} задач")
    if wins_dyn > wins_static:
        print("\n-> Взаимодействие узлов ДОБАВЛЯЕТ вычислительную способность.")
        print("   Есть основания продолжать в сторону P24 (структура связей) и P25 (обучение популяции).")
    elif wins_static > wins_dyn:
        print("\n-> Взаимодействие узлов в текущем виде НЕ добавляет пользы,")
        print("   иногда даже вредит (сглаживает и без того полезные различия между узлами).")
    else:
        print("\n-> Разницы практически нет -- динамика пока декоративна в этой реализации.")