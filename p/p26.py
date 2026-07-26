# -*- coding: utf-8 -*-

"""
P26: ЧЕСТНОЕ СРАВНЕНИЕ ПРЕДСТАВЛЕНИЯ State(x)
=============================================

## ЦЕЛЬ
Проверить, насколько State(x) содержит информацию о входе x.

Сравниваем:
1. STATIC State(x) - Нелинейное представление через популяцию узлов.
2. LINEAR READOUT  - Линейная модель получает State(x).
3. MLP READOUT     - Нелинейная модель получает State(x).
4. DIRECT X BASELINE - Линейная модель получает непосредственно x.

## ВАЖНО
Целевая функция y = f(x) НИКОГДА не используется как входной признак.
"""

import numpy as np

# ============================================================
# 0. GLOBAL SEED
# ============================================================
np.random.seed(42)

# ============================================================
# 1. TRAJECTORY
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
        return np.array([
            self.amplitude,
            self.frequency,
            self.phase,
            self.velocity
        ])

# ============================================================
# 2. INTERSECTIONS
# ============================================================
def find_intersections(a, b, x_grid):
    diff = a.value(x_grid) - b.value(x_grid)
    idx = np.where(diff[:-1] * diff[1:] < 0)[0]

    points = []
    for i in idx:
        x1 = x_grid[i]
        x2 = x_grid[i + 1]

        d1 = diff[i]
        d2 = diff[i + 1]

        xi = x1 - d1 * (x2 - x1) / (d2 - d1)
        yi = a.value(xi)

        sa = a.value(xi + 1e-6) - a.value(xi - 1e-6)
        sb = b.value(xi + 1e-6) - b.value(xi - 1e-6)

        points.append((xi, yi, sa, sb))

    return points

# ============================================================
# 3. CHILD CREATION
# ============================================================
def create_child(a, b, inter):
    xi, yi, sa, sb = inter

    sd = abs(sa - sb)
    strength = np.tanh(sd)

    base = (a.state() + b.state()) / 2.0

    effect = np.array([
        yi * 0.1,
        strength * 0.1,
        xi * 0.05,
        sd * 0.01
    ])

    new_state = base + effect

    new_state[0] = max(0.01, new_state[0])
    new_state[1] = max(0.01, new_state[1])

    return Trajectory(*new_state)

# ============================================================
# 4. POPULATION
# ============================================================
def build_population(n_steps=150, max_size=120, x_grid=None, seed=42):
    rng = np.random.RandomState(seed)

    if x_grid is None:
        x_grid = np.linspace(-10, 10, 6000)

    population = [
        Trajectory(1.0, 1.0, 0.0, 0.1, "A"),
        Trajectory(1.5, 1.5, 1.0, 0.2, "B"),
        Trajectory(0.8, 0.7, 2.0, 0.3, "C"),
        Trajectory(1.2, 1.2, 3.0, 0.15, "D")
    ]

    memory = {}

    for step in range(n_steps):
        if len(population) >= max_size:
            break

        i, j = rng.choice(len(population), size=2, replace=False)

        a = population[i]
        b = population[j]

        intersections = find_intersections(a, b, x_grid)

        if not intersections:
            continue

        child = create_child(a, b, intersections[0])

        key = tuple(sorted([a.name, b.name]))
        memory[key] = memory.get(key, 0) + 1

        duplicate = any(
            np.linalg.norm(child.state() - c.state()) < 1e-4
            for c in population
        )

        if not duplicate:
            population.append(child)

    return population, memory

# ============================================================
# 5. INPUT ENCODING
# ============================================================
def encode_input(x):
    return Trajectory(
        amplitude=np.exp(0.1 * x),
        frequency=1.0,
        phase=0.1 * x,
        velocity=0.0,
        name="X"
    )

# ============================================================
# 6. NODE RESPONSE
# ============================================================
EVAL_WINDOW = np.linspace(0.0, 12.0, 400)
SIGMA = 1.0

def node_response_smoothed(curve_x, node):
    cx = curve_x.value(EVAL_WINDOW)
    ny = node.value(EVAL_WINDOW)

    distance = np.trapezoid((cx - ny) ** 2, EVAL_WINDOW)
    distance /= (EVAL_WINDOW[-1] - EVAL_WINDOW[0])

    return np.exp(-distance / SIGMA)

# ============================================================
# 7. STATE(x)
# ============================================================
def state_vector(x, population):
    curve_x = encode_input(x)
    return np.array([
        node_response_smoothed(curve_x, node)
        for node in population
    ])

# ============================================================
# 8. BUILD FEATURE MATRICES
# ============================================================
def build_state_matrix(x_values, population):
    return np.array([
        state_vector(x, population)
        for x in x_values
    ])

# ============================================================
# 9. MSE
# ============================================================
def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))

# ============================================================
# 10. RIDGE
# ============================================================
def fit_ridge(F, y, alpha):
    F1 = np.hstack([F, np.ones((F.shape[0], 1))])

    n_features = F1.shape[1]
    I = np.eye(n_features)

    # bias не регуляризируем
    I[-1, -1] = 0.0

    w = np.linalg.solve(F1.T @ F1 + alpha * I, F1.T @ y)
    return w

def predict_ridge(F, w):
    F1 = np.hstack([F, np.ones((F.shape[0], 1))])
    return F1 @ w

# ============================================================
# 11. CROSS-VALIDATION
# ============================================================
def cv_select_alpha(F, y, alphas, k=5, seed=0):
    rng = np.random.RandomState(seed)

    indices = rng.permutation(len(y))
    folds = np.array_split(indices, k)

    best_alpha = None
    best_score = np.inf

    for alpha in alphas:
        scores = []

        for i in range(k):
            val_idx = folds[i]
            train_idx = np.concatenate([folds[j] for j in range(k) if j != i])

            w = fit_ridge(F[train_idx], y[train_idx], alpha)
            pred = predict_ridge(F[val_idx], w)

            scores.append(mse(y[val_idx], pred))

        score = np.mean(scores)

        if score < best_score:
            best_score = score
            best_alpha = alpha

    return best_alpha

# ============================================================
# 12. LINEAR READOUT
# ============================================================
def readout_linear(F_train, y_train, F_test):
    alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0]

    alpha = cv_select_alpha(F_train, y_train, alphas)
    w = fit_ridge(F_train, y_train, alpha)

    pred_train = predict_ridge(F_train, w)
    pred_test = predict_ridge(F_test, w)

    return pred_train, pred_test, alpha

# ============================================================
# 13. MLP
# ============================================================
def train_mlp(F_train, y_train, hidden=16, epochs=3000, lr=0.03, weight_decay=1e-4, seed=0):
    rng = np.random.RandomState(seed)

    mu = F_train.mean(axis=0)
    sigma = F_train.std(axis=0) + 1e-8

    X = (F_train - mu) / sigma
    y = y_train.reshape(-1, 1)

    n_samples = X.shape[0]
    n_features = X.shape[1]

    W1 = rng.randn(n_features, hidden) * 0.1
    b1 = np.zeros((1, hidden))

    W2 = rng.randn(hidden, 1) * 0.1
    b2 = np.zeros((1, 1))

    for epoch in range(epochs):
        H = np.tanh(X @ W1 + b1)
        pred = H @ W2 + b2

        error = pred - y

        dW2 = (H.T @ error / n_samples)
        dW2 += (weight_decay * W2)

        db2 = error.mean(axis=0, keepdims=True)

        dH = error @ W2.T
        dH *= (1 - H ** 2)

        dW1 = (X.T @ dH / n_samples)
        dW1 += (weight_decay * W1)

        db1 = dH.mean(axis=0, keepdims=True)

        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

    return W1, b1, W2, b2, mu, sigma

def predict_mlp(F, params):
    W1, b1, W2, b2, mu, sigma = params

    X = (F - mu) / sigma
    H = np.tanh(X @ W1 + b1)
    pred = H @ W2 + b2

    return pred.ravel()

def readout_mlp(F_train, y_train, F_test):
    params = train_mlp(F_train, y_train)

    pred_train = predict_mlp(F_train, params)
    pred_test = predict_mlp(F_test, params)

    return pred_train, pred_test

# ============================================================
# 14. EFFECTIVE RANK
# ============================================================
def effective_rank(F, threshold=1e-4):
    centered = F - F.mean(axis=0)
    singular_values = np.linalg.svd(centered, compute_uv=False)

    if len(singular_values) == 0:
        return 0

    max_sv = singular_values[0]
    rank = np.sum(singular_values > max_sv * threshold)

    return int(rank)

# ============================================================
# 15. TARGET TASKS
# ============================================================
TASKS = {
    "x": lambda x: x,
    "x^2": lambda x: x ** 2,
    "sin(x)": lambda x: np.sin(x),
    "exp(0.1x)": lambda x: np.exp(0.1 * x),
    "2x+1": lambda x: 2 * x + 1,
    "sin(x)^2": lambda x: np.sin(x) ** 2,
    "x*sin(x)": lambda x: x * np.sin(x)
}

# ============================================================
# 16. EXPERIMENT
# ============================================================
def run_experiment(population, seed=0):
    print()
    print("=" * 100)
    print("P26: ЧЕСТНЫЙ ТЕСТ ИНФОРМАТИВНОСТИ State(x)")
    print("=" * 100)

    x_train = np.linspace(-4, 4, 40)
    x_test = np.linspace(4.5, 8, 25)

    print()
    print("TRAIN:", x_train[0], "->", x_train[-1])
    print("TEST:", x_test[0], "->", x_test[-1])

    print()
    print("Строим State(x)...")

    F_train = build_state_matrix(x_train, population)
    F_test = build_state_matrix(x_test, population)

    print()
    print("State train shape:", F_train.shape)
    print("State test shape:", F_test.shape)
    print("State train mean:", F_train.mean())
    print("State train std:", F_train.std())
    print("State effective rank:", effective_rank(F_train))

    direct_train = x_train.reshape(-1, 1)
    direct_test = x_test.reshape(-1, 1)

    results = {}

    print()
    print("=" * 100)
    print(f"{'TASK':<15}{'STATE LINEAR':>18}{'STATE MLP':>18}{'DIRECT X':>18}")
    print("-" * 100)

    for task_name, func in TASKS.items():
        target_train = func(x_train)
        target_test = func(x_test)

        pred_train_linear, pred_test_linear, alpha = readout_linear(F_train, target_train, F_test)
        mse_linear = mse(target_test, pred_test_linear)

        pred_train_mlp, pred_test_mlp = readout_mlp(F_train, target_train, F_test)
        mse_mlp = mse(target_test, pred_test_mlp)

        pred_direct_train, pred_direct_test, alpha_direct = readout_linear(direct_train, target_train, direct_test)
        mse_direct = mse(target_test, pred_direct_test)

        results[task_name] = {
            "state_linear": mse_linear,
            "state_mlp": mse_mlp,
            "direct_x": mse_direct,
            "alpha_state": alpha,
            "alpha_direct": alpha_direct
        }

        print(f"{task_name:<15}{mse_linear:>18.6f}{mse_mlp:>18.6f}{mse_direct:>18.6f}")

    return results

# ============================================================
# 17. INTERPRETATION
# ============================================================
def interpret_results(results):
    print()
    print("=" * 100)
    print("ИНТЕРПРЕТАЦИЯ")
    print("=" * 100)

    wins_state_linear = 0
    wins_state_mlp = 0
    wins_direct = 0

    for task_name, result in results.items():
        state_linear = result["state_linear"]
        state_mlp = result["state_mlp"]
        direct_x = result["direct_x"]

        values = {
            "STATE_LINEAR": state_linear,
            "STATE_MLP": state_mlp,
            "DIRECT_X": direct_x
        }

        winner = min(values, key=values.get)

        if winner == "STATE_LINEAR":
            wins_state_linear += 1
        elif winner == "STATE_MLP":
            wins_state_mlp += 1
        else:
            wins_direct += 1

        print()
        print(task_name)
        print("  State -> Linear:", f"{state_linear:.6f}")
        print("  State -> MLP:   ", f"{state_mlp:.6f}")
        print("  Direct x:       ", f"{direct_x:.6f}")
        print("  WINNER:", winner)

    print()
    print("-" * 100)
    print()
    print("ПОБЕДЫ:")
    print("  STATE_LINEAR:", wins_state_linear)
    print("  STATE_MLP:", wins_state_mlp)
    print("  DIRECT_X:", wins_direct)

    print()
    print("=" * 100)

    if (wins_state_linear + wins_state_mlp) > wins_direct:
        print(">>> State(x) победил прямой x")
        print("\nЭто означает, что текущая популяция")
        print("создаёт представление, которое может")
        print("быть полезнее самого входа для части задач.")
        print("\nСледующий шаг: проверять не просто")
        print("ошибку extrapolation, а способность")
        print("State(x) сохранять информацию о x.")
    else:
        print(">>> DIRECT x остаётся сильнее")
        print("\nТекущая State(x) ещё не создаёт")
        print("универсально более полезного представления.")
        print("\nЭто не доказывает, что идея невозможна.")
        print("Это означает, что нужно улучшать")
        print("разнообразие популяции или способ")
        print("кодирования входа.")

# ============================================================
# 18. MULTI-SEED TEST
# ============================================================
def run_multi_seed_test():
    print()
    print("=" * 100)
    print("MULTI-SEED ROBUSTNESS TEST")
    print("=" * 100)

    seeds = [1, 2, 3, 42, 100]

    task_scores = {
        task_name: {
            "state_linear": [],
            "state_mlp": [],
            "direct_x": []
        }
        for task_name in TASKS
    }

    for seed in seeds:
        print()
        print("SEED:", seed)

        x_grid = np.linspace(-10, 10, 6000)

        population, memory = build_population(
            n_steps=150, max_size=120, x_grid=x_grid, seed=seed
        )

        results = run_experiment(population, seed=seed)

        for task_name, result in results.items():
            task_scores[task_name]["state_linear"].append(result["state_linear"])
            task_scores[task_name]["state_mlp"].append(result["state_mlp"])
            task_scores[task_name]["direct_x"].append(result["direct_x"])

    print()
    print("=" * 100)
    print("СРЕДНИЕ РЕЗУЛЬТАТЫ ПО SEED")
    print("=" * 100)

    for task_name, scores in task_scores.items():
        print()
        print(task_name)

        for method, values in scores.items():
            values = np.array(values)
            print(f"  {method:<15}mean={values.mean():.6f} std={values.std():.6f}")

# ============================================================
# 19. MAIN
# ============================================================
if __name__ == "__main__":
    print()
    print("=" * 100)
    print("P26")
    print("ЧЕСТНЫЙ ТЕСТ State(x)")
    print("=" * 100)

    x_grid = np.linspace(-10, 10, 6000)

    print()
    print("Строим популяцию...")

    population, memory = build_population(
        n_steps=150, max_size=120, x_grid=x_grid, seed=42
    )

    print()
    print("Популяция:", len(population), "узлов")
    print("Связей в памяти:", len(memory))

    results = run_experiment(population, seed=42)
    interpret_results(results)

    # ========================================================
    # MULTI-SEED
    # ========================================================
    run_multi_seed_test()

    print()
    print("=" * 100)
    print("P26 ЗАВЕРШЁН")
    print("=" * 100)