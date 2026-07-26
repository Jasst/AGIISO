# -*- coding: utf-8 -*-
"""
P25: МОЖЕТ ЛИ НЕЛИНЕЙНОЕ ВЗАИМОДЕЙСТВИЕ
СОЗДАВАТЬ НОВЫЕ ВЫЧИСЛИТЕЛЬНЫЕ ПРИЗНАКИ?

======================================================================

Главный вопрос:

    State(x) -> readout

против:

    State(x)
        ↓
    взаимодействие узлов
        ↓
    новый State
        ↓
    readout

Проверяем:

1. STATIC
   Исходное представление:

       a = S(x)

2. LINEAR
   Линейное распространение:

       a(t+1) = αa(t) + βS(x) + γW@a(t)

3. NONLINEAR
   Нелинейная динамика:

       a(t+1) =
           tanh(
               αa(t)
               + βS(x)
               + γW@a(t)
           )

4. INTERACTION
   Нелинейное взаимодействие узлов:

       a_i(t+1) =
           tanh(
               αa_i
               + βS_i(x)
               + γΣ_j W_ij a_j
               + δΣ_j W_ij a_i a_j
           )

Главная гипотеза:

    Если INTERACTION стабильно превосходит STATIC
    на задачах, которые STATIC не может решить,

    значит взаимодействие узлов действительно
    создаёт новые вычислительные признаки.

======================================================================
"""

import numpy as np

np.random.seed(42)


# ======================================================================
# 1. TRAJECTORY
# ======================================================================

class Trajectory:

    counter = 0

    def __init__(
        self,
        amplitude,
        frequency,
        phase,
        velocity,
        name=""
    ):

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

        return self.amplitude * np.sin(
            self.frequency * x + self.phase
        )

    def state(self):

        return np.array([
            self.amplitude,
            self.frequency,
            self.phase,
            self.velocity
        ])


# ======================================================================
# 2. ПОСТРОЕНИЕ ПОПУЛЯЦИИ
# ======================================================================

def find_intersections(a, b, x_grid):

    diff = a.value(x_grid) - b.value(x_grid)

    idx = np.where(
        diff[:-1] * diff[1:] < 0
    )[0]

    points = []

    for i in idx:

        x1 = x_grid[i]
        x2 = x_grid[i + 1]

        d1 = diff[i]
        d2 = diff[i + 1]

        xi = x1 - d1 * (
            x2 - x1
        ) / (d2 - d1)

        yi = a.value(xi)

        sa = (
            a.value(xi + 1e-6)
            -
            a.value(xi - 1e-6)
        )

        sb = (
            b.value(xi + 1e-6)
            -
            b.value(xi - 1e-6)
        )

        points.append(
            (
                xi,
                yi,
                sa,
                sb
            )
        )

    return points


def create_child(a, b, inter):

    xi, yi, sa, sb = inter

    sd = abs(sa - sb)

    strength = np.tanh(sd)

    base = (
        a.state()
        +
        b.state()
    ) / 2

    effect = np.array([

        yi * 0.1,

        strength * 0.1,

        xi * 0.05,

        sd * 0.01

    ])

    new_state = base + effect

    new_state[0] = max(
        0.01,
        new_state[0]
    )

    new_state[1] = max(
        0.01,
        new_state[1]
    )

    return Trajectory(
        *new_state
    )


def build_population(
    n_steps=150,
    max_size=120,
    x_grid=None,
    seed=42
):

    rng = np.random.RandomState(seed)

    if x_grid is None:

        x_grid = np.linspace(
            0,
            20,
            4000
        )

    pop = [

        Trajectory(
            1.0,
            1.0,
            0.0,
            0.1,
            "A"
        ),

        Trajectory(
            1.5,
            1.5,
            1.0,
            0.2,
            "B"
        ),

        Trajectory(
            0.8,
            0.7,
            2.0,
            0.3,
            "C"
        ),

        Trajectory(
            1.2,
            1.2,
            3.0,
            0.15,
            "D"
        )

    ]

    memory = {}

    for step in range(n_steps):

        if len(pop) >= max_size:

            break

        i, j = rng.choice(
            len(pop),
            size=2,
            replace=False
        )

        a = pop[i]
        b = pop[j]

        inters = find_intersections(
            a,
            b,
            x_grid
        )

        if not inters:

            continue

        child = create_child(
            a,
            b,
            inters[0]
        )

        key = tuple(
            sorted(
                [
                    a.name,
                    b.name
                ]
            )
        )

        memory[key] = (
            memory.get(key, 0)
            +
            1
        )

        duplicate = any(

            np.linalg.norm(
                child.state()
                -
                c.state()
            )
            < 1e-4

            for c in pop

        )

        if not duplicate:

            pop.append(child)

    return pop, memory


# ======================================================================
# 3. ENCODE INPUT
# ======================================================================

def encode_input(x):

    return Trajectory(

        amplitude=np.exp(
            0.1 * x
        ),

        frequency=1.0,

        phase=0.1 * x,

        velocity=0.0,

        name="X"

    )


# ======================================================================
# 4. БАЗОВОЕ ПРЕДСТАВЛЕНИЕ
# ======================================================================

EVAL_WINDOW = np.linspace(
    0.0,
    12.0,
    400
)

SIGMA = 1.0


def node_response_smoothed(
    curve_x,
    node
):

    cx = curve_x.value(
        EVAL_WINDOW
    )

    ny = node.value(
        EVAL_WINDOW
    )

    distance = np.trapezoid(

        (
            cx
            -
            ny
        ) ** 2,

        EVAL_WINDOW

    ) / (

        EVAL_WINDOW[-1]
        -
        EVAL_WINDOW[0]

    )

    return np.exp(
        -distance / SIGMA
    )


def state_vector(
    x,
    population
):

    curve_x = encode_input(x)

    return np.array([

        node_response_smoothed(
            curve_x,
            node
        )

        for node in population

    ])


# ======================================================================
# 5. МАТРИЦА СВЯЗЕЙ W
# ======================================================================

def build_connectivity(
    population,
    sigma=1.0
):

    n = len(population)

    W = np.zeros(
        (
            n,
            n
        )
    )

    for i in range(n):

        vi = population[i].value(
            EVAL_WINDOW
        )

        for j in range(n):

            if i == j:

                continue

            vj = population[j].value(
                EVAL_WINDOW
            )

            distance = np.trapezoid(

                (
                    vi
                    -
                    vj
                ) ** 2,

                EVAL_WINDOW

            ) / (

                EVAL_WINDOW[-1]
                -
                EVAL_WINDOW[0]

            )

            W[i, j] = np.exp(
                -distance / sigma
            )

    row_sums = W.sum(
        axis=1,
        keepdims=True
    )

    row_sums[
        row_sums == 0
    ] = 1.0

    W = W / row_sums

    return W


# ======================================================================
# 6. STATIC
# ======================================================================

def representation_static(
    x,
    population,
    W
):

    return state_vector(
        x,
        population
    )


# ======================================================================
# 7. LINEAR DYNAMICS
# ======================================================================

def representation_linear(
    x,
    population,
    W,
    T=10
):

    s = state_vector(
        x,
        population
    )

    a = s.copy()

    alpha = 0.5
    beta = 0.5
    gamma = 0.2

    for t in range(T):

        a = (

            alpha * a
            +
            beta * s
            +
            gamma * (
                W @ a
            )

        )

    return a


# ======================================================================
# 8. NONLINEAR DYNAMICS
# ======================================================================

def representation_nonlinear(
    x,
    population,
    W,
    T=10
):

    s = state_vector(
        x,
        population
    )

    a = s.copy()

    alpha = 0.5
    beta = 0.5
    gamma = 0.4

    for t in range(T):

        z = (

            alpha * a
            +
            beta * s
            +
            gamma * (
                W @ a
            )

        )

        a = np.tanh(
            z
        )

    return a


# ======================================================================
# 9. НЕЛИНЕЙНОЕ ПОПАРНОЕ ВЗАИМОДЕЙСТВИЕ
# ======================================================================

def representation_interaction(
    x,
    population,
    W,
    T=10
):

    s = state_vector(
        x,
        population
    )

    a = s.copy()

    alpha = 0.45
    beta = 0.45
    gamma = 0.20
    delta = 0.15

    for t in range(T):

        linear_message = W @ a

        # --------------------------------------------------------------
        # ПОПАРНОЕ ВЗАИМОДЕЙСТВИЕ
        #
        # Каждый узел i взаимодействует с соседями j:
        #
        #       a_i * a_j
        #
        # Это уже нелинейная операция.
        # --------------------------------------------------------------

        interaction = a * (
            W @ a
        )

        z = (

            alpha * a
            +
            beta * s
            +
            gamma * linear_message
            +
            delta * interaction

        )

        a = np.tanh(
            z
        )

    return a


# ======================================================================
# 10. INTERACTION + MULTIPLICATIVE GATING
# ======================================================================

def representation_gated(
    x,
    population,
    W,
    T=10
):

    s = state_vector(
        x,
        population
    )

    a = s.copy()

    alpha = 0.4
    beta = 0.4
    gamma = 0.2

    for t in range(T):

        message = W @ a

        # --------------------------------------------------------------
        # GATING
        #
        # Один узел изменяет чувствительность другого.
        #
        #       gate = sigmoid(W @ a)
        #
        #       a_new = a * gate
        #
        # Это уже не простое сложение сигналов.
        # --------------------------------------------------------------

        gate = 1.0 / (

            1.0
            +
            np.exp(
                -message
            )

        )

        z = (

            alpha * a
            +
            beta * s
            +
            gamma * message

        )

        a = np.tanh(
            z
        )

        a = a * (
            0.5
            +
            gate
        )

    return a


# ======================================================================
# 11. ECHO STATE
# ======================================================================

def representation_echo(
    x,
    population,
    W,
    T=10
):

    s = state_vector(
        x,
        population
    )

    a = s.copy()

    history = []

    alpha = 0.5
    beta = 0.5
    gamma = 0.3

    for t in range(T):

        a = (

            alpha * a
            +
            beta * s
            +
            gamma * (
                W @ a
            )

        )

        history.append(
            a.copy()
        )

    return np.concatenate(
        history
    )


# ======================================================================
# 12. EFFECTIVE RANK
# ======================================================================

def effective_rank(
    F,
    threshold=1e-3
):

    F_centered = (
        F
        -
        F.mean(
            axis=0,
            keepdims=True
        )
    )

    singular_values = np.linalg.svd(
        F_centered,
        compute_uv=False
    )

    if len(singular_values) == 0:

        return 0, singular_values

    threshold_value = (

        singular_values[0]
        *
        threshold

    )

    rank = np.sum(
        singular_values
        >
        threshold_value
    )

    return int(
        rank
    ), singular_values


def diagnose_representation(
    name,
    F
):

    rank, singular_values = effective_rank(
        F
    )

    print()
    print(
        f"--- DIAGNOSTIC: {name} ---"
    )

    print(
        "shape:",
        F.shape
    )

    print(
        "mean:",
        np.mean(F)
    )

    print(
        "std:",
        np.std(F)
    )

    print(
        "min:",
        np.min(F)
    )

    print(
        "max:",
        np.max(F)
    )

    print(
        "effective rank:",
        rank
    )

    print(
        "top singular values:",
        np.round(
            singular_values[:10],
            5
        )
    )


# ======================================================================
# 13. RIDGE READOUT
# ======================================================================

def mse(
    y_true,
    y_pred
):

    return float(
        np.mean(
            (
                y_true
                -
                y_pred
            ) ** 2
        )
    )


def fit_ridge(
    F,
    y,
    alpha
):

    F1 = np.hstack(

        [
            F,
            np.ones(
                (
                    F.shape[0],
                    1
                )
            )
        ]

    )

    n = F1.shape[1]

    I = np.eye(
        n
    )

    # bias не regularize
    I[-1, -1] = 0.0

    w = np.linalg.solve(

        F1.T @ F1
        +
        alpha * I,

        F1.T @ y

    )

    return w


def predict_ridge(
    F,
    w
):

    F1 = np.hstack(

        [
            F,
            np.ones(
                (
                    F.shape[0],
                    1
                )
            )
        ]

    )

    return F1 @ w


def cv_select_alpha(
    F,
    y,
    alphas,
    k=5,
    seed=0
):

    rng = np.random.RandomState(
        seed
    )

    idx = rng.permutation(
        len(y)
    )

    folds = np.array_split(
        idx,
        k
    )

    best_alpha = None
    best_score = np.inf

    for alpha in alphas:

        scores = []

        for i in range(k):

            val_idx = folds[i]

            train_idx = np.concatenate(

                [
                    folds[j]

                    for j in range(k)

                    if j != i

                ]

            )

            w = fit_ridge(

                F[train_idx],
                y[train_idx],
                alpha

            )

            pred = predict_ridge(

                F[val_idx],
                w

            )

            scores.append(

                mse(
                    y[val_idx],
                    pred
                )

            )

        score = np.mean(
            scores
        )

        if score < best_score:

            best_score = score
            best_alpha = alpha

    return best_alpha


def readout_linear(
    F_train,
    y_train,
    F_test
):

    alphas = [

        1e-6,
        1e-5,
        1e-4,
        1e-3,
        1e-2,
        0.1,
        1,
        10,
        100

    ]

    alpha = cv_select_alpha(

        F_train,
        y_train,
        alphas

    )

    w = fit_ridge(

        F_train,
        y_train,
        alpha

    )

    pred_train = predict_ridge(
        F_train,
        w
    )

    pred_test = predict_ridge(
        F_test,
        w
    )

    return (
        pred_train,
        pred_test,
        alpha
    )


# ======================================================================
# 14. TARGET FUNCTIONS
# ======================================================================

TASKS = {

    "x":
        lambda x: x,

    "x^2":
        lambda x: x ** 2,

    "sin(x)":
        lambda x: np.sin(x),

    "exp(0.1x)":
        lambda x: np.exp(
            0.1 * x
        ),

    "2x+1":
        lambda x: 2 * x + 1,

    "sin(x)^2":
        lambda x: np.sin(x) ** 2,

    "x*sin(x)":
        lambda x: x * np.sin(x),

}


# ======================================================================
# 15. BUILD REPRESENTATIONS
# ======================================================================

def build_representation_dataset(
    xs,
    population,
    W,
    representation_fn
):

    return np.array([

        representation_fn(
            x,
            population,
            W
        )

        for x in xs

    ])


# ======================================================================
# 16. MAIN EXPERIMENT
# ======================================================================

if __name__ == "__main__":

    print(
        "Строим популяцию..."
    )

    x_grid = np.linspace(
        -10,
        10,
        6000
    )

    population, memory = build_population(

        n_steps=150,
        max_size=120,
        x_grid=x_grid,
        seed=42

    )

    print()

    print(
        "Популяция:",
        len(population),
        "узлов"
    )

    print(
        "Связей в памяти:",
        len(memory)
    )


    # ------------------------------------------------------------------
    # BUILD W
    # ------------------------------------------------------------------

    print()

    print(
        "Строим W..."
    )

    W = build_connectivity(
        population
    )

    print(
        "W:",
        W.shape
    )

    print(
        "Средняя ненулевая связь:",
        W[W > 0].mean()
    )


    # ------------------------------------------------------------------
    # TRAIN / TEST
    # ------------------------------------------------------------------

    x_train = np.linspace(
        -4,
        4,
        80
    )

    x_extrap = np.linspace(
        4.5,
        8,
        40
    )


    # ------------------------------------------------------------------
    # REPRESENTATIONS
    # ------------------------------------------------------------------

    representations = {

        "static":
            lambda x, p, w:
                representation_static(
                    x,
                    p,
                    w
                ),

        "linear":
            lambda x, p, w:
                representation_linear(
                    x,
                    p,
                    w
                ),

        "nonlinear":
            lambda x, p, w:
                representation_nonlinear(
                    x,
                    p,
                    w
                ),

        "interaction":
            lambda x, p, w:
                representation_interaction(
                    x,
                    p,
                    w
                ),

        "gated":
            lambda x, p, w:
                representation_gated(
                    x,
                    p,
                    w
                ),

        "echo":
            lambda x, p, w:
                representation_echo(
                    x,
                    p,
                    w
                )

    }


    train_features = {}
    test_features = {}


    print()

    print(
        "СТРОИМ ПРЕДСТАВЛЕНИЯ..."
    )


    for name, fn in representations.items():

        print()

        print(
            "  ",
            name
        )

        F_train = build_representation_dataset(

            x_train,
            population,
            W,
            fn

        )

        F_test = build_representation_dataset(

            x_extrap,
            population,
            W,
            fn

        )

        train_features[name] = F_train
        test_features[name] = F_test

        diagnose_representation(

            name,
            F_train

        )


    # ------------------------------------------------------------------
    # TEST TASKS
    # ------------------------------------------------------------------

    print()

    print(
        "=" * 110
    )

    print(
        "P25: НЕЛИНЕЙНОЕ ВЗАИМОДЕЙСТВИЕ УЗЛОВ"
    )

    print(
        "=" * 110
    )

    names = list(
        representations.keys()
    )

    header = (

        f"{'TASK':<16}"

        +
        "".join(

            f"{name:>16}"

            for name in names

        )

    )

    print(
        header
    )

    print(
        "-" * 110
    )


    results = {}


    for task_name, target_fn in TASKS.items():

        y_train = target_fn(
            x_train
        )

        y_test = target_fn(
            x_extrap
        )

        task_results = {}


        for name in names:

            pred_train, pred_test, alpha = readout_linear(

                train_features[name],
                y_train,
                test_features[name]

            )

            error = mse(
                y_test,
                pred_test
            )

            task_results[name] = error


        results[task_name] = task_results


        row = (

            f"{task_name:<16}"

            +
            "".join(

                f"{task_results[name]:>16.6f}"

                for name in names

            )

        )

        print(
            row
        )


    # ------------------------------------------------------------------
    # WINNERS
    # ------------------------------------------------------------------

    print()

    print(
        "=" * 110
    )

    print(
        "ПОБЕДИТЕЛИ"
    )

    print(
        "=" * 110
    )


    wins = {

        name: 0

        for name in names

    }


    for task_name, task_results in results.items():

        winner = min(

            task_results,
            key=task_results.get

        )

        wins[winner] += 1

        print()

        print(
            task_name
        )

        for name in names:

            print(

                f"  {name:<16}"
                f"MSE = "
                f"{task_results[name]:.6f}"

            )

        print()

        print(
            "  ЛУЧШИЙ:",
            winner
        )


    # ------------------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------------------

    print()

    print(
        "=" * 110
    )

    print(
        "СВОДКА ПОБЕД"
    )

    print(
        "=" * 110
    )


    for name in names:

        print(

            f"{name:<16}:"
            f"{wins[name]}"

        )


    # ------------------------------------------------------------------
    # CRITICAL TEST
    # ------------------------------------------------------------------

    print()

    print(
        "=" * 110
    )

    print(
        "КЛЮЧЕВОЙ ТЕСТ"
    )

    print(
        "=" * 110
    )

    static_wins = wins[
        "static"
    ]

    nonlinear_wins = wins[
        "nonlinear"
    ]

    interaction_wins = wins[
        "interaction"
    ]

    gated_wins = wins[
        "gated"
    ]


    print()

    print(
        "STATIC wins:",
        static_wins
    )

    print(
        "NONLINEAR wins:",
        nonlinear_wins
    )

    print(
        "INTERACTION wins:",
        interaction_wins
    )

    print(
        "GATED wins:",
        gated_wins
    )


    print()

    if interaction_wins > static_wins:

        print(
            ">>> ПОДТВЕРЖДЕНИЕ ГИПОТЕЗЫ"
        )

        print()

        print(
            "Нелинейное взаимодействие узлов"
        )

        print(
            "создало вычислительное преимущество"
        )

        print(
            "над исходным статическим State(x)."
        )

    elif gated_wins > static_wins:

        print(
            ">>> GATING ПОКАЗАЛ ПРЕИМУЩЕСТВО"
        )

        print()

        print(
            "Модуляция активности узлов"
        )

        print(
            "может быть полезнее простого"
        )

        print(
            "попарного взаимодействия."
        )

    else:

        print(
            ">>> ГИПОТЕЗА НЕ ПОДТВЕРЖДЕНА"
        )

        print()

        print(
            "Статическое представление"
        )

        print(
            "пока остаётся сильнее."
        )

        print()

        print(
            "Следующий вопрос:"
        )

        print(
            "недостаточно ли разнообразна сама популяция?"
        )


    print()

    print(
        "=" * 110
    )

    print(
        "P25 ЗАВЕРШЁН"
    )

    print(
        "=" * 110
    )