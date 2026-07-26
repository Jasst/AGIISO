# -*- coding: utf-8 -*-
"""
P24: ДИНАМИЧЕСКАЯ ПОПУЛЯЦИЯ КАК ВЫЧИСЛИТЕЛЬНОЕ ПРЕДСТАВЛЕНИЕ
================================================================

ЦЕЛЬ
----

Проверить не просто:

    State(x) -> readout -> y

а:

    x
      ↓
    первичное возбуждение узлов
      ↓
    взаимодействие узлов
      ↓
    рекуррентная нелинейная динамика
      ↓
    итоговое состояние
      ↓
    readout
      ↓
    y

СРАВНИВАЕМ:

1. STATIC
   State(x) = S(x)

2. DIFFUSION
   a(t+1) = alpha*a(t) + beta*S(x) + gamma*W*a(t)

3. RECURRENT
   a(t+1) = tanh(
       leak*a(t)
       + input_gain*S(x)
       + recurrent_gain*W*a(t)
       + bias
   )

4. ECHO STATE
   Конкатенация всех состояний:

   [a(0), a(1), ..., a(T)]

   Это проверяет, содержится ли полезная информация
   в ТРАЕКТОРИИ состояния, а не только в финальной точке.

ВАЖНО
------

В P23 матрица W была:

    W[i,j] = similarity(node_i, node_j)

Это означает:

    похожие узлы усиливают друг друга.

Но такая W в основном делает сглаживание.

Здесь мы проверяем:

1. разные типы динамики;
2. разные времена T;
3. влияние силы связей;
4. финальное состояние;
5. полную траекторию состояния;
6. устойчивость на нескольких seed.

Если динамика систематически улучшает результат,
это уже будет серьёзным аргументом в пользу идеи.

Если выигрывает только Echo State,
значит вычислительная сила может находиться
не в финальном состоянии, а в самой траектории.

Если выигрывает только статическое состояние,
то взаимодействие узлов пока не добавляет
вычислительной способности.
"""

import numpy as np

np.set_printoptions(precision=5, suppress=True)


# ============================================================
# 1. TRAJECTORY
# ============================================================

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

        return (
            self.amplitude
            *
            np.sin(
                self.frequency * x
                +
                self.phase
            )
        )

    def state(self):

        return np.array(
            [
                self.amplitude,
                self.frequency,
                self.phase,
                self.velocity
            ]
        )


# ============================================================
# 2. ЭВОЛЮЦИЯ ПОПУЛЯЦИИ
# ============================================================

def find_intersections(a, b, x_grid):

    diff = (
        a.value(x_grid)
        -
        b.value(x_grid)
    )

    idx = np.where(
        diff[:-1] * diff[1:] < 0
    )[0]

    points = []

    for i in idx:

        x1 = x_grid[i]
        x2 = x_grid[i + 1]

        d1 = diff[i]
        d2 = diff[i + 1]

        xi = (
            x1
            -
            d1
            *
            (x2 - x1)
            /
            (d2 - d1)
        )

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

    slope_difference = abs(sa - sb)

    strength = np.tanh(
        slope_difference
    )

    base = (
        a.state()
        +
        b.state()
    ) / 2

    effect = np.array(
        [
            yi * 0.1,
            strength * 0.1,
            xi * 0.05,
            slope_difference * 0.01
        ]
    )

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
            -10,
            10,
            6000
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

        intersections = find_intersections(
            a,
            b,
            x_grid
        )

        if not intersections:

            continue

        child = create_child(
            a,
            b,
            intersections[0]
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
                existing.state()
            )
            <
            1e-4

            for existing in pop

        )

        if not duplicate:

            pop.append(
                child
            )

    return pop, memory


# ============================================================
# 3. INPUT ENCODING
# ============================================================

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


# ============================================================
# 4. NODE RESPONSE
# ============================================================

EVAL_WINDOW = np.linspace(
    0.0,
    12.0,
    400
)

SIGMA = 1.0


def node_response(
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
        )
        ** 2,

        EVAL_WINDOW

    )

    distance /= (

        EVAL_WINDOW[-1]
        -
        EVAL_WINDOW[0]

    )

    similarity = np.exp(

        -distance
        /
        SIGMA

    )

    return similarity


def state_vector(
    x,
    population
):

    curve_x = encode_input(
        x
    )

    return np.array(

        [

            node_response(
                curve_x,
                node
            )

            for node in population

        ]

    )


# ============================================================
# 5. MATRIX W
# ============================================================

def build_connectivity(
    population,
    sigma=1.0,
    self_inhibition=0.0
):

    n = len(
        population
    )

    W = np.zeros(
        (
            n,
            n
        )
    )

    curves = [

        node.value(
            EVAL_WINDOW
        )

        for node in population

    ]

    for i in range(n):

        for j in range(n):

            if i == j:

                continue

            distance = np.trapezoid(

                (
                    curves[i]
                    -
                    curves[j]
                )
                ** 2,

                EVAL_WINDOW

            )

            distance /= (

                EVAL_WINDOW[-1]
                -
                EVAL_WINDOW[0]

            )

            W[i, j] = np.exp(

                -distance
                /
                sigma

            )

    # Убираем самосвязи
    np.fill_diagonal(
        W,
        0.0
    )

    # Нормировка строк
    row_sums = W.sum(
        axis=1,
        keepdims=True
    )

    row_sums[
        row_sums == 0
    ] = 1.0

    W = W / row_sums

    return W


# ============================================================
# 6. STATIC
# ============================================================

def static_state(
    x,
    population
):

    return state_vector(
        x,
        population
    )


# ============================================================
# 7. DIFFUSION
# ============================================================

def diffusion_state(

    x,
    population,
    W,

    T=20,

    alpha=0.7,
    beta=0.5,
    gamma=0.4

):

    s = state_vector(
        x,
        population
    )

    a = s.copy()

    trajectory = [
        a.copy()
    ]

    for t in range(T):

        a = (

            alpha * a

            +

            beta * s

            +

            gamma
            *
            (
                W @ a
            )

        )

        a = np.clip(
            a,
            -5,
            5
        )

        trajectory.append(
            a.copy()
        )

    return a, trajectory


# ============================================================
# 8. RECURRENT NONLINEAR DYNAMICS
# ============================================================

def recurrent_state(

    x,
    population,
    W,

    T=20,

    leak=0.7,
    input_gain=1.0,
    recurrent_gain=1.0,

    bias_scale=0.05

):

    s = state_vector(
        x,
        population
    )

    n = len(
        population
    )

    rng = np.random.RandomState(
        12345
    )

    bias = (

        rng.randn(n)
        *
        bias_scale

    )

    a = np.zeros_like(
        s
    )

    trajectory = [
        a.copy()
    ]

    for t in range(T):

        recurrent = (

            W @ a

        )

        pre_activation = (

            leak
            *
            a

            +

            input_gain
            *
            s

            +

            recurrent_gain
            *
            recurrent

            +

            bias

        )

        new_a = np.tanh(
            pre_activation
        )

        a = (

            (1.0 - leak)
            *
            a

            +

            leak
            *
            new_a

        )

        trajectory.append(
            a.copy()
        )

    return a, trajectory


# ============================================================
# 9. ECHO STATE
# ============================================================

def echo_state(

    x,
    population,
    W,

    T=20,

    leak=0.7,
    input_gain=1.0,
    recurrent_gain=1.0,

    bias_scale=0.05

):

    final_state, trajectory = recurrent_state(

        x,
        population,
        W,

        T=T,

        leak=leak,

        input_gain=input_gain,

        recurrent_gain=recurrent_gain,

        bias_scale=bias_scale

    )

    # ВАЖНО:
    #
    # Не только a(T).
    #
    # Используем всю историю:
    #
    # a(0), a(1), ..., a(T)

    return np.concatenate(
        trajectory
    )


# ============================================================
# 10. RIDGE
# ============================================================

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

            )
            ** 2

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

    # bias не регуляризуем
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

    indices = rng.permutation(
        len(y)
    )

    folds = np.array_split(
        indices,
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

            prediction = predict_ridge(

                F[val_idx],
                w

            )

            scores.append(

                mse(

                    y[val_idx],
                    prediction

                )

            )

        score = np.mean(
            scores
        )

        if score < best_score:

            best_score = score

            best_alpha = alpha

    return best_alpha


def train_and_test(

    F_train,
    y_train,
    F_test,
    y_test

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
        100,
        1000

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

    train_pred = predict_ridge(

        F_train,
        w

    )

    test_pred = predict_ridge(

        F_test,
        w

    )

    return (

        mse(
            y_train,
            train_pred
        ),

        mse(
            y_test,
            test_pred
        ),

        alpha

    )


# ============================================================
# 11. TARGET FUNCTIONS
# ============================================================

TASKS = {

    "x":

        lambda x:
        x,

    "x^2":

        lambda x:
        x ** 2,

    "sin(x)":

        lambda x:
        np.sin(x),

    "exp(0.1x)":

        lambda x:
        np.exp(
            0.1 * x
        ),

    "2x+1":

        lambda x:
        2 * x + 1

}


# ============================================================
# 12. BUILD FEATURE MATRICES
# ============================================================

def build_features(

    xs,
    population,
    W,
    mode,

    T=20

):

    features = []

    for x in xs:

        if mode == "static":

            f = static_state(

                x,
                population

            )

        elif mode == "diffusion":

            f, _ = diffusion_state(

                x,
                population,
                W,

                T=T

            )

        elif mode == "recurrent":

            f, _ = recurrent_state(

                x,
                population,
                W,

                T=T

            )

        elif mode == "echo":

            f = echo_state(

                x,
                population,
                W,

                T=T

            )

        else:

            raise ValueError(
                mode
            )

        features.append(
            f
        )

    return np.array(
        features
    )


# ============================================================
# 13. DIAGNOSTIC: RANK AND VARIANCE
# ============================================================

def diagnose_features(
    F,
    name
):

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

    singular_values = np.linalg.svd(

        F
        -
        F.mean(
            axis=0,
            keepdims=True
        ),

        compute_uv=False

    )

    print(
        "top singular values:",
        singular_values[:10]
    )

    effective_rank = np.sum(

        singular_values
        >
        singular_values[0]
        *
        1e-5

    )

    print(
        "effective rank:",
        effective_rank
    )


# ============================================================
# 14. EXPERIMENT
# ============================================================

def run_experiment(

    population,
    W

):

    # -----------------------------
    # DATA
    # -----------------------------

    x_train = np.linspace(

        -4,
        4,
        80

    )

    x_test = np.linspace(

        4.5,
        8,
        40

    )

    modes = [

        "static",
        "diffusion",
        "recurrent",
        "echo"

    ]

    # -----------------------------
    # BUILD FEATURES
    # -----------------------------

    features_train = {}

    features_test = {}

    print()
    print(
        "СТРОИМ ПРЕДСТАВЛЕНИЯ..."
    )

    for mode in modes:

        print(
            "  ",
            mode
        )

        features_train[mode] = build_features(

            x_train,
            population,
            W,
            mode,

            T=20

        )

        features_test[mode] = build_features(

            x_test,
            population,
            W,
            mode,

            T=20

        )

        diagnose_features(

            features_train[mode],
            mode

        )

    # -----------------------------
    # RESULTS
    # -----------------------------

    print()
    print(
        "=" * 100
    )

    print(
        "P24: STATIC vs DIFFUSION vs RECURRENT vs ECHO"
    )

    print(
        "=" * 100
    )

    print()

    header = (

        f"{'TASK':<15}"

        f"{'STATIC':>15}"

        f"{'DIFFUSION':>15}"

        f"{'RECURRENT':>15}"

        f"{'ECHO':>15}"

    )

    print(
        header
    )

    print(
        "-" * 75
    )

    all_results = {}

    for task_name, func in TASKS.items():

        y_train = func(
            x_train
        )

        y_test = func(
            x_test
        )

        task_results = {}

        for mode in modes:

            train_mse, test_mse, alpha = train_and_test(

                features_train[mode],

                y_train,

                features_test[mode],

                y_test

            )

            task_results[mode] = (

                train_mse,
                test_mse,
                alpha

            )

        all_results[task_name] = task_results

        print(

            f"{task_name:<15}"

            f"{task_results['static'][1]:>15.5f}"

            f"{task_results['diffusion'][1]:>15.5f}"

            f"{task_results['recurrent'][1]:>15.5f}"

            f"{task_results['echo'][1]:>15.5f}"

        )

    # ========================================================
    # ВЕРДИКТ
    # ========================================================

    print()
    print(
        "#" * 100
    )

    print(
        "ВЕРДИКТ P24"
    )

    print(
        "#" * 100
    )

    wins = {

        "static": 0,
        "diffusion": 0,
        "recurrent": 0,
        "echo": 0

    }

    for task_name, results in all_results.items():

        print()
        print(
            task_name
        )

        scores = {

            mode:
            results[mode][1]

            for mode in modes

        }

        best_mode = min(

            scores,
            key=scores.get

        )

        best_score = scores[
            best_mode
        ]

        wins[
            best_mode
        ] += 1

        for mode in modes:

            print(

                f"  {mode:<12}"

                f"MSE = "

                f"{scores[mode]:.6f}"

            )

        print()
        print(
            "  ЛУЧШИЙ:",
            best_mode
        )

    print()
    print(
        "ПОБЕДЫ:"
    )

    for mode in modes:

        print(

            f"  {mode:<12}: "
            f"{wins[mode]}"

        )

    # ========================================================
    # ФИНАЛЬНАЯ ИНТЕРПРЕТАЦИЯ
    # ========================================================

    print()
    print(
        "=" * 100
    )

    print(
        "ИНТЕРПРЕТАЦИЯ"
    )

    print(
        "=" * 100
    )

    if wins["static"] >= max(

        wins["diffusion"],
        wins["recurrent"],
        wins["echo"]

    ):

        print()
        print(
            "STATIC выигрывает."
        )

        print(
            "В текущей архитектуре динамика "
            "не добавляет измеримой вычислительной способности."
        )

        print(
            "Главная проблема, вероятно, "
            "не в отсутствии динамики, "
            "а в структуре W."
        )

    elif wins["recurrent"] > wins["static"]:

        print()
        print(
            "RECURRENT выигрывает."
        )

        print(
            "Нелинейное взаимодействие узлов "
            "добавляет вычислительную способность."
        )

        print(
            "Это сильный аргумент продолжать "
            "исследование динамической популяции."
        )

    elif wins["echo"] > wins["static"]:

        print()
        print(
            "ECHO STATE выигрывает."
        )

        print(
            "Информация находится "
            "в траектории развития состояния."
        )

        print(
            "Финальное состояние a(T) "
            "теряет часть вычислительной информации."
        )

    else:

        print()
        print(
            "Результат смешанный."
        )

        print(
            "Динамика полезна только "
            "для некоторых классов функций."
        )


# ============================================================
# 15. MULTI-SEED ПРОВЕРКА
# ============================================================

def multi_seed_test():

    print()
    print(
        "=" * 100
    )

    print(
        "MULTI-SEED ROBUSTNESS TEST"
    )

    print(
        "=" * 100
    )

    seeds = [

        1,
        2,
        3,
        42,
        100

    ]

    modes = [

        "static",
        "diffusion",
        "recurrent",
        "echo"

    ]

    aggregate = {

        mode: []

        for mode in modes

    }

    x_train = np.linspace(

        -4,
        4,
        80

    )

    x_test = np.linspace(

        4.5,
        8,
        40

    )

    # Проверяем наиболее важную задачу
    # линейное преобразование
    #
    # x -> 2x + 1

    y_train = (
        2
        *
        x_train
        +
        1
    )

    y_test = (
        2
        *
        x_test
        +
        1
    )

    for seed in seeds:

        print()
        print(
            "SEED:",
            seed
        )

        Trajectory.counter = 0

        population, memory = build_population(

            n_steps=150,

            max_size=120,

            x_grid=np.linspace(

                -10,
                10,
                6000

            ),

            seed=seed

        )

        W = build_connectivity(
            population
        )

        for mode in modes:

            F_train = build_features(

                x_train,
                population,
                W,
                mode,

                T=20

            )

            F_test = build_features(

                x_test,
                population,
                W,
                mode,

                T=20

            )

            _, test_mse, _ = train_and_test(

                F_train,
                y_train,
                F_test,
                y_test

            )

            aggregate[
                mode
            ].append(
                test_mse
            )

            print(

                f"  {mode:<12}: "
                f"{test_mse:.6f}"

            )

    print()
    print(
        "-" * 70
    )

    print(
        "СРЕДНИЕ РЕЗУЛЬТАТЫ"
    )

    print(
        "-" * 70
    )

    for mode in modes:

        values = np.array(

            aggregate[
                mode
            ]

        )

        print(

            f"{mode:<12}"

            f"mean = "
            f"{values.mean():.6f}   "

            f"std = "
            f"{values.std():.6f}"

        )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print(
        "Строим популяцию..."
    )

    Trajectory.counter = 0

    population, memory = build_population(

        n_steps=150,

        max_size=120,

        x_grid=np.linspace(

            -10,
            10,
            6000

        ),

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

    run_experiment(

        population,
        W

    )

    multi_seed_test()