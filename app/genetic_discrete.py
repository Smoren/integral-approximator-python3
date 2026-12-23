"""Дискретный генетический алгоритм поиска дерева-кандидата.

Отличие от app.genetic: числовые значения не оптимизируются непрерывно,
а выбираются только из дискретного набора — целых чисел и известных
математических констант. Параметры (узлы 'param') заменяются константами
из этого набора; fitness считается сразу по дереву.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from app.crossover import crossover
from app.fitness import FitnessConfig, fitness_and_mse
from app.genetic import GeneticResult, Individual
from app.mutation import (
    LeafFactory,
    duplicate_gene,
    insert_operation,
    mutate_leaf,
    reduce_branch,
    reduce_node,
)
from app.node import Node
from app.ops import UNARY_OPS, is_leaf
from app.parser import tokenize
from app.tree_ops import (
    Path,
    apply_neutral_reductions,
    clone,
    depth,
    get_at,
    iter_nodes,
    replace_at,
    size,
)

# Известные математические константы, доступные как числовые значения.
KNOWN_CONSTANTS: dict[str, float] = {
    'pi': math.pi,
    '2*pi': 2.0 * math.pi,
    'pi/2': math.pi / 2.0,
    'pi/3': math.pi / 3.0,
    'pi/4': math.pi / 4.0,
    'pi^2': math.pi * math.pi,
    'e': math.e,
    'sqrt(2)': math.sqrt(2.0),
    'sqrt(3)': math.sqrt(3.0),
    'sqrt(5)': math.sqrt(5.0),
    'phi': (1.0 + math.sqrt(5.0)) / 2.0,
    'ln(2)': math.log(2.0),
    'ln(10)': math.log(10.0),
}


@dataclass
class DiscreteValues:
    """Набор допустимых числовых значений: целые и известные константы."""

    # Диапазон целых значений (включительно): (-5, 5) -> -5..5.
    integer_range: tuple[int, int] = (-5, 5)
    # Именованные математические константы: имя -> значение.
    # Используется и для генерации значений, и для restore_constant_names.
    constants: dict[str, float] = field(
        default_factory=lambda: dict(KNOWN_CONSTANTS)
    )
    # Вероятность выбора целого числа при сэмплировании значения
    # (остальная вероятность — случайная константа из constants).
    integer_probability: float = 0.5

    def integers(self) -> list[int]:
        """Список целых значений из заданного диапазона."""
        low: int
        high: int
        low, high = self.integer_range
        if low > high:
            return []
        return list(range(low, high + 1))

    def all_values(self) -> list[float]:
        """Все допустимые числовые значения."""
        values: list[float] = [float(i) for i in self.integers()]
        values.extend(float(v) for v in self.constants.values())
        return values

    def sample(self, rng: np.random.Generator) -> float:
        """Случайное допустимое значение."""
        integers: list[int] = self.integers()
        use_integer: bool = bool(integers) and (
            not self.constants or rng.random() < self.integer_probability
        )
        if use_integer:
            return float(integers[int(rng.integers(len(integers)))])
        if not self.constants:
            raise ValueError("Дискретный набор значений пуст")
        names: list[str] = list(self.constants)
        name: str = names[int(rng.integers(len(names)))]
        return float(self.constants[name])

    def is_integer_value(self, value: float) -> bool:
        """True, если значение можно считать целым."""
        return abs(value - round(value)) <= 1e-9

    def is_allowed(self, value: float) -> bool:
        """True, если значение входит в допустимый набор."""
        return any(abs(value - allowed) <= 1e-9 for allowed in self.all_values())

    def nearest(self, value: float) -> float:
        """Ближайшее допустимое значение."""
        values: list[float] = self.all_values()
        if not values:
            raise ValueError("Дискретный набор значений пуст")
        return min(values, key=lambda allowed: abs(allowed - value))


@dataclass
class DiscreteGAConfig:
    """Настройки дискретного генетического алгоритма."""

    # --- Базовые параметры эволюции ---
    # Число особей в популяции на каждом поколении.
    population_size: int = 30
    # Число поколений (полных циклов отбор -> скрещивание -> мутация).
    generations: int = 20
    # Размер турнира при отборе родителей: из случайной выборки
    # tournament_size особей побеждает лучшая по fitness.
    # Больше — отбор жёстче, разнообразие падает.
    tournament_size: int = 3
    # Сколько лучших особей переходит в следующее поколение без изменений.
    # Слишком большой элитизм сжимает популяцию и ускоряет преждевременную сходимость.
    elitism: int = 2
    # Вероятность скрещивания двух родителей (иначе потомки — точные копии).
    crossover_probability: float = 0.7
    # Вероятность применения мутации к каждому потомку.
    mutation_probability: float = 0.5

    # --- Ограничения на структуру дерева ---
    # Максимальное число узлов в дереве; деревья крупнее отбрасываются.
    max_size: int | None = 50
    # Максимальная глубина дерева; None — не ограничивать.
    max_depth: int | None = 10
    # Настройки fitness: штрафы за размер/глубину и их веса.
    fitness: FitnessConfig = field(default_factory=FitnessConfig)
    # Печатать прогресс по поколениям.
    verbose: bool = True

    # --- Дискретные значения ---
    # Набор допустимых чисел: целые из integer_range + именованные константы.
    values: DiscreteValues = field(default_factory=DiscreteValues)
    # Вероятность того, что новый лист будет переменной x, а не константой
    # (используется фабрикой листьев при мутациях).
    leaf_x_probability: float = 0.3
    # Вероятность локального шага ±1 при мутации целой константы
    # (иначе новое значение выбирается случайно из всего набора).
    local_step_probability: float = 0.5

    # --- Операторы мутации ---
    # Относительные веса выбора оператора при каждой мутации:
    # чем больше вес, тем чаще оператор выбирается.
    weights: dict[str, float] = field(
        default_factory=lambda: {
            'mutate_constant': 2.0,
            'mutate_leaf': 1.0,
            'mutate_operator': 1.0,
            'insert_operation': 1.0,
            'reduce_branch': 1.0,
            'reduce_node': 1.0,
            'duplicate_gene': 1.0,
        }
    )
    # Операции, разрешённые для дупликации гена (дублируется поддерево).
    duplicate_ops: tuple[str, ...] = ('+', '*')
    # Унарные операции, доступные mutate_operator (sin, cos, exp, sqrt, ln).
    unary_ops: tuple[str, ...] = UNARY_OPS
    # Бинарные операции, доступные mutate_operator.
    binary_ops: tuple[str, ...] = ('+', '-', '*', '/', '^')
    # Сколько раз мутация пытается получить дерево, укладывающееся в лимиты,
    # прежде чем вернуть исходное дерево без изменений.
    max_attempts: int = 10

    # --- Инициализация и отбор ---
    # Ramped half-and-half: половина начальной популяции «простая»
    # (0-1 мутаций от затравки), половина «сложная» (2-5 мутаций).
    # Увеличивает разнообразие и борется с преждевременной сходимостью.
    ramped_init: bool = False
    # Лексикографический отбор: сначала минимизируем MSE, при равенстве
    # (в пределах mse_tolerance) — минимизируем размер дерева.
    # Убирает ручной подбор size_penalty и попутно сжимает деревья.
    lexicographic: bool = False
    # Относительный допуск MSE для лексикографического отбора: если MSE
    # двух особей отличается меньше чем на mse_tolerance (долю), считается
    # что они равны по точности, и побеждает меньшее дерево.
    mse_tolerance: float = 0.05

    # --- Точности редукций (приоритетная редукция ветвей) ---
    # Порог «почти нуля»: ветвь, умножаемая на число |c| <= tol, считается неактивной.
    zero_tolerance: float = 1e-3
    # Во сколько раз boosting повышает вероятность выбора неактивных/константных
    # ветвей при редукции (чем больше, тем агрессивнее вырезание).
    inactive_boost: float = 5.0
    # Порог для нейтральных элементов (0/1 в T+0, T*1, T^1 и т.п.).
    neutral_tolerance: float = 1e-3
    # Порог «ветвь постоянна по x»: std значений на сетке <= tol * scale.
    constant_tolerance: float = 1e-3
    # Применять нейтральные редукции (T+0 -> T и т.п.) перед подсчётом fitness.
    apply_neutral_reductions: bool = True


def discretize(
    tree: Node,
    values: DiscreteValues,
    rng: np.random.Generator,
) -> Node:
    """Заменяет параметры и недопустимые константы дискретными значениями.

    Одинаковые имена параметров получают одно и то же значение. Константы,
    не входящие в набор values, заменяются ближайшим допустимым значением.
    """
    param_values: dict[str, float] = {}

    def rec(node: Node) -> Node:
        if node.op == 'param':
            assert node.name is not None
            if node.name not in param_values:
                param_values[node.name] = values.sample(rng)
            return Node('const', value=param_values[node.name])
        if node.op == 'const':
            assert node.value is not None
            if values.is_allowed(node.value):
                return Node('const', value=float(node.value))
            return Node('const', value=values.nearest(node.value))

        left: Node | None = rec(node.left) if node.left is not None else None
        right: Node | None = rec(node.right) if node.right is not None else None
        return Node(node.op, left=left, right=right, value=node.value, name=node.name)

    return rec(tree)


def restore_constant_names(
    expr: str,
    values: DiscreteValues | None = None,
    tol: float = 5e-5,
) -> str:
    """Заменяет числа в строке формулы именами известных констант.

    На вход принимает строку формулы (например, вывод format_with_values),
    возвращает строку, где числа, совпадающие с константами из values.constants
    (по умолчанию KNOWN_CONSTANTS), заменены на их имена: 2.2361 -> sqrt5.

    Допуск tol нужен, потому что format_with_values печатает числа с 4 знаками
    после запятой.
    """
    constants: Mapping[str, float] = (
        values.constants if values is not None else KNOWN_CONSTANTS
    )
    # Сначала самые точные совпадения: если два имени дают близкие значения,
    # выбираем ближайшее.
    items: list[tuple[str, float]] = sorted(
        constants.items(), key=lambda item: abs(item[1])
    )

    pieces: list[str] = []
    last_pos: int = 0
    for token_type, text, pos in tokenize(expr):
        if token_type != 'NUMBER' or text is None:
            continue
        try:
            number: float = float(text)
        except ValueError:
            continue
        best_name: str | None = None
        best_diff: float = float('inf')
        for name, constant in items:
            diff: float = abs(number - constant)
            if diff <= tol and diff < best_diff:
                best_diff = diff
                best_name = name
        if best_name is None:
            continue
        pieces.append(expr[last_pos:pos])
        pieces.append(best_name)
        last_pos = pos + len(text)
    pieces.append(expr[last_pos:])
    return ''.join(pieces)


def tree_key(node: Node) -> str:
    """Точный ключ дерева для кэша (учитывает значения констант)."""
    if node.op == 'x':
        return 'x'
    if node.op == 'const':
        return f"const:{node.value!r}"
    if node.op == 'param':
        return f"param:{node.name}:{node.value!r}"
    left: str = tree_key(node.left) if node.left is not None else ''
    right: str = tree_key(node.right) if node.right is not None else ''
    return f"{node.op}({left},{right})"


def make_discrete_leaf_factory(
    values: DiscreteValues,
    x_probability: float = 0.3,
) -> LeafFactory:
    """Фабрика листьев: x или константа из дискретного набора."""

    def factory(tree: Node, rng: np.random.Generator) -> Node:
        if rng.random() < x_probability:
            return Node('x')
        return Node('const', value=values.sample(rng))

    return factory


def mutate_constant(
    tree: Node,
    rng: np.random.Generator,
    values: DiscreteValues,
    *,
    local_step_probability: float = 0.5,
) -> tuple[Node, dict[str, str]]:
    """Меняет значение случайной константы на другое допустимое.

    Для целых значений с вероятностью local_step_probability делается
    локальный шаг ±1, чтобы обеспечить постепенный поиск коэффициентов.
    """
    const_paths: list[Path] = [
        path for path, node in iter_nodes(tree) if node.op == 'const'
    ]
    if not const_paths:
        return clone(tree), {}

    path: Path = const_paths[int(rng.integers(len(const_paths)))]
    node: Node = get_at(tree, path)
    assert node.value is not None
    current: float = node.value
    new_value: float | None = None

    if rng.random() < local_step_probability and values.is_integer_value(current):
        step: int = -1 if rng.random() < 0.5 else 1
        candidate: float = float(round(current) + step)
        if values.is_allowed(candidate):
            new_value = candidate

    if new_value is None:
        new_value = values.sample(rng)

    return replace_at(tree, path, Node('const', value=new_value)), {}


def mutate_operator(
    tree: Node,
    rng: np.random.Generator,
    *,
    unary_ops: tuple[str, ...] = UNARY_OPS,
    binary_ops: tuple[str, ...] = ('+', '-', '*', '/', '^'),
) -> tuple[Node, dict[str, str]]:
    """Заменяет операцию в случайном внутреннем узле на другую той же арности."""
    internal: list[Path] = [
        path for path, node in iter_nodes(tree) if not is_leaf(node.op)
    ]
    if not internal:
        return clone(tree), {}

    path: Path = internal[int(rng.integers(len(internal)))]
    node: Node = get_at(tree, path)

    if node.right is None:
        candidates: list[str] = [op for op in unary_ops if op != node.op]
        if not candidates:
            return clone(tree), {}
        new_op: str = candidates[int(rng.integers(len(candidates)))]
        new_node: Node = Node(new_op, left=node.left)
    else:
        candidates = [op for op in binary_ops if op != node.op]
        if not candidates:
            return clone(tree), {}
        new_op = candidates[int(rng.integers(len(candidates)))]
        new_node = Node(new_op, left=node.left, right=node.right)

    return replace_at(tree, path, new_node), {}


def _fits_limits(tree: Node, config: DiscreteGAConfig) -> bool:
    """Проверяет, укладывается ли дерево в заданные лимиты."""
    if config.max_size is not None and size(tree) > config.max_size:
        return False
    if config.max_depth is not None and depth(tree) > config.max_depth:
        return False
    return True


def discrete_mutate(
    tree: Node,
    rng: np.random.Generator,
    config: DiscreteGAConfig,
    *,
    x_grid: np.ndarray | None = None,
) -> tuple[Node, dict[str, str]]:
    """Применяет случайный оператор мутации с дискретными значениями."""
    names: list[str] = list(config.weights)
    weights: np.ndarray = np.array([config.weights[name] for name in names], dtype=float)
    total: float = float(weights.sum())
    if total <= 0.0:
        raise ValueError("Сумма весов операторов мутации должна быть положительной")
    weights /= total

    leaf_factory: LeafFactory = make_discrete_leaf_factory(
        config.values, config.leaf_x_probability
    )

    for _ in range(config.max_attempts):
        name: str = names[int(rng.choice(len(names), p=weights))]
        result: tuple[Node, dict[str, str]]
        if name == 'mutate_constant':
            result = mutate_constant(
                tree,
                rng,
                config.values,
                local_step_probability=config.local_step_probability,
            )
        elif name == 'mutate_leaf':
            result = mutate_leaf(tree, rng, leaf_factory=leaf_factory)
        elif name == 'mutate_operator':
            result = mutate_operator(
                tree,
                rng,
                unary_ops=config.unary_ops,
                binary_ops=config.binary_ops,
            )
        elif name == 'insert_operation':
            result = insert_operation(
                tree,
                rng,
                unary_ops=config.unary_ops,
                binary_ops=config.binary_ops,
                leaf_factory=leaf_factory,
            )
        elif name == 'reduce_branch':
            result = reduce_branch(
                tree,
                rng,
                zero_tolerance=config.zero_tolerance,
                inactive_boost=config.inactive_boost,
                constant_tolerance=config.constant_tolerance,
                x_grid=x_grid,
                leaf_factory=leaf_factory,
            )
        elif name == 'reduce_node':
            result = reduce_node(
                tree,
                rng,
                zero_tolerance=config.zero_tolerance,
                inactive_boost=config.inactive_boost,
                neutral_tolerance=config.neutral_tolerance,
                constant_tolerance=config.constant_tolerance,
                x_grid=x_grid,
            )
        elif name == 'duplicate_gene':
            result = duplicate_gene(
                tree,
                rng,
                allowed_ops=config.duplicate_ops,
                rename_duplicate=False,
            )
        else:
            raise ValueError(f"Неизвестный оператор мутации: {name!r}")

        if _fits_limits(result[0], config):
            return result

    return clone(tree), {}


def run_genetic_discrete(
    x_grid: np.ndarray,
    f_target: np.ndarray,
    base_tree: Node,
    config: DiscreteGAConfig | None = None,
    seed: int | None = None,
    initial_population: list[Node] | None = None,
) -> GeneticResult:
    """Запускает дискретный генетический алгоритм.

    Числовые значения в дереве — только целые из values.integer_range и
    константы из values.constants. Непрерывная оптимизация параметров не
    выполняется: fitness считается сразу по дереву.

    Параметры:
      - x_grid, f_target — сетка и целевые значения производной;
      - base_tree — дерево-затравка (параметры и недопустимые константы
        заменяются дискретными значениями);
      - config — настройки ГА;
      - seed — зерно генератора для воспроизводимости;
      - initial_population — готовые деревья для начальной популяции.
    """
    cfg: DiscreteGAConfig = config or DiscreteGAConfig()
    rng: np.random.Generator = np.random.default_rng(seed)
    base_discrete: Node = discretize(clone(base_tree), cfg.values, rng)

    cache: dict[str, Individual] = {}

    def evaluate_individual(tree: Node) -> Individual:
        """Считает fitness и MSE клона дерева (без оптимизации параметров)."""
        key: str = tree_key(tree)
        if key in cache:
            cached: Individual = cache[key]
            return Individual(
                tree=clone(cached.tree),
                fitness=cached.fitness,
                params={},
                mse=cached.mse,
            )

        candidate: Node = clone(tree)
        if cfg.apply_neutral_reductions:
            candidate = apply_neutral_reductions(
                candidate, cfg.neutral_tolerance, x_grid=x_grid
            )
        fit_value: float
        mse: float
        fit_value, mse = fitness_and_mse(candidate, x_grid, f_target, cfg.fitness)

        individual: Individual = Individual(
            tree=candidate, fitness=fit_value, params={}, mse=mse
        )
        cache[key] = individual
        return Individual(
            tree=clone(individual.tree),
            fitness=individual.fitness,
            params={},
            mse=individual.mse,
        )

    def within_limits(tree: Node) -> bool:
        """Проверяет лимиты размера и глубины."""
        if cfg.max_size is not None and size(tree) > cfg.max_size:
            return False
        if cfg.max_depth is not None and depth(tree) > cfg.max_depth:
            return False
        return True

    def make_initial_tree(index: int) -> Node:
        """Создаёт особь начальной популяции."""
        if initial_population is not None and index < len(initial_population):
            return discretize(clone(initial_population[index]), cfg.values, rng)
        tree: Node = clone(base_discrete)
        if cfg.ramped_init:
            # Ramped half-and-half: первая половина особей простая,
            # вторая — сложная (больше мутаций от затравки).
            half: int = cfg.population_size // 2
            mutations = int(rng.integers(0, 2)) if index < half else int(rng.integers(2, 6))
        else:
            mutations = 0 if index == 0 else int(rng.integers(0, 3))
        for _ in range(mutations):
            tree, _ = discrete_mutate(tree, rng, cfg, x_grid=x_grid)
        return tree

    def lex_better(a: Individual, b: Individual) -> bool:
        """Лексикографическое сравнение: сначала MSE, затем размер.

        Если MSE особей отличается меньше чем на mse_tolerance (долю),
        считается, что по точности они равны, и побеждает меньшее дерево.
        """
        if not cfg.lexicographic:
            return a.fitness > b.fitness
        tol: float = cfg.mse_tolerance
        if a.mse < b.mse * (1.0 - tol):
            return True
        if b.mse < a.mse * (1.0 - tol):
            return False
        return size(a.tree) < size(b.tree)

    def sort_key(ind: Individual) -> tuple[float, int]:
        """Ключ сортировки популяции (меньше — лучше).

        При lexicographic — (MSE, размер): сначала минимальный MSE, при
        равенстве в пределах допуска — меньшее дерево. В скалярном режиме
        fitness инвертирован, чтобы min() выбирал максимальный fitness.
        """
        if cfg.lexicographic:
            return (ind.mse, size(ind.tree))
        return (-ind.fitness, 0)

    def tournament(population: list[Individual]) -> Individual:
        """Турнирный отбор: лучший из случайной выборки."""
        count: int = min(cfg.tournament_size, len(population))
        indices: np.ndarray = rng.choice(len(population), size=count, replace=False)
        winner: Individual = population[int(indices[0])]
        for idx in indices[1:]:
            candidate: Individual = population[int(idx)]
            if lex_better(candidate, winner):
                winner = candidate
        return winner

    started_at: float = time.perf_counter()

    def report(step: str, individual: Individual) -> None:
        """Печатает строку прогресса, если включён verbose."""
        if not cfg.verbose:
            return
        elapsed: float = time.perf_counter() - started_at
        print(
            f'{step} | популяция={cfg.population_size}'
            f' | лучший fitness={individual.fitness:.4e}'
            f' | MSE={individual.mse:.4e}'
            f' | узлов={size(individual.tree)}'
            f' | глубина={depth(individual.tree)}'
            f' | кэш={len(cache)}'
            f' | {elapsed:.1f}s',
            flush=True,
        )

    # Начальная популяция: оцениваем по одной особи, чтобы при прерывании
    # сохранить уже найденных кандидатов.
    population: list[Individual] = []
    interrupted: bool = False
    try:
        for index in range(cfg.population_size):
            population.append(evaluate_individual(make_initial_tree(index)))
    except KeyboardInterrupt:
        interrupted = True
        if cfg.verbose:
            print(
                '\nВыполнение прервано: возвращаю лучший найденный результат.',
                flush=True,
            )

    if not population:
        fallback: Node = clone(base_discrete)
        fallback_fitness: float
        fallback_mse: float
        fallback_fitness, fallback_mse = fitness_and_mse(
            fallback, x_grid, f_target, cfg.fitness
        )
        population = [
            Individual(
                tree=fallback,
                fitness=fallback_fitness,
                params={},
                mse=fallback_mse,
            )
        ]

    best: Individual = min(population, key=sort_key)
    history: list[float] = [best.fitness]
    report(f'Поколение 0/{cfg.generations}', best)

    for generation in range(1, cfg.generations + 1):
        if interrupted:
            break

        population.sort(key=sort_key)

        next_population: list[Individual] = []
        try:
            next_population.extend(
                Individual(
                    tree=clone(ind.tree),
                    fitness=ind.fitness,
                    params={},
                    mse=ind.mse,
                )
                for ind in population[: cfg.elitism]
            )

            while len(next_population) < cfg.population_size:
                parent_a: Individual = tournament(population)
                parent_b: Individual = tournament(population)

                if rng.random() < cfg.crossover_probability:
                    (child_a, _), (child_b, _) = crossover(
                        parent_a.tree, parent_b.tree, rng, rename=False
                    )
                else:
                    child_a = clone(parent_a.tree)
                    child_b = clone(parent_b.tree)

                for child_tree, fallback_parent in (
                    (child_a, parent_a),
                    (child_b, parent_b),
                ):
                    if rng.random() < cfg.mutation_probability:
                        child_tree, _ = discrete_mutate(
                            child_tree, rng, cfg, x_grid=x_grid
                        )
                    if not within_limits(child_tree):
                        child_tree = clone(fallback_parent.tree)
                    if len(next_population) < cfg.population_size:
                        next_population.append(evaluate_individual(child_tree))
        except KeyboardInterrupt:
            interrupted = True
            population = population + next_population
            best = min(population, key=sort_key)
            history.append(best.fitness)
            report(f'Поколение {generation}/{cfg.generations} (прервано)', best)
            if cfg.verbose:
                print(
                    '\nВыполнение прервано: возвращаю лучший найденный результат.',
                    flush=True,
                )
            break

        population = next_population
        best = min(population, key=sort_key)
        history.append(best.fitness)
        report(f'Поколение {generation}/{cfg.generations}', best)

    population.sort(key=sort_key)
    best = population[0]
    return GeneticResult(
        best_tree=best.tree,
        best_fitness=best.fitness,
        best_params={},
        best_mse=best.mse,
        history=history,
    )
