from collections import deque
from numbers import Real

import numpy as np
from mealpy.optimizer import Optimizer


class ARDE(Optimizer):
    """
    Adaptive Reinforcement Differential Evolution.

    Five mutation strategies are selected by an epsilon-greedy policy.
    A bounded reward memory estimates each strategy's recent performance.
    Successfully replaced parent solutions are retained in an archive and
    may participate in differential mutation vectors.

    The implementation follows Mealpy's Optimizer lifecycle and uses the
    per-solve NumPy Generator supplied by Mealpy.
    """

    STRATEGIES = (
        "rand_1",
        "best_1",
        "rand_to_best_1",
        "best_2",
        "rand_2",
    )

    def __init__(
        self,
        epoch: int = 1000,
        pop_size: int = 50,
        memory_size: int = 20,
        archive_rate: float = 0.1,
        epsilon: float = 0.1,
        learning_rate: float = 0.1,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        # rand/2 needs five distinct donors in addition to the target.
        self.pop_size = self.validator.check_int("pop_size", pop_size, [6, 10000])
        self.memory_size = self.validator.check_int(
            "memory_size", memory_size, [1, 100000]
        )

        if (
            isinstance(archive_rate, bool)
            or not isinstance(archive_rate, Real)
            or not np.isfinite(archive_rate)
            or not 0.0 < float(archive_rate) <= 1.0
        ):
            raise ValueError("archive_rate must be a finite number in (0, 1].")

        if (
            isinstance(epsilon, bool)
            or not isinstance(epsilon, Real)
            or not np.isfinite(epsilon)
            or not 0.0 <= float(epsilon) <= 1.0
        ):
            raise ValueError("epsilon must be a finite number in [0, 1].")

        if (
            isinstance(learning_rate, bool)
            or not isinstance(learning_rate, Real)
            or not np.isfinite(learning_rate)
            or not 0.0 < float(learning_rate) <= 1.0
        ):
            raise ValueError("learning_rate must be a finite number in (0, 1].")

        self.archive_rate = float(archive_rate)
        self.epsilon = float(epsilon)
        self.learning_rate = float(learning_rate)

        self.set_parameters(
            [
                "epoch",
                "pop_size",
                "memory_size",
                "archive_rate",
                "epsilon",
                "learning_rate",
            ]
        )
        self.sort_flag = False

    def initialize_variables(self) -> None:
        """Initialize adaptive strategy state for each independent solve."""
        self.strategy_memory = {
            strategy: deque(maxlen=self.memory_size)
            for strategy in self.STRATEGIES
        }
        self.strategy_values = {strategy: 0.0 for strategy in self.STRATEGIES}
        archive_size = max(1, int(round(self.archive_rate * self.pop_size)))
        self.archive = deque(maxlen=archive_size)

    def evolve(self, epoch: int) -> None:
        """Generate and select one trial vector for every current agent."""
        parents = self.pop
        trials = []
        self._strategy_for_trial = []

        # Generate the complete trial population from the same parent
        # population. This avoids order-dependent within-generation updates.
        for index, parent in enumerate(parents):
            strategy = self._select_strategy()
            scaling_factor = float(
                np.clip(self.generator.normal(loc=0.5, scale=0.3), 0.1, 1.0)
            )
            crossover_rate = float(
                np.clip(self.generator.normal(loc=0.9, scale=0.1), 0.0, 1.0)
            )

            mutant = self._mutate(
                strategy=strategy,
                target_index=index,
                scaling_factor=scaling_factor,
            )
            trial_solution = self._binomial_crossover(
                parent.solution,
                mutant,
                crossover_rate,
            )
            trial_solution = self.correct_solution(trial_solution)
            trials.append(self.generate_agent(trial_solution))

        next_population = []
        for index, trial in enumerate(trials):
            parent = parents[index]
            strategy = self._strategy_for_trial[index]

            if self.compare_target(
                trial.target,
                parent.target,
                self.problem.minmax,
            ):
                reward = self._normalized_reward(
                    parent.target.fitness,
                    trial.target.fitness,
                )
                self._record_reward(strategy, reward)
                self.archive.append(parent.copy())
                next_population.append(trial)
            else:
                self._record_reward(strategy, 0.0)
                next_population.append(parent)

        self.pop = next_population

    def _select_strategy(self) -> str:
        """Select a strategy using epsilon-greedy exploration."""
        if self.generator.random() < self.epsilon:
            selected = int(self.generator.integers(0, len(self.STRATEGIES)))
        else:
            values = np.asarray(
                [self.strategy_values[name] for name in self.STRATEGIES],
                dtype=float,
            )
            best_value = np.max(values)
            ties = np.flatnonzero(np.isclose(values, best_value))
            selected = int(self.generator.choice(ties))

        strategy = self.STRATEGIES[selected]
        self._strategy_for_trial.append(strategy)
        return strategy

    def _record_reward(self, strategy: str, reward: float) -> None:
        memory = self.strategy_memory[strategy]
        memory.append(float(reward))
        target_value = float(np.mean(memory))
        previous_value = self.strategy_values[strategy]
        self.strategy_values[strategy] = (
            (1.0 - self.learning_rate) * previous_value
            + self.learning_rate * target_value
        )

    def _normalized_reward(self, parent_fitness: float, trial_fitness: float) -> float:
        """Return a bounded relative improvement reward for min or max."""
        if self.problem.minmax == "min":
            improvement = parent_fitness - trial_fitness
        else:
            improvement = trial_fitness - parent_fitness

        if improvement <= 0.0:
            return 0.0

        scale = max(abs(float(parent_fitness)), 1.0)
        return float(np.clip(improvement / scale, 0.0, 1.0))

    def _sample_donors(self, target_index: int, count: int) -> list[np.ndarray]:
        """
        Sample distinct donor vectors from the population and archive.

        The target individual is excluded. Archive members are historical
        solutions and therefore remain eligible as difference-vector donors.
        """
        candidates = [
            agent.solution
            for index, agent in enumerate(self.pop)
            if index != target_index
        ]
        candidates.extend(agent.solution for agent in self.archive)

        if len(candidates) < count:
            raise RuntimeError(
                f"ARDE requires {count} distinct donor vectors; "
                f"only {len(candidates)} are available."
            )

        indices = self.generator.choice(len(candidates), size=count, replace=False)
        return [np.asarray(candidates[int(i)]).copy() for i in indices]

    def _mutate(
        self,
        strategy: str,
        target_index: int,
        scaling_factor: float,
    ) -> np.ndarray:
        """Apply one of the five configured differential mutation strategies."""
        target = self.pop[target_index].solution
        best = self.g_best.solution
        factor = scaling_factor

        if strategy == "rand_1":
            r1, r2, r3 = self._sample_donors(target_index, 3)
            return r1 + factor * (r2 - r3)

        if strategy == "best_1":
            r1, r2 = self._sample_donors(target_index, 2)
            return best + factor * (r1 - r2)

        if strategy == "rand_to_best_1":
            r1, r2 = self._sample_donors(target_index, 2)
            return target + factor * (best - target) + factor * (r1 - r2)

        if strategy == "best_2":
            r1, r2, r3, r4 = self._sample_donors(target_index, 4)
            return best + factor * (r1 - r2) + factor * (r3 - r4)

        if strategy == "rand_2":
            r1, r2, r3, r4, r5 = self._sample_donors(target_index, 5)
            return r1 + factor * (r2 - r3) + factor * (r4 - r5)

        raise ValueError(f"Unknown ARDE mutation strategy: {strategy!r}")

    def _binomial_crossover(
        self,
        target: np.ndarray,
        mutant: np.ndarray,
        crossover_rate: float,
    ) -> np.ndarray:
        """Apply binomial crossover and guarantee at least one mutant gene."""
        mask = self.generator.random(self.problem.n_dims) < crossover_rate
        forced_index = int(self.generator.integers(0, self.problem.n_dims))
        mask[forced_index] = True
        return np.where(mask, mutant, target).astype(float, copy=False)
