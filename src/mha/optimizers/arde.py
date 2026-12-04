from collections import deque
from numbers import Real

import numpy as np
from mealpy.optimizer import Optimizer


class ARDE(Optimizer):
    """
    Adaptive Reinforcement Differential Evolution.

    Mutation strategies are selected by an epsilon-greedy multi-armed
    bandit. A bounded memory stores recent rewards for each strategy, and
    strategy values are updated from the mean reward in that memory.

    Successfully replaced parent solutions are retained in an archive and
    may be used as differential mutation donors.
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
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)

        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        # rand/2 requires five donors in addition to the target individual.
        self.pop_size = self.validator.check_int("pop_size", pop_size, [6, 10000])
        self.memory_size = self.validator.check_int(
            "memory_size", memory_size, [1, 100000]
        )

        if (
            isinstance(archive_rate, (bool, np.bool_))
            or not isinstance(archive_rate, Real)
            or not np.isfinite(archive_rate)
            or not 0.0 < float(archive_rate) <= 1.0
        ):
            raise ValueError("archive_rate must be a finite number in (0, 1].")

        if (
            isinstance(epsilon, (bool, np.bool_))
            or not isinstance(epsilon, Real)
            or not np.isfinite(epsilon)
            or not 0.0 <= float(epsilon) <= 1.0
        ):
            raise ValueError("epsilon must be a finite number in [0, 1].")

        self.archive_rate = float(archive_rate)
        self.epsilon = float(epsilon)

        self.set_parameters(
            ["epoch", "pop_size", "memory_size", "archive_rate", "epsilon"]
        )
        self.sort_flag = False

    def initialize_variables(self) -> None:
        """Reset MAB and archive state for each independent solve."""
        self.strategy_memory = {
            strategy: deque(maxlen=self.memory_size)
            for strategy in self.STRATEGIES
        }
        self.strategy_values = {strategy: 0.0 for strategy in self.STRATEGIES}
        archive_size = max(1, int(self.archive_rate * self.pop_size))
        self.archive = deque(maxlen=archive_size)

    def evolve(self, epoch: int) -> None:
        """Create and evaluate one trial vector for every parent."""
        parents = self.pop
        trials = []
        self._strategy_for_trial = []

        # All mutants are generated from the same generation snapshot.
        # Bandit rewards are applied only after every trial has been created.
        for index, parent in enumerate(parents):
            strategy = self._select_strategy()

            scaling_factor = float(
                np.clip(self.generator.normal(0.5, 0.3), 0.1, 1.0)
            )
            crossover_rate = float(
                np.clip(self.generator.normal(0.9, 0.1), 0.0, 1.0)
            )

            mutant = self._mutate(strategy, index, scaling_factor)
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

            if self._is_strictly_better(
                trial.target.fitness,
                parent.target.fitness,
            ):
                reward = self._reward(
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

    def _is_strictly_better(self, candidate: float, incumbent: float) -> bool:
        """Compare two fitness values without treating ties as improvements."""
        if self.problem.minmax == "min":
            return candidate < incumbent
        return candidate > incumbent

    def _select_strategy(self) -> str:
        """Select a mutation strategy using epsilon-greedy MAB."""
        if self.generator.random() < self.epsilon:
            selected = int(self.generator.integers(0, len(self.STRATEGIES)))
        else:
            values = np.asarray(
                [self.strategy_values[name] for name in self.STRATEGIES],
                dtype=float,
            )
            best_value = np.max(values)
            ties = np.flatnonzero(values == best_value)
            selected = int(self.generator.choice(ties))

        strategy = self.STRATEGIES[selected]
        self._strategy_for_trial.append(strategy)
        return strategy

    def _record_reward(self, strategy: str, reward: float) -> None:
        """Update a strategy value from its recent mean reward."""
        memory = self.strategy_memory[strategy]
        memory.append(float(reward))
        average_reward = float(np.mean(memory))

        # Exponential smoothing of recent mean rewards; this is a simple
        # bandit value estimate, not Q-learning or a state/action model.
        self.strategy_values[strategy] = (
            0.9 * self.strategy_values[strategy] + 0.1 * average_reward
        )

    def _reward(self, parent_fitness: float, trial_fitness: float) -> float:
        """Return positive fitness improvement for either optimization sense."""
        if self.problem.minmax == "min":
            return max(0.0, float(parent_fitness - trial_fitness))
        return max(0.0, float(trial_fitness - parent_fitness))

    def _sample_donors(
        self,
        target_index: int,
        count: int,
    ) -> list[np.ndarray]:
        """Sample distinct donor entries from the population and archive."""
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
        """Apply one of the five differential mutation strategies."""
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
        """Apply binomial crossover and force at least one mutant component."""
        mask = self.generator.random(self.problem.n_dims) < crossover_rate
        forced_index = int(self.generator.integers(0, self.problem.n_dims))
        mask[forced_index] = True
        return np.where(mask, mutant, target).astype(float, copy=False)
