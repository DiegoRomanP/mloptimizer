"""
Alternative and custom search algorithms
========================================
``GeneticSearch`` can use other search algorithms through an ask/tell interface:
Differential Evolution, CMA-ES, PSO, a steady-state GA (with asynchronous evaluation)
or an algorithm written by you.
"""

from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

from mloptimizer.domain.optimization.algorithms import SearchAlgorithm, available_algorithms
from mloptimizer.interfaces import GeneticSearch, HyperparameterSpaceBuilder

X, y = load_iris(return_X_y=True)
space = HyperparameterSpaceBuilder.get_default_space(estimator_class=DecisionTreeClassifier)
common = dict(estimator_class=DecisionTreeClassifier, hyperparam_space=space, cv=3,
              generations=5, population_size=10, seed=0)

# %%
# Built-in algorithms, selected by name
print("Available:", available_algorithms())
for name in ["ga", "de", "cmaes", "pso", "steady_state"]:
    opt = GeneticSearch(algorithm=name, **common).fit(X, y)
    print(f"{name:13s} best CV accuracy = {opt.populations_['fitness'].max():.4f}  trials = {opt.n_trials_}")


# %%
# A custom algorithm: implement ``ask`` and ``tell``.
# ``_decode``/``_encode`` map between integer genomes and the normalized space [0, 1]^d,
# ``_score`` turns the fitness into a value to maximize and ``self.rng`` is a local RNG.
class HillClimber(SearchAlgorithm):
    def __init__(self, step=0.05):
        self.step = step

    def ask(self, n):
        if not hasattr(self, "best"):
            return [self._decode(u) for u in self._initial_points(n)]
        noise = self.rng.normal(0, self.step, (n, self.dim))
        return [self._decode(self._encode(self.best) + e) for e in noise]

    def tell(self, genomes, fitnesses):
        i = max(range(len(genomes)), key=lambda k: self._score(fitnesses[k]))
        if not hasattr(self, "best") or self._score(fitnesses[i]) > self.best_score:
            self.best, self.best_score = genomes[i], self._score(fitnesses[i])


opt = GeneticSearch(algorithm=HillClimber, algorithm_params={"step": 0.1}, **common).fit(X, y)
print("HillClimber   best params:", {k: opt.best_params_[k] for k in space.evolvable_hyperparams})
