"""Algorithm registry: built-in names plus third-party plugins via entry points.

A plugin package declares, in its ``pyproject.toml``::

    [project.entry-points."mloptimizer.algorithms"]
    my_algo = "my_package.module:MyAlgorithm"

and is then usable as ``GeneticSearch(..., algorithm="my_algo")``.
"""
import copy
from importlib.metadata import entry_points

from .base import SearchAlgorithm
from .builtin import CMAES, DifferentialEvolution, IslandModel, MuPlusLambda, NativeDE, NativeGA, NSGA2, ParticleSwarm, RandomSearch, SteadyStateGA

ENTRY_POINT_GROUP = "mloptimizer.algorithms"

#: "ga" is not here: it is the original generational GA (GeneticAlgorithm.custom_run).
BUILTIN_ALGORITHMS = {
    "random": RandomSearch,
    "de": DifferentialEvolution,
    "cmaes": CMAES,
    "pso": ParticleSwarm,
    "steady_state": SteadyStateGA,
    "mu_plus_lambda": MuPlusLambda,
    "islands": IslandModel,
    "native_ga": NativeGA,
    "native_de": NativeDE,
    "nsga2": NSGA2,
}


def _plugin_entry_points():
    try:
        return {ep.name: ep for ep in entry_points(group=ENTRY_POINT_GROUP)}
    except TypeError:  # Python 3.9: entry_points() devuelve un dict por grupo
        return {ep.name: ep for ep in entry_points().get(ENTRY_POINT_GROUP, [])}


def available_algorithms():
    """Names accepted by ``GeneticSearch(algorithm=...)``."""
    return ["ga", *BUILTIN_ALGORITHMS, *sorted(set(_plugin_entry_points()) - set(BUILTIN_ALGORITHMS))]


def make_algorithm(spec, params=None):
    """
    Build an algorithm instance from a name, a :class:`SearchAlgorithm` subclass or an instance.

    Instances are deep-copied so the user's object is not mutated by a run.
    """
    params = dict(params or {})
    if isinstance(spec, SearchAlgorithm):
        if params:
            raise ValueError("algorithm_params cannot be used with an algorithm instance")
        return copy.deepcopy(spec)
    if isinstance(spec, str):
        cls = BUILTIN_ALGORITHMS.get(spec)
        if cls is None:
            ep = _plugin_entry_points().get(spec)
            if ep is None:
                raise ValueError(f"Unknown algorithm {spec!r}. Available: {available_algorithms()}")
            cls = ep.load()
    else:
        cls = spec
    if not (isinstance(cls, type) and issubclass(cls, SearchAlgorithm)):
        raise TypeError(f"algorithm must be a name, a SearchAlgorithm subclass or instance, got {spec!r}")
    return cls(**params)
