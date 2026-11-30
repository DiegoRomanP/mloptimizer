"""Optional native (C++17/OpenMP) kernels.

``import mloptimizer._native as native`` always works: it exposes the compiled extension
``_core`` when it is built, and the pure-Python reference (:mod:`._fallback`) otherwise.
``MLOPT_NATIVE=0`` forces the fallback. ``AVAILABLE`` tells which one is in use.

Functions: ``ga_next``, ``de_next``, ``rastrigin``, ``accuracy``, ``balanced_accuracy``,
``confusion_matrix``, ``mean_error``, ``knn_predict``, ``max_threads``. All take
``n_threads`` (0 = OpenMP default) and give the same result for any number of threads.
"""
import os

AVAILABLE = False
if os.environ.get("MLOPT_NATIVE", "1") != "0":
    try:
        from ._core import *  # noqa: F401,F403
        from . import _core as impl
        AVAILABLE = True
    except ImportError:
        pass
if not AVAILABLE:
    from ._fallback import *  # noqa: F401,F403
    from . import _fallback as impl
