"""Eclipse Protocol: predictable shadow outages as a protocol shape.

Research toy simulation, Python stdlib only.  See ``eclipse.core`` for
the model, its policies, and its honest failure modes.
"""

from .core import POLICIES, SCENARIOS, run_benchmark, run_demo, run_scenario

__all__ = ["SCENARIOS", "POLICIES", "run_scenario", "run_benchmark", "run_demo"]
