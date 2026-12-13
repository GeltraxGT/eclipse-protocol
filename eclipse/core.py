"""Eclipse Protocol core simulation (slice A).

A deterministic, seeded toy model of *predictable* shadow outages.

Model
-----
A fleet of nodes is split between a "path of totality" region (60% of base
capacity) and regions outside the path (40%).  A moving shadow crosses the
path in phases, per eclipse event:

* **corona** (partial phase): path nodes keep only ``CORONA_FACTOR`` of
  their capacity -- partial service, not zero;
* **totality**: path nodes keep ``TOTALITY_FACTOR`` (~zero);
* **recovery**: path capacity ramps back linearly over a few ticks
  (thundering-herd / cold-cache territory, modelled only as a ramp).

Demand arrives every tick (~100 units, seeded noise + a slow swell).
Base capacity is 118 units, so in normal times everything is served, in
corona the unassisted fleet serves roughly 72/100, and in totality
roughly 49/100.  Every policy faces the *identical* seeded demand and
shadow trace; ``trace_digest`` is a hash of that trace and is therefore
the same no matter which policy you look at (it is computed once, before
any policy runs).

Policies
--------
``static``
    No failover, no preparation.  Serves whatever the shadow leaves.
``reactive``
    Failover only after a detection lag, then cold capacity ramps in
    over a few ticks up to ``REACTIVE_BOOST``.  Pays a small activation
    cost per tick while failed over, plus a routing latency penalty.
``eclipse_no_prep``
    Ablation: knows the forecast schedule and routes around the path the
    moment the corona starts (same ceiling as reactive, no detection
    lag), but does no pre-warming or draining, so it cannot exceed the
    reactive ceiling.  Routing adapts to the *observed* shadow within a
    couple of ticks, so a wrong forecast path hurts it little.
``eclipse``
    Predictive: starting ``PREP_LEAD`` ticks before the forecast corona,
    it pre-warms extra capacity outside the path (and drains/shifts load
    there), reaching ``ECLIPSE_BOOST`` by corona start and holding it
    through recovery.  That ceiling is higher than reactive's -- but
    preparation is a *commitment*: it costs per tick from the moment
    pre-warming starts, and the capacity is placed where the forecast
    says the shadow will *not* be.

Honest failure modes (by construction of the mechanism, not by rigging
the scoreboard):

* ``path_shift`` -- the forecast path is wrong, so most pre-warmed
  capacity sits inside the actual shadow (``SHIFT_EFFECTIVENESS`` of it
  is usable).  Eclipse pays full prep cost, wastes most of it, and
  serves *less* than reactive, which never committed to a place.
* ``surprise_eclipse`` -- no forecast, so there is nothing to prepare
  against.  Eclipse falls back to emergency pre-warming after
  detection, but pre-warming takes ``PREP_LEAD`` ticks to ramp and,
  without ahead-of-time draining, is only partly usable
  (``EMERGENCY_EFFECTIVENESS``) -- slower and weaker than reactive's
  cold failover, so it gains no benefit and still pays.
* ``partial_corona`` -- only the partial phase happens.  Corona service
  plus reactive failover already covers most demand, so eclipse's extra
  availability is small relative to its prep bill.
* ``frequent_eclipses`` / ``long_totality`` -- eclipse still wins
  availability, but prep cost scales with every event / every tick of
  totality held, while reactive's lag is a fixed, amortised cost.

Accounting
----------
``served + dropped == total`` exactly (floats rounded only for display
in the returned dicts, invariants hold on the rounded values to 1e-6).
``prep_cost`` is the per-tick activation/preparation spend integrated
over the run, in arbitrary cost units.  ``wasted_prep`` is the portion
of that spend whose capacity did not serve demand that would otherwise
have been dropped on that tick (lead-in time before the shadow arrives,
misplaced capacity, capacity beyond the shortfall).  ``mean_latency``
is a dimensionless multiple of baseline latency, weighted by served
demand: queueing under overload plus a per-policy routing penalty while
traffic is shifted.  ``recovery_ticks`` is the number of ticks after the
last totality (or corona, if there is no totality) ends until capacity
again covers demand.

This is a research toy: real outages are rarely this predictable, the
corona capacity factor is invented, and prep costs here are unitless.
Python standard library only; fully deterministic for a given seed.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass

__all__ = ["SCENARIOS", "POLICIES", "run_scenario", "run_benchmark", "run_demo"]

SCENARIOS = (
    "scheduled_total",
    "partial_corona",
    "path_shift",
    "surprise_eclipse",
    "frequent_eclipses",
    "long_totality",
)

POLICIES = ("eclipse", "reactive", "static", "eclipse_no_prep")

# --- fleet / shadow constants -------------------------------------------------
TICKS = 200
BASE_CAPACITY = 118.0
PATH_SHARE = 0.60            # fraction of base capacity inside the path
CORONA_FACTOR = 0.35         # path capacity retained during partial phase
TOTALITY_FACTOR = 0.02       # path capacity retained during totality
RECOVERY_TICKS = 8           # path capacity ramp after totality/corona
DEMAND_BASE = 100.0

# --- policy constants ---------------------------------------------------------
REACTIVE_LAG = 5             # ticks from corona start to failover start
REACTIVE_BOOST = 38.0        # cold failover ceiling (extra capacity)
REACTIVE_RAMP = 3            # ticks for cold capacity to reach ceiling
ECLIPSE_BOOST = 52.0         # pre-warmed ceiling (higher: planned, drained)
PREP_LEAD = 12               # ticks of pre-warming before forecast corona
SHIFT_EFFECTIVENESS = 0.15   # usable fraction of prep when path forecast wrong
ROUTE_ADAPT_LAG = 2          # ticks for routing-only policy to see real path
EMERGENCY_DETECT_LAG = 3     # ticks before surprise emergency prep starts
EMERGENCY_EFFECTIVENESS = 0.6  # no forecast => no draining, prep only partly usable

# Cost per tick per unit of committed capacity, and routing latency penalty
# (dimensionless, added to baseline latency 1.0 while traffic is shifted).
_COST_RATE = {"eclipse": 0.060, "reactive": 0.030, "eclipse_no_prep": 0.010,
              "static": 0.0}
_ROUTE_PENALTY = {"eclipse": 0.15, "reactive": 0.35, "eclipse_no_prep": 0.25,
                  "static": 0.0}


@dataclass(frozen=True)
class _Event:
    """One eclipse: corona window, optional totality window inside it."""

    corona_start: int
    corona_end: int          # exclusive; recovery ramp follows
    totality_start: int | None = None
    totality_end: int | None = None  # exclusive


@dataclass(frozen=True)
class _Scenario:
    events: tuple[_Event, ...]
    forecast: str            # "exact" | "shifted" | "none"


def _event(corona_start: int, totality_start: int, totality_end: int,
           corona_after: int) -> _Event:
    return _Event(corona_start, totality_end + corona_after,
                  totality_start, totality_end)


_SINGLE = (_event(corona_start=70, totality_start=82, totality_end=102,
                  corona_after=8),)

_SCENARIO_DEFS: dict[str, _Scenario] = {
    # Forecast exact: the case eclipse preparation is built for.
    "scheduled_total": _Scenario(_SINGLE, "exact"),
    # Only the partial phase ever arrives; no totality at all.
    "partial_corona": _Scenario((_Event(70, 110),), "exact"),
    # Same shadow, but the forecast path is wrong: prep is misplaced.
    "path_shift": _Scenario(_SINGLE, "shifted"),
    # Same shadow, no forecast at all: nothing to prepare against.
    "surprise_eclipse": _Scenario(_SINGLE, "none"),
    # Three shorter eclipses: prep is paid three times.
    "frequent_eclipses": _Scenario((
        _event(42, 50, 62, 6),
        _event(82, 90, 102, 6),
        _event(122, 130, 142, 6),
    ), "exact"),
    # One long totality: prep held (and paid for) for 60 ticks.
    "long_totality": _Scenario(
        (_event(58, 70, 130, 8),), "exact"),
}


# --- trace construction (policy-independent) ----------------------------------

def _path_factor(scenario: _Scenario, tick: int) -> tuple[float, str]:
    """Fraction of path capacity available at ``tick``, and phase name."""
    factor, phase = 1.0, "normal"
    for ev in scenario.events:
        if ev.totality_start is not None and ev.totality_start <= tick < ev.totality_end:
            return TOTALITY_FACTOR, "totality"
        if ev.corona_start <= tick < ev.corona_end:
            factor, phase = CORONA_FACTOR, "corona"
        elif ev.corona_end <= tick < ev.corona_end + RECOVERY_TICKS:
            # Linear ramp from corona-level back to full capacity.
            frac = (tick - ev.corona_end + 1) / (RECOVERY_TICKS + 1)
            ramp = CORONA_FACTOR + (1.0 - CORONA_FACTOR) * frac
            if ramp < factor:
                factor, phase = ramp, "recovery"
    return factor, phase


def _build_trace(scenario: _Scenario, seed: int) -> list[tuple[float, float, str]]:
    """Seeded (demand, path_factor, phase) per tick. Same for all policies."""
    rng = random.Random(seed)
    trace = []
    for tick in range(TICKS):
        swell = 8.0 * math.sin(2.0 * math.pi * tick / 140.0)
        demand = DEMAND_BASE + swell + rng.uniform(-6.0, 6.0)
        factor, phase = _path_factor(scenario, tick)
        trace.append((demand, factor, phase))
    return trace


def _trace_digest(trace: list[tuple[float, float, str]]) -> str:
    h = hashlib.sha256()
    for demand, factor, phase in trace:
        h.update(f"{demand:.6f}|{factor:.6f}|{phase}\n".encode())
    return h.hexdigest()[:16]


# --- policy capacity boosts ----------------------------------------------------

def _boost(policy: str, scenario: _Scenario, tick: int) -> tuple[float, float]:
    """(effective extra capacity, committed capacity) for a policy at a tick.

    Committed capacity is what the policy is paying for; effective is what
    actually serves.  They differ when prep is misplaced (path_shift) --
    that gap is exactly the wasted preparation.
    """
    if policy == "static":
        return 0.0, 0.0

    best_eff, best_committed = 0.0, 0.0
    for ev in scenario.events:
        eff = committed = 0.0
        if policy == "reactive":
            start = ev.corona_start + REACTIVE_LAG
            end = ev.corona_end + RECOVERY_TICKS
            if start <= tick < end:
                ramp = min(1.0, (tick - start + 1) / REACTIVE_RAMP)
                eff = committed = REACTIVE_BOOST * ramp
        elif policy == "eclipse_no_prep":
            if scenario.forecast == "exact":
                start = ev.corona_start
            elif scenario.forecast == "shifted":
                # Routing can adapt once the real path is observed.
                start = ev.corona_start + ROUTE_ADAPT_LAG
            else:  # surprise: route once detected
                start = ev.corona_start + EMERGENCY_DETECT_LAG
            end = ev.corona_end + RECOVERY_TICKS
            if start <= tick < end:
                eff = committed = REACTIVE_BOOST
        elif policy == "eclipse":
            if scenario.forecast == "none":
                # Emergency pre-warming: starts after detection and ramps
                # over PREP_LEAD ticks -- slower than reactive failover.
                start = ev.corona_start + EMERGENCY_DETECT_LAG
                end = ev.corona_end + RECOVERY_TICKS
                if start <= tick < end:
                    ramp = min(1.0, (tick - start + 1) / PREP_LEAD)
                    committed = ECLIPSE_BOOST * ramp
                    # Without a forecast there was no draining/shifting
                    # ahead of darkness, so emergency prep is only
                    # partly usable even once it has ramped.
                    eff = committed * EMERGENCY_EFFECTIVENESS
            else:
                start = ev.corona_start - PREP_LEAD
                end = ev.corona_end + RECOVERY_TICKS
                if start <= tick < end:
                    ramp = min(1.0, (tick - start + 1) / PREP_LEAD)
                    committed = ECLIPSE_BOOST * ramp
                    effectiveness = (SHIFT_EFFECTIVENESS
                                     if scenario.forecast == "shifted" else 1.0)
                    eff = committed * effectiveness
        if committed > best_committed:
            best_eff, best_committed = eff, committed
    return best_eff, best_committed


# --- simulation ----------------------------------------------------------------

def _run_policy(policy: str, scenario: _Scenario,
                trace: list[tuple[float, float, str]]) -> dict:
    path_cap = BASE_CAPACITY * PATH_SHARE
    outside_cap = BASE_CAPACITY - path_cap

    served = dropped = total = 0.0
    totality_served = totality_total = 0.0
    prep_cost = wasted_prep = 0.0
    latency_weighted = 0.0

    # Recovery is measured from the end of the last totality, or of the
    # last corona if the scenario has no totality.
    last = scenario.events[-1]
    dark_end = last.totality_end if last.totality_end is not None else last.corona_end
    recovery_ticks: int | None = None

    for tick, (demand, factor, phase) in enumerate(trace):
        base_cap = outside_cap + path_cap * factor
        eff_boost, committed = _boost(policy, scenario, tick)
        capacity = base_cap + eff_boost

        tick_served = min(demand, capacity)
        served += tick_served
        dropped += demand - tick_served
        total += demand
        if phase == "totality":
            totality_served += tick_served
            totality_total += demand

        # Preparation / activation spend, and the wasted share of it:
        # capacity beyond the shortfall it could have covered served
        # nothing that would otherwise have been dropped.
        if committed > 0.0:
            cost = committed * _COST_RATE[policy]
            prep_cost += cost
            shortfall = max(0.0, demand - base_cap)
            useful = min(eff_boost, shortfall)
            wasted_prep += cost * (1.0 - useful / committed)

        # Latency: baseline + queueing under overload + routing penalty
        # while traffic is shifted off the path.
        latency = 1.0
        if demand > capacity:
            latency += 2.0 * (demand - capacity) / capacity
        if eff_boost > 0.0:
            latency += _ROUTE_PENALTY[policy]
        if phase == "corona":
            latency += 0.2
        latency_weighted += latency * tick_served

        if recovery_ticks is None and tick >= dark_end and capacity >= demand:
            recovery_ticks = tick - dark_end
    if recovery_ticks is None:
        recovery_ticks = TICKS - dark_end

    return {
        "served": round(served, 6),
        "dropped": round(dropped, 6),
        "total": round(total, 6),
        "availability": round(served / total, 6) if total else 1.0,
        "mean_latency": round(latency_weighted / served, 6) if served else 0.0,
        "prep_cost": round(prep_cost, 6),
        "wasted_prep": round(wasted_prep, 6),
        "totality_served": round(totality_served, 6),
        "totality_total": round(totality_total, 6),
        "recovery_ticks": int(recovery_ticks),
    }


def run_scenario(scenario: str, seed: int = 1) -> dict:
    """Run one scenario under every policy on the identical seeded trace."""
    if scenario not in _SCENARIO_DEFS:
        raise ValueError(
            f"unknown scenario {scenario!r}; expected one of {SCENARIOS}")
    spec = _SCENARIO_DEFS[scenario]
    trace = _build_trace(spec, seed)
    return {
        "scenario": scenario,
        "seed": seed,
        "trace_digest": _trace_digest(trace),
        "policies": {policy: _run_policy(policy, spec, trace)
                     for policy in POLICIES},
    }


_METRICS = ("served", "dropped", "total", "availability", "mean_latency",
            "prep_cost", "wasted_prep", "totality_served", "totality_total",
            "recovery_ticks")


def run_benchmark(seeds: tuple[int, ...] = (1, 2, 3, 4, 5)) -> dict:
    """Mean metrics per scenario/policy over ``seeds``."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    benchmark: dict[str, dict[str, dict[str, float]]] = {}
    for scenario in SCENARIOS:
        runs = [run_scenario(scenario, seed=seed) for seed in seeds]
        benchmark[scenario] = {
            policy: {
                metric: round(
                    sum(run["policies"][policy][metric] for run in runs)
                    / len(runs), 6)
                for metric in _METRICS
            }
            for policy in POLICIES
        }
    return {"seeds": list(seeds), "scenarios": benchmark}


def run_demo() -> dict:
    """Small summary: headline availability/prep per scenario (seed 1)."""
    summary = {}
    for scenario in SCENARIOS:
        result = run_scenario(scenario, seed=1)
        summary[scenario] = {
            policy: {
                "availability": result["policies"][policy]["availability"],
                "prep_cost": result["policies"][policy]["prep_cost"],
                "wasted_prep": result["policies"][policy]["wasted_prep"],
            }
            for policy in POLICIES
        }
    return {"seed": 1, "scenarios": summary}
