"""Name -> factory for forecasters and degradation models (config `type:` strings).

A factory is any callable taking the spec's params as kwargs. Each strategy gets
fresh instances, so stateful models (e.g. SOH forecasters) never share history.
"""

from collections.abc import Callable

from ..core.degradation import EmpiricalFadeDegradation, LinearThroughputDegradation, NoDegradation
from ..core.forecast import LagBlendForecaster, PerfectForesight

FORECASTERS: dict[str, Callable] = {}
DEGRADATION: dict[str, Callable] = {}


def _register(table: dict, kind: str, name: str):
    def deco(factory):
        if name in table and table[name] is not factory:
            raise ValueError(f"{kind} {name!r} already registered")
        table[name] = factory
        return factory

    return deco


def register_forecaster(name: str):
    return _register(FORECASTERS, "forecaster", name)


def register_degradation(name: str):
    return _register(DEGRADATION, "degradation model", name)


def _build(table: dict, kind: str, name: str, params: dict):
    if name not in table:
        raise KeyError(f"unknown {kind} {name!r}; registered: {sorted(table)}")
    return table[name](**params)


def build_forecaster(name: str, params: dict):
    return _build(FORECASTERS, "forecaster", name, params)


def build_degradation(name: str, params: dict):
    return _build(DEGRADATION, "degradation model", name, params)


register_forecaster("oracle")(PerfectForesight)
register_forecaster("lag_blend")(lambda lags, name=None: LagBlendForecaster(lags, name=name))
register_degradation("none")(NoDegradation)
register_degradation("linear")(LinearThroughputDegradation)
register_degradation("empirical")(EmpiricalFadeDegradation)
