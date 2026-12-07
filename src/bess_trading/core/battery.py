"""Battery parameters and evolving state."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class BatteryParams:
    """Static battery and site parameters.

    SOC limits are fractions of *current usable* energy (nameplate x SOH), so the
    operating window shrinks as the battery ages.
    """

    power_mw: float = 1.0
    energy_mwh: float = 2.0  # nameplate at SOH = 1
    eta_charge: float = 0.95  # one-way; round trip ~ 0.9025
    eta_discharge: float = 0.95
    soc_min: float = 0.05
    soc_max: float = 0.95
    soc_initial: float = 0.50  # also the default terminal target
    grid_fee_charge_eur_mwh: float = 0.0  # e.g. energy-link tariff on withdrawal
    grid_fee_discharge_eur_mwh: float = 0.0  # e.g. feed-in tariff
    replacement_cost_eur_per_mwh: float = 250_000.0  # used to monetise SOH loss
    eol_soh: float = 0.80

    def __post_init__(self):
        assert 0 < self.eta_charge <= 1 and 0 < self.eta_discharge <= 1
        assert 0 <= self.soc_min < self.soc_max <= 1
        assert self.soc_min <= self.soc_initial <= self.soc_max
        assert 0 < self.eol_soh < 1

    @property
    def round_trip_efficiency(self) -> float:
        return self.eta_charge * self.eta_discharge

    def value_of_soh_loss(self, delta_soh: float) -> float:
        """EUR value of losing `delta_soh` of SOH, pro rata over the usable life (1 -> EOL)."""
        return delta_soh / (1.0 - self.eol_soh) * self.replacement_cost_eur_per_mwh * self.energy_mwh


@dataclass(frozen=True)
class BatteryState:
    soc_mwh: float
    soh: float = 1.0
    cum_discharge_mwh: float = 0.0
    cum_efc: float = 0.0  # equivalent full cycles (vs nameplate)
    age_days: float = 0.0

    def usable_energy_mwh(self, p: BatteryParams) -> float:
        return p.energy_mwh * self.soh

    def soc_bounds_mwh(self, p: BatteryParams) -> tuple[float, float]:
        e = self.usable_energy_mwh(p)
        return p.soc_min * e, p.soc_max * e

    def clipped(self, p: BatteryParams) -> BatteryState:
        """Clip SOC into the (possibly shrunk) window after an SOH update."""
        lo, hi = self.soc_bounds_mwh(p)
        return replace(self, soc_mwh=min(max(self.soc_mwh, lo), hi))

    @classmethod
    def initial(cls, p: BatteryParams, soh: float = 1.0) -> BatteryState:
        return cls(soc_mwh=p.soc_initial * p.energy_mwh * soh, soh=soh)
