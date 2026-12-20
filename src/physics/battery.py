"""Modelo físico de un sistema de almacenamiento por baterías (BESS).

Convenciones
------------
* Las potencias ``charge_mw`` y ``discharge_mw`` se miden en el lado AC
  (punto de conexión a la red), son no negativas y no pueden ser
  simultáneamente positivas.
* El SoC se expresa en MWh almacenados (lado DC) y su dinámica es::

      SoC[t+1] = SoC[t] + eta_c * P_c * dt - P_d * dt / eta_d

* El costo de degradación se cobra por MWh descargado en el lado AC
  (energía entregada a la red), coherente con el término
  ``deg * P_d * dt`` de la función objetivo de los modelos MILP/MPC.
* Los ciclos equivalentes se definen como energía descargada en el lado DC
  dividida por la capacidad utilizable (``SoC_max - SoC_min``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, List, Literal, Optional

_TOL: Final[float] = 1e-9

StepMode = Literal["strict", "clip"]


class BatteryConstraintError(ValueError):
    """Se intentó una operación que viola restricciones físicas del BESS."""


@dataclass(frozen=True)
class StepResult:
    """Resultado inmutable de una transición de estado de la batería.

    Attributes:
        soc_prev_mwh: SoC antes del paso [MWh].
        soc_next_mwh: SoC después del paso [MWh].
        charge_mw: Potencia de carga efectivamente aplicada (AC) [MW].
        discharge_mw: Potencia de descarga efectivamente aplicada (AC) [MW].
        requested_charge_mw: Potencia de carga solicitada [MW].
        requested_discharge_mw: Potencia de descarga solicitada [MW].
        dt_h: Duración del paso [h].
        energy_charged_ac_mwh: Energía tomada de la red [MWh].
        energy_discharged_ac_mwh: Energía entregada a la red [MWh].
        energy_discharged_dc_mwh: Energía extraída de las celdas [MWh].
        degradation_cost_usd: Costo de degradación del paso [USD].
        clipped: True si la acción solicitada fue acotada.
    """

    soc_prev_mwh: float
    soc_next_mwh: float
    charge_mw: float
    discharge_mw: float
    requested_charge_mw: float
    requested_discharge_mw: float
    dt_h: float
    energy_charged_ac_mwh: float
    energy_discharged_ac_mwh: float
    energy_discharged_dc_mwh: float
    degradation_cost_usd: float
    clipped: bool


class BatteryBESS:
    """Sistema BESS industrial con estado de carga y contabilidad acumulada.

    Args:
        power_max_mw: Potencia máxima de carga/descarga (AC) [MW].
        capacity_mwh: Capacidad nominal [MWh].
        eta_charge: Eficiencia de carga, en (0, 1].
        eta_discharge: Eficiencia de descarga, en (0, 1].
        soc_min_frac: SoC mínimo como fracción de la capacidad nominal.
        soc_max_frac: SoC máximo como fracción de la capacidad nominal.
        degradation_cost_usd_per_mwh: Costo por MWh descargado [USD/MWh].
        initial_soc_frac: SoC inicial como fracción de la capacidad nominal.

    Raises:
        ValueError: Si algún parámetro es físicamente inconsistente.
    """

    def __init__(
        self,
        power_max_mw: float = 10.0,
        capacity_mwh: float = 40.0,
        eta_charge: float = 0.95,
        eta_discharge: float = 0.95,
        soc_min_frac: float = 0.10,
        soc_max_frac: float = 0.95,
        degradation_cost_usd_per_mwh: float = 5.0,
        initial_soc_frac: float = 0.50,
    ) -> None:
        if power_max_mw <= 0.0:
            raise ValueError("power_max_mw debe ser > 0.")
        if capacity_mwh <= 0.0:
            raise ValueError("capacity_mwh debe ser > 0.")
        if not 0.0 < eta_charge <= 1.0:
            raise ValueError("eta_charge debe estar en (0, 1].")
        if not 0.0 < eta_discharge <= 1.0:
            raise ValueError("eta_discharge debe estar en (0, 1].")
        if not 0.0 <= soc_min_frac < soc_max_frac <= 1.0:
            raise ValueError("Se requiere 0 <= soc_min_frac < soc_max_frac <= 1.")
        if degradation_cost_usd_per_mwh < 0.0:
            raise ValueError("degradation_cost_usd_per_mwh debe ser >= 0.")
        if not soc_min_frac - _TOL <= initial_soc_frac <= soc_max_frac + _TOL:
            raise ValueError("initial_soc_frac debe estar entre soc_min_frac y soc_max_frac.")

        self.power_max_mw: float = float(power_max_mw)
        self.capacity_mwh: float = float(capacity_mwh)
        self.eta_charge: float = float(eta_charge)
        self.eta_discharge: float = float(eta_discharge)
        self.soc_min_frac: float = float(soc_min_frac)
        self.soc_max_frac: float = float(soc_max_frac)
        self.degradation_cost_usd_per_mwh: float = float(degradation_cost_usd_per_mwh)
        self.initial_soc_mwh: float = float(initial_soc_frac) * self.capacity_mwh

        self._soc_mwh: float = self.initial_soc_mwh
        self._energy_charged_ac_mwh: float = 0.0
        self._energy_discharged_ac_mwh: float = 0.0
        self._energy_discharged_dc_mwh: float = 0.0
        self._degradation_cost_usd: float = 0.0

    # ------------------------------------------------------------------
    # Propiedades derivadas
    # ------------------------------------------------------------------
    @property
    def soc_min_mwh(self) -> float:
        """SoC mínimo admisible [MWh]."""
        return self.soc_min_frac * self.capacity_mwh

    @property
    def soc_max_mwh(self) -> float:
        """SoC máximo admisible [MWh]."""
        return self.soc_max_frac * self.capacity_mwh

    @property
    def usable_capacity_mwh(self) -> float:
        """Capacidad utilizable ``SoC_max - SoC_min`` [MWh]."""
        return self.soc_max_mwh - self.soc_min_mwh

    @property
    def soc_mwh(self) -> float:
        """SoC actual [MWh]."""
        return self._soc_mwh

    @property
    def soc_frac(self) -> float:
        """SoC actual como fracción de la capacidad nominal."""
        return self._soc_mwh / self.capacity_mwh

    @property
    def round_trip_efficiency(self) -> float:
        """Eficiencia de ida y vuelta ``eta_c * eta_d``."""
        return self.eta_charge * self.eta_discharge

    @property
    def energy_charged_ac_mwh(self) -> float:
        """Energía acumulada tomada de la red [MWh]."""
        return self._energy_charged_ac_mwh

    @property
    def energy_discharged_ac_mwh(self) -> float:
        """Energía acumulada entregada a la red [MWh]."""
        return self._energy_discharged_ac_mwh

    @property
    def energy_discharged_dc_mwh(self) -> float:
        """Energía acumulada extraída de las celdas [MWh]."""
        return self._energy_discharged_dc_mwh

    @property
    def cumulative_degradation_cost_usd(self) -> float:
        """Costo de degradación acumulado [USD]."""
        return self._degradation_cost_usd

    @property
    def equivalent_cycles(self) -> float:
        """Ciclos completos equivalentes acumulados."""
        return self.equivalent_cycles_for(self._energy_discharged_dc_mwh)

    # ------------------------------------------------------------------
    # Cálculos puros (sin efectos sobre el estado)
    # ------------------------------------------------------------------
    def equivalent_cycles_for(self, energy_discharged_dc_mwh: float) -> float:
        """Convierte energía descargada (DC) en ciclos equivalentes.

        Args:
            energy_discharged_dc_mwh: Energía extraída de las celdas [MWh].

        Returns:
            Ciclos equivalentes sobre la capacidad utilizable.
        """
        return energy_discharged_dc_mwh / self.usable_capacity_mwh

    def project_soc(
        self,
        soc_mwh: float,
        charge_mw: float,
        discharge_mw: float,
        dt_h: float = 1.0,
    ) -> float:
        """Calcula el SoC siguiente sin validar restricciones.

        Args:
            soc_mwh: SoC de partida [MWh].
            charge_mw: Potencia de carga AC [MW].
            discharge_mw: Potencia de descarga AC [MW].
            dt_h: Duración del paso [h].

        Returns:
            SoC al final del paso [MWh].
        """
        return (
            soc_mwh
            + self.eta_charge * charge_mw * dt_h
            - discharge_mw * dt_h / self.eta_discharge
        )

    def max_charge_power(self, dt_h: float = 1.0, soc_mwh: Optional[float] = None) -> float:
        """Máxima potencia de carga factible dado el SoC y ``SoC_max`` [MW]."""
        soc = self._soc_mwh if soc_mwh is None else soc_mwh
        headroom = max(self.soc_max_mwh - soc, 0.0)
        return min(self.power_max_mw, headroom / (self.eta_charge * dt_h))

    def max_discharge_power(self, dt_h: float = 1.0, soc_mwh: Optional[float] = None) -> float:
        """Máxima potencia de descarga factible dado el SoC y ``SoC_min`` [MW]."""
        soc = self._soc_mwh if soc_mwh is None else soc_mwh
        available = max(soc - self.soc_min_mwh, 0.0)
        return min(self.power_max_mw, available * self.eta_discharge / dt_h)

    def check_constraints(
        self,
        charge_mw: float,
        discharge_mw: float,
        dt_h: float = 1.0,
        soc_mwh: Optional[float] = None,
    ) -> List[str]:
        """Lista las restricciones físicas que violaría una acción.

        Args:
            charge_mw: Potencia de carga AC [MW].
            discharge_mw: Potencia de descarga AC [MW].
            dt_h: Duración del paso [h].
            soc_mwh: SoC de partida; por defecto el SoC actual.

        Returns:
            Lista de descripciones de violaciones (vacía si es factible).
        """
        soc = self._soc_mwh if soc_mwh is None else soc_mwh
        violations: List[str] = []

        if dt_h <= 0.0:
            violations.append("dt_h debe ser > 0.")
            return violations
        if charge_mw < -_TOL or discharge_mw < -_TOL:
            violations.append("Las potencias no pueden ser negativas.")
        if charge_mw > _TOL and discharge_mw > _TOL:
            violations.append("Carga y descarga simultáneas no permitidas.")
        if charge_mw > self.power_max_mw + _TOL:
            violations.append(
                f"Carga {charge_mw:.6f} MW excede potencia máxima {self.power_max_mw:.6f} MW."
            )
        if discharge_mw > self.power_max_mw + _TOL:
            violations.append(
                f"Descarga {discharge_mw:.6f} MW excede potencia máxima {self.power_max_mw:.6f} MW."
            )

        soc_next = self.project_soc(soc, charge_mw, discharge_mw, dt_h)
        if soc_next > self.soc_max_mwh + _TOL:
            violations.append(
                f"SoC resultante {soc_next:.6f} MWh excede el máximo {self.soc_max_mwh:.6f} MWh."
            )
        if soc_next < self.soc_min_mwh - _TOL:
            violations.append(
                f"SoC resultante {soc_next:.6f} MWh bajo el mínimo {self.soc_min_mwh:.6f} MWh."
            )
        return violations

    def is_feasible(
        self,
        charge_mw: float,
        discharge_mw: float,
        dt_h: float = 1.0,
        soc_mwh: Optional[float] = None,
    ) -> bool:
        """Indica si la acción cumple todas las restricciones físicas."""
        return not self.check_constraints(charge_mw, discharge_mw, dt_h, soc_mwh)

    # ------------------------------------------------------------------
    # Transición de estado
    # ------------------------------------------------------------------
    def step(
        self,
        charge_mw: float = 0.0,
        discharge_mw: float = 0.0,
        dt_h: float = 1.0,
        mode: StepMode = "strict",
    ) -> StepResult:
        """Avanza un paso de tiempo y actualiza el estado interno.

        En modo ``"strict"`` toda violación lanza ``BatteryConstraintError`` y
        el estado queda intacto. En modo ``"clip"`` las potencias se acotan a
        los máximos factibles (potencia nominal y límites de SoC). Valores
        negativos, ``dt_h <= 0`` y carga/descarga simultáneas se rechazan
        siempre.

        Args:
            charge_mw: Potencia de carga solicitada (AC) [MW].
            discharge_mw: Potencia de descarga solicitada (AC) [MW].
            dt_h: Duración del paso [h].
            mode: ``"strict"`` (rechazar) o ``"clip"`` (acotar).

        Returns:
            ``StepResult`` con la acción aplicada y la contabilidad del paso.

        Raises:
            BatteryConstraintError: Si la acción es inválida (o infactible en
                modo estricto).
            ValueError: Si ``mode`` no es ``"strict"`` ni ``"clip"``.
        """
        if mode not in ("strict", "clip"):
            raise ValueError("mode debe ser 'strict' o 'clip'.")
        if dt_h <= 0.0:
            raise BatteryConstraintError("dt_h debe ser > 0.")
        if charge_mw < 0.0 or discharge_mw < 0.0:
            raise BatteryConstraintError("Las potencias no pueden ser negativas.")
        if charge_mw > _TOL and discharge_mw > _TOL:
            raise BatteryConstraintError("Carga y descarga simultáneas no permitidas.")

        applied_charge, applied_discharge = charge_mw, discharge_mw
        if mode == "strict":
            violations = self.check_constraints(charge_mw, discharge_mw, dt_h)
            if violations:
                raise BatteryConstraintError(" ".join(violations))
        else:
            applied_charge = min(charge_mw, self.max_charge_power(dt_h))
            applied_discharge = min(discharge_mw, self.max_discharge_power(dt_h))

        soc_prev = self._soc_mwh
        soc_next = self.project_soc(soc_prev, applied_charge, applied_discharge, dt_h)
        # Elimina deriva de punto flotante en los bordes admisibles.
        soc_next = min(max(soc_next, self.soc_min_mwh), self.soc_max_mwh)

        e_charged_ac = applied_charge * dt_h
        e_discharged_ac = applied_discharge * dt_h
        e_discharged_dc = e_discharged_ac / self.eta_discharge
        cost = e_discharged_ac * self.degradation_cost_usd_per_mwh

        self._soc_mwh = soc_next
        self._energy_charged_ac_mwh += e_charged_ac
        self._energy_discharged_ac_mwh += e_discharged_ac
        self._energy_discharged_dc_mwh += e_discharged_dc
        self._degradation_cost_usd += cost

        return StepResult(
            soc_prev_mwh=soc_prev,
            soc_next_mwh=soc_next,
            charge_mw=applied_charge,
            discharge_mw=applied_discharge,
            requested_charge_mw=charge_mw,
            requested_discharge_mw=discharge_mw,
            dt_h=dt_h,
            energy_charged_ac_mwh=e_charged_ac,
            energy_discharged_ac_mwh=e_discharged_ac,
            energy_discharged_dc_mwh=e_discharged_dc,
            degradation_cost_usd=cost,
            clipped=(
                abs(applied_charge - charge_mw) > _TOL
                or abs(applied_discharge - discharge_mw) > _TOL
            ),
        )

    def reset(self, soc_mwh: Optional[float] = None) -> None:
        """Reinicia el estado y los acumuladores.

        Args:
            soc_mwh: SoC inicial [MWh]; por defecto el SoC inicial configurado.

        Raises:
            BatteryConstraintError: Si el SoC pedido está fuera de límites.
        """
        soc = self.initial_soc_mwh if soc_mwh is None else float(soc_mwh)
        if not self.soc_min_mwh - _TOL <= soc <= self.soc_max_mwh + _TOL:
            raise BatteryConstraintError(
                f"SoC {soc:.6f} MWh fuera de [{self.soc_min_mwh:.6f}, {self.soc_max_mwh:.6f}]."
            )
        self._soc_mwh = soc
        self._energy_charged_ac_mwh = 0.0
        self._energy_discharged_ac_mwh = 0.0
        self._energy_discharged_dc_mwh = 0.0
        self._degradation_cost_usd = 0.0
