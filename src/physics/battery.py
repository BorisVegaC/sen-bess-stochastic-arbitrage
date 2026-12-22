"""Modelo físico de un sistema de almacenamiento por baterías (BESS).

Convenciones
------------
* Las potencias ``charge_mw`` y ``discharge_mw`` se miden en el lado AC
  (punto de conexión a la red), son no negativas y no pueden ser
  simultáneamente positivas.
* La potencia neta es ``P_net = P_d - P_c`` (positiva = inyección a la red).
* El SoC se expresa en MWh almacenados (lado DC) y su dinámica es::

      SoC[t+1] = SoC[t] * (1 - self_discharge_per_h * dt)
                 + eta_c * P_c * dt - (P_d / eta_d + aux_load_mw) * dt

* El costo de degradación se cobra por MWh descargado en el lado AC
  (energía entregada a la red), coherente con el término
  ``deg * P_d * dt`` de la función objetivo de los modelos MILP/MPC.
* Los ciclos equivalentes se definen como energía descargada en el lado DC
  dividida por la capacidad utilizable (``SoC_max - SoC_min``);
  ``equivalent_cycles_nominal`` usa la capacidad nominal.
* Balance exacto: ``E_ac_in - E_ac_out = dSoC + conversion_losses_mwh``, con
  pérdidas de conversión, autodescarga y consumo auxiliar incluidas.

Límites duros y reserva
-----------------------
``soc_min`` es un límite duro. Con autodescarga o auxiliares > 0, el reposo en
``soc_min`` es infactible: ``"strict"`` lo rechaza y ``"clip"`` aplica la carga
mínima que sostiene el SoC (igual que haría un MILP con la misma restricción).

``soc_floor_mwh`` es una reserva que solo limita la **descarga**: si el SoC ya
está bajo la reserva, reposo y carga siguen siendo válidos.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, List, Literal, Optional, Tuple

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
        energy_charged_dc_mwh: Energía que ingresó a las celdas [MWh].
        conversion_losses_mwh: Pérdidas del paso (conversión, autodescarga y
            auxiliares) [MWh].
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
    energy_charged_dc_mwh: float = 0.0
    conversion_losses_mwh: float = 0.0

    @property
    def net_power_mw(self) -> float:
        """Potencia neta aplicada ``P_d - P_c`` [MW]."""
        return self.discharge_mw - self.charge_mw


def _require_finite(**values: Optional[float]) -> None:
    """Lanza ``BatteryConstraintError`` si algún valor no nulo es NaN o inf."""
    for name, value in values.items():
        if value is not None and not math.isfinite(value):
            raise BatteryConstraintError(f"{name} debe ser finito (valor={value}).")


def _sanitize_power(value: float) -> float:
    """Lleva a 0.0 los residuos numéricos del solver en ``[-_TOL, 0)``."""
    return 0.0 if -_TOL <= value < 0.0 else value


class BatteryBESS:
    """Sistema BESS industrial con estado de carga y contabilidad acumulada.

    Args:
        power_max_mw: Potencia máxima de carga (AC) [MW]; también de descarga
            si ``discharge_power_max_mw`` es ``None``.
        capacity_mwh: Capacidad nominal [MWh].
        eta_charge: Eficiencia de carga, en (0, 1].
        eta_discharge: Eficiencia de descarga, en (0, 1].
        soc_min_frac: SoC mínimo como fracción de la capacidad nominal.
        soc_max_frac: SoC máximo como fracción de la capacidad nominal.
        degradation_cost_usd_per_mwh: Costo por MWh descargado [USD/MWh].
        initial_soc_frac: SoC inicial como fracción de la capacidad nominal.
        discharge_power_max_mw: Potencia máxima de descarga (AC) [MW].
        self_discharge_per_h: Autodescarga por hora sobre el SoC, en [0, 1).
        aux_load_mw: Consumo auxiliar constante alimentado desde las celdas [MW].
        ramp_rate_mw_per_h: Límite de ``|dP_net| / dt`` [MW/h]; ``None`` = sin
            límite. La potencia neta previa al primer paso es 0 MW.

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
        discharge_power_max_mw: Optional[float] = None,
        self_discharge_per_h: float = 0.0,
        aux_load_mw: float = 0.0,
        ramp_rate_mw_per_h: Optional[float] = None,
    ) -> None:
        _require_finite(
            power_max_mw=power_max_mw,
            capacity_mwh=capacity_mwh,
            eta_charge=eta_charge,
            eta_discharge=eta_discharge,
            soc_min_frac=soc_min_frac,
            soc_max_frac=soc_max_frac,
            degradation_cost_usd_per_mwh=degradation_cost_usd_per_mwh,
            initial_soc_frac=initial_soc_frac,
            discharge_power_max_mw=discharge_power_max_mw,
            self_discharge_per_h=self_discharge_per_h,
            aux_load_mw=aux_load_mw,
            ramp_rate_mw_per_h=ramp_rate_mw_per_h,
        )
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
        if discharge_power_max_mw is not None and discharge_power_max_mw <= 0.0:
            raise ValueError("discharge_power_max_mw debe ser > 0.")
        if not 0.0 <= self_discharge_per_h < 1.0:
            raise ValueError("self_discharge_per_h debe estar en [0, 1).")
        if aux_load_mw < 0.0:
            raise ValueError("aux_load_mw debe ser >= 0.")
        if ramp_rate_mw_per_h is not None and ramp_rate_mw_per_h <= 0.0:
            raise ValueError("ramp_rate_mw_per_h debe ser > 0.")

        self.power_max_mw: float = float(power_max_mw)
        self.capacity_mwh: float = float(capacity_mwh)
        self.eta_charge: float = float(eta_charge)
        self.eta_discharge: float = float(eta_discharge)
        self.soc_min_frac: float = float(soc_min_frac)
        self.soc_max_frac: float = float(soc_max_frac)
        self.degradation_cost_usd_per_mwh: float = float(degradation_cost_usd_per_mwh)
        self.discharge_power_max_mw: float = float(
            power_max_mw if discharge_power_max_mw is None else discharge_power_max_mw
        )
        self.self_discharge_per_h: float = float(self_discharge_per_h)
        self.aux_load_mw: float = float(aux_load_mw)
        self.ramp_rate_mw_per_h: Optional[float] = (
            None if ramp_rate_mw_per_h is None else float(ramp_rate_mw_per_h)
        )
        self.initial_soc_mwh: float = self._clamp_soc(float(initial_soc_frac) * self.capacity_mwh)

        self._soc_mwh: float = self.initial_soc_mwh
        self._energy_charged_ac_mwh: float = 0.0
        self._energy_discharged_ac_mwh: float = 0.0
        self._energy_discharged_dc_mwh: float = 0.0
        self._degradation_cost_usd: float = 0.0
        self._energy_charged_dc_mwh: float = 0.0
        self._conversion_losses_mwh: float = 0.0
        self._last_net_power_mw: float = 0.0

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
    def energy_charged_dc_mwh(self) -> float:
        """Energía acumulada ingresada a las celdas [MWh]."""
        return self._energy_charged_dc_mwh

    @property
    def conversion_losses_mwh(self) -> float:
        """Pérdidas acumuladas: conversión AC/DC, autodescarga y auxiliares [MWh]."""
        return self._conversion_losses_mwh

    @property
    def last_net_power_mw(self) -> float:
        """Última potencia neta aplicada ``P_d - P_c`` [MW] (0 tras ``reset``)."""
        return self._last_net_power_mw

    @property
    def cumulative_degradation_cost_usd(self) -> float:
        """Costo de degradación acumulado [USD]."""
        return self._degradation_cost_usd

    @property
    def equivalent_cycles(self) -> float:
        """Ciclos equivalentes acumulados sobre la capacidad utilizable."""
        return self.equivalent_cycles_for(self._energy_discharged_dc_mwh)

    @property
    def equivalent_cycles_nominal(self) -> float:
        """Ciclos equivalentes acumulados sobre la capacidad nominal."""
        return self._energy_discharged_dc_mwh / self.capacity_mwh

    # ------------------------------------------------------------------
    # Cálculos puros (sin efectos sobre el estado)
    # ------------------------------------------------------------------
    def _clamp_soc(self, soc_mwh: float) -> float:
        """Acota a ``[soc_min, soc_max]`` (elimina deriva de punto flotante)."""
        return min(max(soc_mwh, self.soc_min_mwh), self.soc_max_mwh)

    def _effective_floor(self, soc_floor_mwh: Optional[float]) -> float:
        """Piso de descarga: ``max(soc_min, soc_floor_mwh)``, ya validado."""
        if soc_floor_mwh is None:
            return self.soc_min_mwh
        _require_finite(soc_floor_mwh=soc_floor_mwh)
        if soc_floor_mwh > self.soc_max_mwh + _TOL:
            raise BatteryConstraintError(
                f"soc_floor_mwh {soc_floor_mwh:.6f} excede el SoC máximo {self.soc_max_mwh:.6f} MWh."
            )
        return max(self.soc_min_mwh, soc_floor_mwh)

    def _check_dt(self, dt_h: float) -> None:
        """Valida que ``dt_h`` sea finito, positivo y compatible con la autodescarga."""
        _require_finite(dt_h=dt_h)
        if dt_h <= 0.0:
            raise BatteryConstraintError("dt_h debe ser > 0.")
        if self.self_discharge_per_h * dt_h > 1.0:
            raise BatteryConstraintError("self_discharge_per_h * dt_h debe ser <= 1.")

    def _idle_soc(self, soc_mwh: float, dt_h: float) -> float:
        """SoC tras ``dt_h`` en reposo (solo autodescarga y auxiliares)."""
        return soc_mwh * (1.0 - self.self_discharge_per_h * dt_h) - self.aux_load_mw * dt_h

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
            self._idle_soc(soc_mwh, dt_h)
            + self.eta_charge * charge_mw * dt_h
            - discharge_mw * dt_h / self.eta_discharge
        )

    def max_charge_power(self, dt_h: float = 1.0, soc_mwh: Optional[float] = None) -> float:
        """Máxima carga factible por potencia y ``SoC_max`` [MW] (no aplica rampa)."""
        self._check_dt(dt_h)
        soc = self._soc_mwh if soc_mwh is None else soc_mwh
        headroom = max(self.soc_max_mwh - self._idle_soc(soc, dt_h), 0.0)
        return min(self.power_max_mw, headroom / (self.eta_charge * dt_h))

    def max_discharge_power(
        self,
        dt_h: float = 1.0,
        soc_mwh: Optional[float] = None,
        soc_floor_mwh: Optional[float] = None,
    ) -> float:
        """Máxima descarga factible por potencia, ``SoC_min`` y reserva [MW].

        No aplica rampa; ver ``net_power_bounds``.
        """
        self._check_dt(dt_h)
        soc = self._soc_mwh if soc_mwh is None else soc_mwh
        floor = self._effective_floor(soc_floor_mwh)
        available = max(self._idle_soc(soc, dt_h) - floor, 0.0)
        return min(self.discharge_power_max_mw, available * self.eta_discharge / dt_h)

    def net_power_bounds(
        self, dt_h: float = 1.0, soc_floor_mwh: Optional[float] = None
    ) -> Tuple[float, float]:
        """Intervalo factible de ``P_net = P_d - P_c`` desde el estado actual.

        Integra potencia, SoC, reserva y rampa. El límite superior es negativo
        cuando se requiere una carga mínima para sostener ``SoC_min``.

        Raises:
            BatteryConstraintError: Si ninguna potencia cumple todas las
                restricciones (p. ej. la rampa impide frenar la descarga).
        """
        lower = -self.max_charge_power(dt_h)
        upper = self.max_discharge_power(dt_h, soc_floor_mwh=soc_floor_mwh)
        deficit = self.soc_min_mwh - self._idle_soc(self._soc_mwh, dt_h)
        if deficit > _TOL:
            upper = -deficit / (self.eta_charge * dt_h)
        if self.ramp_rate_mw_per_h is not None:
            max_delta = self.ramp_rate_mw_per_h * dt_h
            lower = max(lower, self._last_net_power_mw - max_delta)
            upper = min(upper, self._last_net_power_mw + max_delta)
        if lower > upper + _TOL:
            raise BatteryConstraintError(
                f"Sin potencia factible: se requiere P_net >= {lower:.6f} MW y "
                f"P_net <= {upper:.6f} MW (potencia, SoC, reserva o rampa incompatibles)."
            )
        return min(lower, upper), upper

    def check_constraints(
        self,
        charge_mw: float,
        discharge_mw: float,
        dt_h: float = 1.0,
        soc_mwh: Optional[float] = None,
        soc_floor_mwh: Optional[float] = None,
    ) -> List[str]:
        """Lista las restricciones físicas que violaría una acción.

        Args:
            charge_mw: Potencia de carga AC [MW].
            discharge_mw: Potencia de descarga AC [MW].
            dt_h: Duración del paso [h].
            soc_mwh: SoC de partida; por defecto el SoC actual.
            soc_floor_mwh: Reserva dinámica que limita la descarga [MWh].

        La rampa se evalúa siempre contra la última potencia neta aplicada.

        Returns:
            Lista de descripciones de violaciones (vacía si es factible).
        """
        soc = self._soc_mwh if soc_mwh is None else soc_mwh
        violations: List[str] = []

        try:
            _require_finite(charge_mw=charge_mw, discharge_mw=discharge_mw, soc_mwh=soc)
            self._check_dt(dt_h)
            floor = self._effective_floor(soc_floor_mwh)
        except BatteryConstraintError as exc:
            return [str(exc)]
        if charge_mw < -_TOL or discharge_mw < -_TOL:
            violations.append("Las potencias no pueden ser negativas.")
        if charge_mw > _TOL and discharge_mw > _TOL:
            violations.append("Carga y descarga simultáneas no permitidas.")
        if charge_mw > self.power_max_mw + _TOL:
            violations.append(
                f"Carga {charge_mw:.6f} MW excede potencia máxima {self.power_max_mw:.6f} MW."
            )
        if discharge_mw > self.discharge_power_max_mw + _TOL:
            violations.append(
                f"Descarga {discharge_mw:.6f} MW excede potencia máxima "
                f"{self.discharge_power_max_mw:.6f} MW."
            )
        if self.ramp_rate_mw_per_h is not None:
            delta = abs(discharge_mw - charge_mw - self._last_net_power_mw)
            if delta > self.ramp_rate_mw_per_h * dt_h + _TOL:
                violations.append(
                    f"Rampa {delta / dt_h:.6f} MW/h excede el límite "
                    f"{self.ramp_rate_mw_per_h:.6f} MW/h."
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
        elif discharge_mw > _TOL and soc_next < floor - _TOL:
            violations.append(
                f"Descarga deja el SoC en {soc_next:.6f} MWh, bajo la reserva {floor:.6f} MWh."
            )
        return violations

    def is_feasible(
        self,
        charge_mw: float,
        discharge_mw: float,
        dt_h: float = 1.0,
        soc_mwh: Optional[float] = None,
        soc_floor_mwh: Optional[float] = None,
    ) -> bool:
        """Indica si la acción cumple todas las restricciones físicas."""
        return not self.check_constraints(charge_mw, discharge_mw, dt_h, soc_mwh, soc_floor_mwh)

    # ------------------------------------------------------------------
    # Transición de estado
    # ------------------------------------------------------------------
    def step(
        self,
        charge_mw: float = 0.0,
        discharge_mw: float = 0.0,
        dt_h: float = 1.0,
        mode: StepMode = "strict",
        soc_floor_mwh: Optional[float] = None,
    ) -> StepResult:
        """Avanza un paso de tiempo y actualiza el estado interno.

        En modo ``"strict"`` toda violación lanza ``BatteryConstraintError`` y
        el estado queda intacto. En modo ``"clip"`` la potencia neta se proyecta
        al intervalo de ``net_power_bounds``; si ese intervalo es vacío también
        lanza. Valores no finitos o negativos, ``dt_h <= 0`` y carga/descarga
        simultáneas se rechazan siempre. Residuos del solver en
        ``[-1e-9, 0)`` se tratan como 0.

        Args:
            charge_mw: Potencia de carga solicitada (AC) [MW].
            discharge_mw: Potencia de descarga solicitada (AC) [MW].
            dt_h: Duración del paso [h].
            mode: ``"strict"`` (rechazar) o ``"clip"`` (acotar).
            soc_floor_mwh: Reserva dinámica que limita la descarga [MWh].

        Returns:
            ``StepResult`` con la acción aplicada y la contabilidad del paso.

        Raises:
            BatteryConstraintError: Si la acción es inválida o infactible.
            ValueError: Si ``mode`` no es ``"strict"`` ni ``"clip"``.
        """
        if mode not in ("strict", "clip"):
            raise ValueError("mode debe ser 'strict' o 'clip'.")
        _require_finite(charge_mw=charge_mw, discharge_mw=discharge_mw)
        self._check_dt(dt_h)
        charge = _sanitize_power(charge_mw)
        discharge = _sanitize_power(discharge_mw)
        if charge < 0.0 or discharge < 0.0:
            raise BatteryConstraintError("Las potencias no pueden ser negativas.")
        if charge > _TOL and discharge > _TOL:
            raise BatteryConstraintError("Carga y descarga simultáneas no permitidas.")

        applied_charge, applied_discharge = charge, discharge
        if mode == "strict":
            violations = self.check_constraints(
                charge, discharge, dt_h, soc_floor_mwh=soc_floor_mwh
            )
            if violations:
                raise BatteryConstraintError(" ".join(violations))
        else:
            lower, upper = self.net_power_bounds(dt_h, soc_floor_mwh)
            net = min(max(discharge - charge, lower), upper)
            applied_charge = -net if net < 0.0 else 0.0
            applied_discharge = net if net > 0.0 else 0.0

        soc_prev = self._soc_mwh
        soc_next = self._clamp_soc(
            self.project_soc(soc_prev, applied_charge, applied_discharge, dt_h)
        )

        e_charged_ac = applied_charge * dt_h
        e_discharged_ac = applied_discharge * dt_h
        e_discharged_dc = e_discharged_ac / self.eta_discharge
        e_charged_dc = e_charged_ac * self.eta_charge
        losses = (
            (e_charged_ac - e_charged_dc)
            + (e_discharged_dc - e_discharged_ac)
            + (soc_prev - self._idle_soc(soc_prev, dt_h))
        )
        cost = e_discharged_ac * self.degradation_cost_usd_per_mwh

        self._soc_mwh = soc_next
        self._energy_charged_ac_mwh += e_charged_ac
        self._energy_discharged_ac_mwh += e_discharged_ac
        self._energy_discharged_dc_mwh += e_discharged_dc
        self._degradation_cost_usd += cost
        self._energy_charged_dc_mwh += e_charged_dc
        self._conversion_losses_mwh += losses
        self._last_net_power_mw = applied_discharge - applied_charge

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
                abs(applied_charge - charge) > _TOL or abs(applied_discharge - discharge) > _TOL
            ),
            energy_charged_dc_mwh=e_charged_dc,
            conversion_losses_mwh=losses,
        )

    def reset(self, soc_mwh: Optional[float] = None) -> None:
        """Reinicia el estado, los acumuladores y la última potencia neta.

        Args:
            soc_mwh: SoC inicial [MWh]; por defecto el SoC inicial configurado.

        Raises:
            BatteryConstraintError: Si el SoC no es finito o está fuera de límites.
        """
        soc = self.initial_soc_mwh if soc_mwh is None else float(soc_mwh)
        _require_finite(soc_mwh=soc)
        if not self.soc_min_mwh - _TOL <= soc <= self.soc_max_mwh + _TOL:
            raise BatteryConstraintError(
                f"SoC {soc:.6f} MWh fuera de [{self.soc_min_mwh:.6f}, {self.soc_max_mwh:.6f}]."
            )
        self._soc_mwh = self._clamp_soc(soc)
        self._energy_charged_ac_mwh = 0.0
        self._energy_discharged_ac_mwh = 0.0
        self._energy_discharged_dc_mwh = 0.0
        self._degradation_cost_usd = 0.0
        self._energy_charged_dc_mwh = 0.0
        self._conversion_losses_mwh = 0.0
        self._last_net_power_mw = 0.0
