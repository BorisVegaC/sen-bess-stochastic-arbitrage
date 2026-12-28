"""Pronosticadores day-ahead que se ajustan sobre la marcha: LEAR y LightGBM.

En cada decisión el modelo solo recibe la historia visible. De ella usa los días completos hasta ``d-1`` (sin
desfase) o ``d-2`` (24 h), y se vuelve a ajustar cada ``recalibration_days`` días con lo que era utilizable
**en la fecha del ajuste**. El pronóstico de un día depende entonces solo de la historia y no del día en que
comenzó el recorrido: se puede calcular por tramos, en cualquier orden, con el mismo resultado.

``d`` y ``d+1`` tienen modelos distintos, porque les corresponden brechas distintas (ver ``features``). Ambos
se entrenan con los objetivos publicados hasta el ajuste.
"""

from __future__ import annotations

import copy
import datetime as dt
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, ClassVar, Dict, Final, Literal, Mapping, NamedTuple, Optional, Protocol, Tuple, Union

import numpy as np
import pandas as pd

from data.schema import TZ_LOCAL, local_day_start_utc
from forecasting.boosting import Loss, fit_boosting
from forecasting.features import (
    CROSS_COLUMN,
    HOURS,
    DailyPrices,
    daily_prices,
    history_needed,
    linear_features,
    publication_gap,
    slot_positions,
    tree_features,
)
from forecasting.interface import InsufficientHistoryError
from forecasting.lear import Penalty, choose_penalties, fit_lear
from forecasting.local_slots import ONE_DAY, local_dates
from forecasting.transforms import PriceTransform, robust_scale

Transform = Literal["crudo", "asinh+sinh", "asinh+duan"]
MONDAY: Final[int] = dt.date(2024, 7, 15).toordinal()  # origen del calendario de ajustes
PENALTY_DAYS: Final[int] = 7  # la penalización de LEAR se elige cada lunes aunque se recalibre a diario
MIN_TRAINING_DAYS: Final[int] = 28


# ---------------------------------------------------------------------------
# Configuraciones
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LearConfig:
    """Configuración de LEAR.

    Attributes:
        transform: Escala del ajuste y forma de volver a USD/MWh.
        window_days: Días de ajuste; ``None`` = todos los publicados.
        penalty: Criterio que fija la penalización.
        weekly_mean: Agrega el perfil medio de los 7 últimos días publicados.
        recalibration_days: Cada cuántos días se vuelven a estimar los coeficientes.
        cross_node: Agrega el precio de la otra barra.
    """

    family: ClassVar[str] = "lear"
    transform: Transform
    window_days: Optional[int]
    penalty: Penalty
    weekly_mean: bool
    recalibration_days: int = 7
    cross_node: bool = False


@dataclass(frozen=True)
class BoostingConfig:
    """Configuración de LightGBM; ver ``LearConfig`` para lo común.

    Attributes:
        loss: ``l2``, o ``huber`` sobre el precio crudo.
        num_leaves: Hojas por árbol.
    """

    family: ClassVar[str] = "lgbm"
    transform: Transform
    window_days: Optional[int]
    loss: Loss
    num_leaves: int
    recalibration_days: int = 28
    cross_node: bool = False


ModelConfig = Union[LearConfig, BoostingConfig]
FAMILIES: Final[Dict[str, Callable[..., ModelConfig]]] = {
    config.family: config for config in (LearConfig, BoostingConfig)
}


def config_to_dict(config: ModelConfig) -> Dict[str, Any]:
    """Representación para JSON; ``config_from_dict`` la invierte."""
    return {"family": config.family, **asdict(config)}


def config_from_dict(values: Mapping[str, Any]) -> ModelConfig:
    fields = dict(values)
    return FAMILIES[fields.pop("family")](**fields)


def refit_day(day: dt.date, every: int) -> dt.date:
    """Último ajuste programado hasta ``day``, inclusive. Con ``every=7`` es el lunes."""
    return day - (day.toordinal() - MONDAY) % every * ONE_DAY


# ---------------------------------------------------------------------------
# Ajuste
# ---------------------------------------------------------------------------
class Published(NamedTuple):
    """Lo utilizable en una decisión: precios de la barra y, si entra, de la otra."""

    prices: DailyPrices
    cross: Optional[DailyPrices]

    def same(self, other: Optional["Published"]) -> bool:
        """True si ambas contienen exactamente los mismos precios."""
        return other is not None and self.prices.first_day == other.prices.first_day and all(
            (mine is None and theirs is None)
            or (mine is not None and theirs is not None and np.array_equal(mine.observed, theirs.observed, True))
            for mine, theirs in zip(self, other)
        )


class _Sample(NamedTuple):
    """Muestra de ajuste de una brecha."""

    published: Published
    rows: np.ndarray
    transform: PriceTransform

    @property
    def target(self) -> np.ndarray:
        return self.transform.forward(self.published.prices.observed[self.rows])


class _Fitted(Protocol):
    residuals: np.ndarray

    def scaled(self, published: Published, position: int, gap: int) -> np.ndarray:
        """Pronóstico por slot en la escala del ajuste."""
        ...


class _FittedLear:
    def __init__(self, config: LearConfig, sample: _Sample, gap: int, penalties: np.ndarray) -> None:
        self._weekly_mean, self._transform = config.weekly_mean, sample.transform
        self._fit = fit_lear(*self._features(sample.published, sample.rows, gap), sample.target, penalties)
        self.residuals = self._fit.residuals

    def _features(self, published: Published, rows: np.ndarray, gap: int) -> Tuple[np.ndarray, np.ndarray]:
        return linear_features(*published, rows, gap, self._weekly_mean, self._transform)

    def scaled(self, published: Published, position: int, gap: int) -> np.ndarray:
        common, own = self._features(published, np.array([position]), gap)
        return self._fit.predict(common[0], own[:, 0])


class _FittedBoosting:
    def __init__(self, config: BoostingConfig, sample: _Sample, gap: int) -> None:
        features, target = tree_features(*sample.published, sample.rows, gap), sample.target
        valid = np.isfinite(target.ravel())
        self._booster = fit_boosting(
            features[valid], target.ravel()[valid], config.loss, config.num_leaves, target.shape[1] // HOURS
        )
        self.residuals = target - np.asarray(self._booster.predict(features)).reshape(target.shape)

    def scaled(self, published: Published, position: int, gap: int) -> np.ndarray:
        return np.asarray(self._booster.predict(tree_features(*published, np.array([position]), gap)))


class _Model(NamedTuple):
    """Modelo de una brecha, listo para pronosticar en USD/MWh."""

    fitted: _Fitted
    transform: PriceTransform
    ceiling: float

    def predict(self, published: Published, position: int, gap: int, smearing: bool) -> np.ndarray:
        """CMg por slot, acotado a ``[0, máximo de la ventana de ajuste]``."""
        values, back = self.fitted.scaled(published, position, gap), self.transform
        prices = back.smearing(values, self.fitted.residuals) if smearing else back.inverse(values)
        return np.asarray(np.clip(prices, 0.0, self.ceiling))


class _Dated:
    """Resultados por brecha que solo valen para una muestra: se descartan si cambia algún precio de ella."""

    def __init__(self) -> None:
        self.published: Optional[Published] = None
        self.by_gap: Dict[int, Any] = {}

    def refresh(self, published: Published) -> None:
        if not published.same(self.published):
            self.published, self.by_gap = published, {}


class LearnedForecaster:
    """``PriceForecaster`` que se recalibra con lo publicado.

    Guarda los últimos ajustes solo para no repetirlos, y los reutiliza por sus datos, nunca por la fecha.

    Args:
        config: Familia e hiperparámetros.
        info_lag_hours: Desfase de publicación con que se cortó la historia que recibirá.
    """

    def __init__(self, config: ModelConfig, info_lag_hours: int) -> None:
        self._config, self._lag, self._gap = config, info_lag_hours, publication_gap(info_lag_hours)
        self._models, self._penalties = _Dated(), _Dated()

    @property
    def name(self) -> str:
        return self._config.family

    def with_inverse(self, transform: Transform) -> "LearnedForecaster":
        """El mismo modelo con la otra vuelta de ``asinh`` a USD/MWh. Comparten los ajustes, que son idénticos.

        Raises:
            ValueError: Alguna de las dos es el precio crudo, que se ajusta en otra escala.
        """
        if "crudo" in (transform, self._config.transform):
            raise ValueError("Solo asinh+sinh y asinh+duan comparten ajuste.")
        twin = copy.copy(self)
        twin._config = replace(self._config, transform=transform)
        return twin

    def predict(
        self, decision_ts: pd.Timestamp, target_timestamps: pd.DatetimeIndex, history_df: pd.DataFrame
    ) -> np.ndarray:
        """Ver ``PriceForecaster.predict``. Con ``cross_node``, la historia debe traer la columna ``CROSS_COLUMN``.

        Raises:
            InsufficientHistoryError: Faltan días para los rezagos o para el ajuste.
        """
        day, every = decision_ts.tz_convert(TZ_LOCAL).date(), self._config.recalibration_days
        published = self._published(history_df, day)
        self._models.refresh(self._as_of(history_df, refit_day(day, every)))
        self._penalties.refresh(self._as_of(history_df, refit_day(day, max(every, PENALTY_DAYS))))
        dates = local_dates(target_timestamps)
        slots = slot_positions(target_timestamps, published.prices.filled.shape[1])
        parts = []
        for target in np.unique(dates):  # los días vienen en orden y cada uno es contiguo
            position = published.prices.position(target.item())
            gap = position - (len(published.prices.filled) - 1)
            if gap not in self._models.by_gap:
                self._models.by_gap[gap] = self._fit(gap)
            smearing = self._config.transform == "asinh+duan"
            parts.append(self._models.by_gap[gap].predict(published, position, gap, smearing)[slots[dates == target]])
        return np.concatenate(parts)

    def _published(self, history_df: pd.DataFrame, day: dt.date) -> Published:
        last = day - self._gap * ONE_DAY
        cross = daily_prices(history_df, last, CROSS_COLUMN) if self._config.cross_node else None
        return Published(daily_prices(history_df, last), cross)

    def _as_of(self, history_df: pd.DataFrame, day: dt.date) -> Published:
        """Lo que era utilizable al decidir en ``day``."""
        cutoff = local_day_start_utc(day) - pd.Timedelta(hours=self._lag)
        return self._published(history_df.iloc[: int(history_df.index.searchsorted(cutoff))], day)

    def _sample(self, published: Optional[Published], gap: int) -> _Sample:
        assert published is not None
        observed, first = published.prices.observed, history_needed(gap)
        if self._config.window_days is not None:
            first = max(first, len(observed) - self._config.window_days)
        rows = np.arange(first, len(observed))
        if rows.size < MIN_TRAINING_DAYS:
            raise InsufficientHistoryError(
                f"{self.name}: hay {rows.size} días para ajustar y se requieren al menos {MIN_TRAINING_DAYS}."
            )
        transform = PriceTransform(robust_scale(observed[rows]), asinh=self._config.transform != "crudo")
        return _Sample(published, rows, transform)

    def _penalties_for(self, config: LearConfig, gap: int) -> np.ndarray:
        if gap not in self._penalties.by_gap:
            sample = self._sample(self._penalties.published, gap)
            common, own = linear_features(*sample.published, sample.rows, gap, config.weekly_mean, sample.transform)
            self._penalties.by_gap[gap] = choose_penalties(common, own, sample.target, config.penalty)
        return np.asarray(self._penalties.by_gap[gap])

    def _fit(self, gap: int) -> Any:
        config, sample = self._config, self._sample(self._models.published, gap)
        fitted: _Fitted = (
            _FittedLear(config, sample, gap, self._penalties_for(config, gap)) if isinstance(config, LearConfig)
            else _FittedBoosting(config, sample, gap)
        )
        ceiling = float(np.nanmax(sample.published.prices.observed[sample.rows]))
        return _Model(fitted, sample.transform, ceiling)
