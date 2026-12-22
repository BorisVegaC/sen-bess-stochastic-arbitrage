"""Esquema canónico de series de CMg (1 h o 15 min) y vista causal sin look-ahead.

Esquema (índice + columnas)
---------------------------
* Índice ``timestamp_utc``: ``DatetimeIndex`` UTC, estrictamente creciente,
  único y con saltos exactos de 1 h (o 15 min). Cada etiqueta es el
  **inicio** del intervalo ``[t, t+paso)``.
* ``timestamp_local`` (tz ``America/Santiago``), ``node`` (str),
  ``cmg_usd_mwh`` (float64), ``cmg_status`` (``E``/``P``/``R``/``UNKNOWN``),
  ``is_dst_repeated_hour``, ``is_post_jul2024_regime``, ``is_imputed`` (bool).
* Opcionales, validadas solo si existen: ``cmg_clp_kwh`` (float64, admite NaN)
  y ``version`` (str, etiqueta original de la fuente).

``is_post_jul2024_regime`` se evalúa sobre la **fecha local de Chile**
(``>= 2024-07-15``).
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, Final, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

TZ_LOCAL: Final[str] = "America/Santiago"
INDEX_NAME: Final[str] = "timestamp_utc"
HOUR: Final[pd.Timedelta] = pd.Timedelta(hours=1)
Freq = Literal["15min", "1h"]
FREQ_STEPS: Final[Dict[str, pd.Timedelta]] = {"15min": pd.Timedelta(minutes=15), "1h": HOUR}
REGIME_CHANGE_LOCAL_DATE: Final[pd.Timestamp] = pd.Timestamp("2024-07-15")
CMG_STATUS_VALUES: Final[Tuple[str, ...]] = ("E", "P", "R", "UNKNOWN")
CMG_COLUMN: Final[str] = "cmg_usd_mwh"

REQUIRED_COLUMNS: Final[Tuple[str, ...]] = (
    "timestamp_local",
    "node",
    CMG_COLUMN,
    "cmg_status",
    "is_dst_repeated_hour",
    "is_post_jul2024_regime",
    "is_imputed",
)
CLP_COLUMN: Final[str] = "cmg_clp_kwh"
VERSION_COLUMN: Final[str] = "version"
OPTIONAL_COLUMNS: Final[Tuple[str, ...]] = (CLP_COLUMN, VERSION_COLUMN)
_BOOL_COLUMNS: Final[Tuple[str, ...]] = (
    "is_dst_repeated_hour",
    "is_post_jul2024_regime",
    "is_imputed",
)


class SchemaValidationError(ValueError):
    """La serie no cumple el esquema canónico."""


# ---------------------------------------------------------------------------
# Frecuencia y calendario local
# ---------------------------------------------------------------------------
def freq_step(freq: str) -> pd.Timedelta:
    """Paso temporal de ``"15min"`` o ``"1h"``."""
    if freq not in FREQ_STEPS:
        raise ValueError(f"Frecuencia no soportada: {freq!r}; use {tuple(FREQ_STEPS)}.")
    return FREQ_STEPS[freq]


def local_day_start_utc(day: Union[dt.date, pd.Timestamp]) -> pd.Timestamp:
    """Primer instante (UTC) del día local (maneja 00:00 inexistente)."""
    midnight = pd.Timestamp(day).normalize()
    return midnight.tz_localize(TZ_LOCAL, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")


def local_day_hours(day: Union[dt.date, pd.Timestamp]) -> int:
    """Horas del día local: 23 (inicio de DST), 24 o 25 (fin de DST)."""
    start = pd.Timestamp(day).normalize()
    delta = local_day_start_utc(start + pd.Timedelta(days=1)) - local_day_start_utc(start)
    return int(delta / HOUR)


def dst_transition_days(
    start: Union[dt.date, pd.Timestamp], end: Union[dt.date, pd.Timestamp]
) -> Dict[dt.date, int]:
    """Días locales de 23 o 25 horas en ``[start, end]`` y su duración."""
    days = pd.date_range(pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize(), freq="D")
    lengths = {day.date(): local_day_hours(day) for day in days}
    return {day: hours for day, hours in lengths.items() if hours != 24}


# ---------------------------------------------------------------------------
# Derivación de columnas
# ---------------------------------------------------------------------------
def _is_utc(tz: object) -> bool:
    """Indica si ``tz`` es exactamente UTC."""
    return tz is dt.timezone.utc or str(tz) in ("UTC", "utc")


def compute_dst_repeated_flag(index_utc: pd.DatetimeIndex) -> np.ndarray:
    """Marca la **segunda pasada** de la hora local repetida (fin de DST).

    Una hora es segunda pasada si su reloj de pared local coincide con el de
    la hora UTC inmediatamente anterior. No requiere que la primera pasada
    esté presente en la serie.

    Args:
        index_utc: Índice tz-aware (UTC).

    Returns:
        Arreglo booleano alineado con ``index_utc``.
    """
    local_wall = index_utc.tz_convert(TZ_LOCAL).tz_localize(None)
    prev_wall = (index_utc - HOUR).tz_convert(TZ_LOCAL).tz_localize(None)
    return np.asarray(local_wall == prev_wall, dtype=bool)


def compute_regime_flag(index_utc: pd.DatetimeIndex) -> np.ndarray:
    """True si la fecha local de Chile es ``>= 2024-07-15``."""
    local_wall = index_utc.tz_convert(TZ_LOCAL).tz_localize(None)
    return np.asarray(local_wall >= REGIME_CHANGE_LOCAL_DATE, dtype=bool)


def normalize_status(values: Union[str, Sequence[object], pd.Series]) -> np.ndarray:
    """Normaliza siglas de estado a ``E``/``P``/``R``; otro valor -> ``UNKNOWN``."""
    series = pd.Series(values, dtype=object).astype(str).str.strip().str.upper()
    valid = series.isin(CMG_STATUS_VALUES)
    return np.where(valid, series, "UNKNOWN").astype(object)


def assemble_canonical_df(
    index_utc: pd.DatetimeIndex,
    node: str,
    cmg: Union[Sequence[float], np.ndarray, pd.Series],
    status: Union[str, Sequence[object], pd.Series] = "UNKNOWN",
    is_imputed: Union[bool, Sequence[bool], np.ndarray] = False,
    optional: Optional[Mapping[str, Union[Sequence[object], np.ndarray]]] = None,
) -> pd.DataFrame:
    """Construye un DataFrame con el esquema canónico y flags derivados.

    No exige continuidad (los cargadores pueden devolver huecos); use
    ``validate_canonical_df`` para la validación estricta.

    Args:
        index_utc: Índice UTC tz-aware.
        node: Nombre del nodo/barra.
        cmg: Valores de CMg [USD/MWh].
        status: Sigla de estado (escalar o por fila).
        is_imputed: Flag de imputación (escalar o por fila).
        optional: Columnas de ``OPTIONAL_COLUMNS`` a preservar.

    Returns:
        DataFrame indexado por ``timestamp_utc``.

    Raises:
        SchemaValidationError: Si el índice no es UTC tz-aware.
    """
    if not isinstance(index_utc, pd.DatetimeIndex) or not _is_utc(index_utc.tz):
        raise SchemaValidationError("El índice debe ser un DatetimeIndex tz-aware en UTC.")
    n = len(index_utc)
    index = index_utc.rename(INDEX_NAME)
    status_arr = normalize_status([status] * n if isinstance(status, str) else status)
    imputed_arr = np.broadcast_to(np.asarray(is_imputed, dtype=bool), (n,)).copy()
    out = pd.DataFrame(
        {
            "timestamp_local": index.tz_convert(TZ_LOCAL),
            "node": [str(node)] * n,
            CMG_COLUMN: np.asarray(cmg, dtype=np.float64),
            "cmg_status": status_arr,
            "is_dst_repeated_hour": compute_dst_repeated_flag(index),
            "is_post_jul2024_regime": compute_regime_flag(index),
            "is_imputed": imputed_arr,
        },
        index=index,
    )
    for name, values in (optional or {}).items():
        if name not in OPTIONAL_COLUMNS:
            raise SchemaValidationError(f"Columna opcional no reconocida: {name!r}.")
        out[name] = np.asarray(values, dtype=np.float64 if name == CLP_COLUMN else object)
    return out


# ---------------------------------------------------------------------------
# Validación
# ---------------------------------------------------------------------------
def validate_index_utc(
    index: pd.Index, require_continuous: bool = True, expected_freq: Freq = "1h"
) -> None:
    """Valida un índice temporal UTC único y estrictamente creciente.

    Args:
        index: Índice a validar.
        require_continuous: Si True exige saltos exactos de ``expected_freq``.
        expected_freq: ``"1h"`` o ``"15min"``.

    Raises:
        SchemaValidationError: Ante cualquier violación.
    """
    step = freq_step(expected_freq)
    if not isinstance(index, pd.DatetimeIndex):
        raise SchemaValidationError(f"El índice debe ser DatetimeIndex, no {type(index).__name__}.")
    if index.tz is None or not _is_utc(index.tz):
        raise SchemaValidationError(f"El índice debe ser tz-aware en UTC (tz={index.tz}).")
    if index.name != INDEX_NAME:
        raise SchemaValidationError(f"El índice debe llamarse '{INDEX_NAME}' (nombre={index.name!r}).")
    if len(index) == 0:
        raise SchemaValidationError("La serie está vacía.")
    if index.isna().any():
        raise SchemaValidationError("El índice contiene NaT.")
    if not index.is_unique:
        dup = index[index.duplicated()]
        raise SchemaValidationError(
            f"El índice UTC tiene {len(dup)} duplicados (primero: {dup[0]})."
        )
    if not index.is_monotonic_increasing:
        raise SchemaValidationError("El índice UTC no es estrictamente creciente.")
    if require_continuous and len(index) > 1:
        deltas = index[1:] - index[:-1]
        bad = np.flatnonzero(np.asarray(deltas != step))
        if bad.size:
            pos = int(bad[0])
            raise SchemaValidationError(
                f"Salto distinto de {expected_freq} en {index[pos]} -> {index[pos + 1]} "
                f"({deltas[pos]}); {bad.size} discontinuidades en total."
            )


    if expected_freq == "15min" and not bool((index == index.floor("15min")).all()):
        raise SchemaValidationError("El índice de 15min no está alineado a cuartos de hora.")


def _require_strings(series: pd.Series, name: str) -> None:
    if not (pd.api.types.is_string_dtype(series) and series.map(lambda v: isinstance(v, str)).all()):
        raise SchemaValidationError(f"La columna '{name}' debe contener solo str.")


def validate_canonical_df(df: pd.DataFrame, expected_freq: Freq = "1h") -> None:
    """Valida estrictamente el esquema canónico de una serie procesada.

    Verifica: índice UTC único, creciente y continuo (``expected_freq``);
    columnas obligatorias, opcionales presentes y tipos; ausencia de NaN/inf en CMg; estados válidos; un
    único nodo; coherencia de ``timestamp_local`` y de los flags derivados.

    Raises:
        SchemaValidationError: Ante cualquier violación (mensaje descriptivo).
    """
    if not isinstance(df, pd.DataFrame):
        raise SchemaValidationError(f"Se esperaba DataFrame, no {type(df).__name__}.")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaValidationError(f"Faltan columnas obligatorias: {missing}.")
    validate_index_utc(df.index, require_continuous=True, expected_freq=expected_freq)

    local = df["timestamp_local"]
    if not isinstance(local.dtype, pd.DatetimeTZDtype) or str(local.dtype.tz) != TZ_LOCAL:
        raise SchemaValidationError(f"'timestamp_local' debe ser datetime tz-aware {TZ_LOCAL}.")
    if not bool((pd.DatetimeIndex(local).tz_convert("UTC") == df.index).all()):
        raise SchemaValidationError("'timestamp_local' no coincide con el índice UTC.")

    cmg = df[CMG_COLUMN]
    if cmg.dtype != np.float64:
        raise SchemaValidationError(f"'{CMG_COLUMN}' debe ser float64 (es {cmg.dtype}).")
    if cmg.isna().any():
        raise SchemaValidationError(f"'{CMG_COLUMN}' contiene {int(cmg.isna().sum())} NaN.")
    if not np.isfinite(cmg.to_numpy()).all():
        raise SchemaValidationError(f"'{CMG_COLUMN}' contiene valores infinitos.")

    for col in _BOOL_COLUMNS:
        if df[col].dtype != np.bool_:
            raise SchemaValidationError(f"'{col}' debe ser bool (es {df[col].dtype}).")

    _require_strings(df["node"], "node")
    if df["node"].nunique() != 1 or (df["node"] == "").any():
        raise SchemaValidationError("Debe existir un único nodo no vacío por serie.")
    _require_strings(df["cmg_status"], "cmg_status")
    invalid = sorted(set(df["cmg_status"]) - set(CMG_STATUS_VALUES))
    if invalid:
        raise SchemaValidationError(f"cmg_status inválido: {invalid}; permitidos {CMG_STATUS_VALUES}.")

    if not np.array_equal(df["is_dst_repeated_hour"].to_numpy(), compute_dst_repeated_flag(df.index)):
        raise SchemaValidationError("'is_dst_repeated_hour' es incoherente con el índice UTC.")
    if not np.array_equal(df["is_post_jul2024_regime"].to_numpy(), compute_regime_flag(df.index)):
        raise SchemaValidationError("'is_post_jul2024_regime' es incoherente con la fecha local.")


    if CLP_COLUMN in df.columns:
        clp = df[CLP_COLUMN]
        if clp.dtype != np.float64 or np.isinf(clp.to_numpy(dtype=np.float64)).any():
            raise SchemaValidationError(f"'{CLP_COLUMN}' debe ser float64 sin infinitos.")
    if VERSION_COLUMN in df.columns:
        _require_strings(df[VERSION_COLUMN], VERSION_COLUMN)


# ---------------------------------------------------------------------------
# Vista causal
# ---------------------------------------------------------------------------
class CausalPriceView:
    """Vista de solo lectura que impide estructuralmente el look-ahead.

    Una decisión tomada en ``t`` solo puede conocer observaciones con
    ``index <= t - freq`` (el intervalo previo termina en ``t``): 1 h por
    defecto, 15 min con ``freq="15min"``.
    La vista guarda una copia inmutable de los datos y solo expone
    ``history_until`` / ``history_window``; ningún método devuelve
    observaciones con ``index >= t``.

    Args:
        prices: DataFrame canónico (se usa ``column``) o Serie UTC.
        column: Columna de precios cuando ``prices`` es DataFrame.
        freq: Resolución de la serie; debe coincidir con los datos.

    Raises:
        SchemaValidationError: Si los datos no cumplen el esquema.
    """

    def __init__(
        self,
        prices: Union[pd.DataFrame, pd.Series],
        column: str = CMG_COLUMN,
        freq: Freq = "1h",
    ) -> None:
        self._step: pd.Timedelta = freq_step(freq)
        self._freq: Freq = freq
        if isinstance(prices, pd.DataFrame):
            validate_canonical_df(prices, expected_freq=freq)
            series = prices[column]
        else:
            series = prices
            validate_index_utc(series.index, require_continuous=True, expected_freq=freq)
        values = np.array(series.to_numpy(dtype=np.float64), copy=True)
        if np.isnan(values).any():
            raise SchemaValidationError("La serie de precios contiene NaN.")
        values.flags.writeable = False
        self._values: np.ndarray = values
        self._index: pd.DatetimeIndex = pd.DatetimeIndex(series.index).copy()
        self._name: str = str(series.name) if series.name is not None else column

    @staticmethod
    def _as_utc(t: pd.Timestamp) -> pd.Timestamp:
        ts = pd.Timestamp(t)
        if ts.tzinfo is None:
            raise ValueError("t debe ser tz-aware; un instante naive es ambiguo.")
        return ts.tz_convert("UTC")

    def history_until(self, t: pd.Timestamp) -> pd.Series:
        """Observaciones con ``index <= t - freq`` (copia independiente).

        Args:
            t: Instante de decisión tz-aware.

        Returns:
            Serie con el historial conocido en ``t``; vacía si no hay datos.
        """
        cutoff = self._as_utc(t) - self._step
        k = int(self._index.searchsorted(cutoff, side="right"))
        return pd.Series(self._values[:k].copy(), index=self._index[:k], name=self._name)

    def history_window(self, t: pd.Timestamp, n_hours: int) -> pd.Series:
        """Observaciones de las últimas ``n_hours`` horas conocidas en ``t``."""
        if n_hours <= 0:
            raise ValueError("n_hours debe ser > 0.")
        return self.history_until(t).iloc[-n_hours * int(HOUR / self._step) :]

    @property
    def earliest_timestamp(self) -> pd.Timestamp:
        """Primer instante disponible (no revela precios)."""
        return self._index[0]

    def __repr__(self) -> str:
        return f"CausalPriceView(name={self._name!r}, freq={self._freq!r}, start={self._index[0]})"
