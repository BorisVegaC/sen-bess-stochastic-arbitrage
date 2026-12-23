"""Ingesta y limpieza temporal de series de CMg del CEN (TSV, tablas y API v4).

Dos convenciones horarias distintas
-----------------------------------
* **API v4** (``api_records_to_canonical_df``): ``hra`` = 0..23 y ``min`` =
  0/15/30/45 son el **inicio** del intervalo, en reloj de pared local.
  ``fecha_hora`` viene truncada a la hora (``HH:00``) en los 4 cuartos;
  ``fecha_minuto`` es el campo que incluye los minutos.
  Al inicio del DST la API rellena la hora inexistente con filas fantasma en
  cero: se descartan solo si ``cmg_usd_mwh_`` y ``cmg_clp_kwh_`` son
  exactamente 0; cualquier otro valor aborta la conversión.
  Un hueco se mide como tramo UTC contiguo y se imputa con la última fila
  observada (USD y CLP juntos). Si no la hay, o si el tramo supera el máximo
  permitido, la conversión aborta: nunca se imputa hacia atrás.
* **TSV del portal** (``load_cen_tsv``): ``hora`` = 1..25, **fin** de intervalo.

Convención del TSV
------------------
La columna ``hora`` del portal CEN se interpreta como **hora de fin de
intervalo**: ``hora=1`` es el intervalo local ``[00:00, 01:00)``. Cada par
(fecha local, hora) se mapea a un instante UTC único:

* **Día completo** (horas exactamente ``1..N``, con ``N`` = 23, 24 o 25 según
  el calendario de ``America/Santiago``): ``utc = inicio_local_del_día +
  (hora-1) h``. Así ``hora=25`` es la segunda pasada de la hora repetida en
  otoño, y en primavera el día solo tiene ``hora=1..23``.
* **Otro formato** (día parcial, o la hora repetida escrita con ``hora=24``
  dos veces): se usa el reloj de pared local ``(hora-1):00``; la hora
  ambigua exige sus dos apariciones y se asignan por orden de aparición
  (primera = primera pasada). Un reloj de pared inexistente o ambiguo sin
  resolución lanza ``ValueError``; nunca se decide en silencio.

Imputación y causalidad
-----------------------
``clean_and_reindex_utc`` usa ``ffill`` por defecto (solo información
pasada). ``method="linear"`` usa el valor posterior al hueco y por lo tanto
**introduce look-ahead**: solo para análisis exploratorio, nunca para
forecasting ni backtest.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Final, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from data.atomic_io import Writer, write_files_atomically
from data.schema import (
    CLP_COLUMN,
    CMG_COLUMN,
    HOUR,
    INDEX_NAME,
    TZ_LOCAL,
    VERSION_COLUMN,
    Freq,
    SchemaValidationError,
    assemble_canonical_df,
    compute_dst_repeated_flag,
    dst_transition_days,
    local_day_hours,
    local_day_start_utc,
    normalize_status,
    validate_canonical_df,
    validate_index_utc,
)

_LOG = logging.getLogger(__name__)

PathLike = Union[str, Path]
LocalDay = Union[dt.date, pd.Timestamp]
DuplicatePolicy = Literal["raise", "first", "last", "mean"]
ImputeMethod = Literal["ffill", "linear"]
LargeGapPolicy = Literal["raise", "report"]

_COLUMN_ALIASES: Dict[str, Tuple[str, ...]] = {
    "date": ("fecha", "date", "dia", "fecha_local"),
    "hour": ("hora", "hour", "hr", "hora_local"),
    "cmg": (
        "cmg_usd_mwh",
        "cmg",
        "cmg_usd",
        "cmg_real",
        "costo_marginal",
        "costo_marginal_usd_mwh",
    ),
    "status": ("estado", "status", "sigla", "sigla_estado", "tipo", "cmg_status"),
    "node": ("barra", "nodo", "node", "nombre_barra"),
}
_EMPTY_TOKENS = frozenset({"", "nan", "na", "null", "none", "-"})

DstMissingPolicy = Literal["raise", "ffill"]
QUARTER: Final[pd.Timedelta] = pd.Timedelta(minutes=15)
IMPUTED_VERSION: Final[str] = "IMPUTED"
MIXED_VERSION: Final[str] = "MIXED"
API_REQUIRED_KEYS: Final[Tuple[str, ...]] = ("barra_transf", "fecha", "hra", "min", "cmg_usd_mwh_")
API_VERSION_TO_STATUS: Final[Dict[str, str]] = {"REAL-DEF": "R", "REAL-PRE": "P", "EN LINEA": "E"}


class DataGapError(ValueError):
    """Hay intervalos faltantes que la política vigente no permite imputar.

    Attributes:
        audit: Auditoría completa de la conversión.
    """

    def __init__(self, message: str, audit: Dict[str, Any]) -> None:
        super().__init__(message)
        self.audit: Dict[str, Any] = audit


# ---------------------------------------------------------------------------
# Utilidades de parsing
# ---------------------------------------------------------------------------
def _norm_name(name: object) -> str:
    """Normaliza un encabezado: sin tildes, minúsculas, ``[a-z0-9_]``."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _pick_column(
    columns: Sequence[str], explicit: Optional[str], key: str, required: bool
) -> Optional[str]:
    """Resuelve el nombre real de una columna (explícito o por alias)."""
    by_norm = {_norm_name(c): c for c in columns}
    if explicit is not None:
        if explicit in columns:
            return explicit
        if _norm_name(explicit) in by_norm:
            return by_norm[_norm_name(explicit)]
        raise ValueError(f"Columna '{explicit}' no existe; columnas: {list(columns)}.")
    for alias in _COLUMN_ALIASES[key]:
        if alias in by_norm:
            return by_norm[alias]
    if required:
        raise ValueError(
            f"No se identificó la columna '{key}'; columnas: {list(columns)}. "
            "Indíquela explícitamente."
        )
    return None


def _parse_number(token: object, decimal: Optional[str]) -> float:
    """Convierte un token numérico con coma o punto decimal (NaN si vacío/inválido)."""
    text = str(token).strip().replace(" ", "").replace("\u00a0", "")
    if text.lower() in _EMPTY_TOKENS:
        return float("nan")
    if decimal is None:
        if "," in text and "." in text:
            dec = "," if text.rfind(",") > text.rfind(".") else "."
        elif "," in text:
            dec = ","
        else:
            dec = "."
    else:
        dec = decimal
    thousands = "." if dec == "," else ","
    try:
        return float(text.replace(thousands, "").replace(dec, "."))
    except ValueError:
        return float("nan")


def _to_float_array(series: pd.Series, decimal: Optional[str], what: str) -> np.ndarray:
    """Convierte una columna a float64; los tokens no vacíos inválidos son error."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=np.float64)
    parsed = np.array([_parse_number(v, decimal) for v in series], dtype=np.float64)
    empty = np.array([str(v).strip().lower() in _EMPTY_TOKENS for v in series])
    bad = np.isnan(parsed) & ~empty
    if bad.any():
        samples = list(series[bad].astype(str).head(3))
        raise ValueError(f"{int(bad.sum())} valores no numéricos en '{what}', p.ej. {samples}.")
    return parsed


def _parse_dates(series: pd.Series, date_format: Optional[str], dayfirst: bool) -> pd.DatetimeIndex:
    """Parsea fechas locales (naive) a medianoche."""
    text = series.astype(str).str.strip()
    fmt = date_format
    if fmt is None and bool(text.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()):
        fmt = "%Y-%m-%d"
    parsed = pd.to_datetime(text, format=fmt, dayfirst=(dayfirst if fmt is None else False), errors="coerce")
    if parsed.isna().any():
        raise ValueError(
            f"{int(parsed.isna().sum())} fechas no interpretables, p.ej. {list(text[parsed.isna()].head(3))}."
        )
    return pd.DatetimeIndex(parsed).normalize()


def _parse_hours(series: pd.Series) -> np.ndarray:
    """Parsea la hora CEN (entero 1..25)."""
    numeric = pd.to_numeric(series.astype(str).str.strip(), errors="coerce")
    if numeric.isna().any() or (numeric % 1 != 0).any():
        raise ValueError(f"Columna de hora con valores no enteros: {list(series[numeric.isna()].head(3))}.")
    hours = numeric.to_numpy(dtype=np.int64)
    if hours.min() < 1 or hours.max() > 25:
        raise ValueError(f"Horas fuera del rango 1..25 (min={hours.min()}, max={hours.max()}).")
    return hours


# ---------------------------------------------------------------------------
# Mapeo (fecha local, hora) -> UTC
# ---------------------------------------------------------------------------
def _wall_clock_to_utc(day: pd.Timestamp, hours: np.ndarray) -> pd.DatetimeIndex:
    """Mapea ``hora`` a reloj de pared local ``(hora-1):00`` y resuelve la ambigüedad."""
    walls = pd.DatetimeIndex(day + pd.to_timedelta(hours - 1, unit="h"))
    nonexistent = walls.tz_localize(TZ_LOCAL, ambiguous=True, nonexistent="NaT").isna()
    if nonexistent.any():
        raise ValueError(
            f"Hora local inexistente (cambio a DST) el {day.date()}: hora(s) "
            f"{sorted(set(hours[nonexistent].tolist()))}. Revise el formato del archivo."
        )
    ambiguous = walls.tz_localize(TZ_LOCAL, ambiguous="NaT", nonexistent="NaT").isna()
    first_pass = np.ones(len(walls), dtype=bool)
    if ambiguous.any():
        counts = pd.Series(walls[ambiguous]).value_counts()
        if (counts != 2).any():
            raise ValueError(
                f"Hora local ambigua el {day.date()} sin sus dos pasadas completas; "
                "no se puede decidir cuál es cuál."
            )
        seen: Dict[pd.Timestamp, int] = {}
        for i in np.flatnonzero(ambiguous):
            seen[walls[i]] = seen.get(walls[i], 0) + 1
            first_pass[i] = seen[walls[i]] == 1
    return walls.tz_localize(TZ_LOCAL, ambiguous=first_pass, nonexistent="raise").tz_convert("UTC")


def map_local_hours_to_utc(dates: pd.DatetimeIndex, hours: np.ndarray) -> pd.DatetimeIndex:
    """Mapea pares (fecha local, hora CEN 1..25) a instantes UTC.

    Ver convención en el docstring del módulo. Preserva el orden de entrada.

    Args:
        dates: Fechas locales naive normalizadas (una por fila).
        hours: Horas CEN enteras (una por fila).

    Returns:
        ``DatetimeIndex`` UTC alineado con las filas de entrada.

    Raises:
        ValueError: Si un día no puede mapearse sin ambigüedad.
    """
    n = len(hours)
    out = np.empty(n, dtype="datetime64[ns]")
    groups = pd.Series(np.arange(n)).groupby(np.asarray(dates.values), sort=False).indices
    for day64, pos in groups.items():
        day = pd.Timestamp(day64)
        start = local_day_start_utc(day)
        n_day = local_day_hours(day)
        day_hours = hours[pos]
        if np.array_equal(np.sort(day_hours), np.arange(1, n_day + 1)):
            utc = pd.DatetimeIndex(start + pd.to_timedelta(day_hours - 1, unit="h"))
        else:
            utc = _wall_clock_to_utc(day, day_hours)
        out[pos] = utc.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")
    return pd.DatetimeIndex(out).tz_localize("UTC")


# ---------------------------------------------------------------------------
# Huecos y duplicados
# ---------------------------------------------------------------------------
def find_gaps(index_utc: pd.DatetimeIndex) -> List[Dict[str, Any]]:
    """Detecta huecos horarios en un índice UTC estrictamente creciente.

    Returns:
        Lista de dicts ``{"start", "end", "n_hours"}`` con la primera y
        última hora faltantes de cada hueco.
    """
    if len(index_utc) < 2:
        return []
    steps = np.asarray((index_utc[1:] - index_utc[:-1]) / HOUR, dtype=np.float64)
    if (steps <= 0).any() or not np.allclose(steps, np.round(steps)):
        raise ValueError("El índice debe ser estrictamente creciente en pasos enteros de hora.")
    gaps: List[Dict[str, Any]] = []
    for i in np.flatnonzero(steps > 1):
        gaps.append(
            {
                "start": index_utc[i] + HOUR,
                "end": index_utc[i + 1] - HOUR,
                "n_hours": int(round(steps[i])) - 1,
            }
        )
    return gaps


def _finalize_series(
    index_utc: pd.DatetimeIndex,
    cmg: np.ndarray,
    status: Union[str, Sequence[object], np.ndarray],
    node_name: str,
    on_duplicates: DuplicatePolicy,
) -> pd.DataFrame:
    """Elimina NaN, resuelve duplicados, ordena y ensambla el DataFrame canónico."""
    status_arr = normalize_status([status] * len(cmg) if isinstance(status, str) else status)
    tmp = pd.DataFrame({"cmg": cmg, "status": status_arr}, index=index_utc)
    n_nan = int(tmp["cmg"].isna().sum())
    if n_nan:
        _LOG.warning("%d filas con CMg vacío descartadas (quedan como huecos).", n_nan)
        tmp = tmp[tmp["cmg"].notna()]
    if tmp.empty:
        raise ValueError("El archivo no contiene observaciones de CMg válidas.")
    dup = tmp.index.duplicated(keep=False)
    if dup.any():
        if on_duplicates == "raise":
            stamps = list(tmp.index[dup].unique()[:3])
            raise ValueError(
                f"{int(tmp.index.duplicated().sum())} timestamps UTC duplicados, p.ej. {stamps}. "
                "Use on_duplicates='first'|'last'|'mean' para resolverlos explícitamente."
            )
        if on_duplicates == "mean":
            tmp = tmp.groupby(level=0, sort=False).agg({"cmg": "mean", "status": "first"})
        else:
            tmp = tmp[~tmp.index.duplicated(keep=on_duplicates)]
    tmp = tmp.sort_index()
    gaps = find_gaps(tmp.index)
    if gaps:
        _LOG.warning(
            "Detectados %d huecos (%d horas faltantes); use clean_and_reindex_utc.",
            len(gaps),
            sum(g["n_hours"] for g in gaps),
        )
    return assemble_canonical_df(tmp.index, node_name, tmp["cmg"].to_numpy(), tmp["status"].to_numpy(), False)


# ---------------------------------------------------------------------------
# Cargadores
# ---------------------------------------------------------------------------
def load_cen_tsv(
    filepath: PathLike,
    node_name: str,
    *,
    sep: str = "\t",
    decimal: Optional[str] = None,
    encoding: str = "utf-8-sig",
    date_col: Optional[str] = None,
    hour_col: Optional[str] = None,
    cmg_col: Optional[str] = None,
    status_col: Optional[str] = None,
    node_col: Optional[str] = None,
    date_format: Optional[str] = None,
    dayfirst: bool = True,
    filter_node: bool = True,
    on_duplicates: DuplicatePolicy = "raise",
) -> pd.DataFrame:
    """Carga un TSV del portal de Costos Marginales del CEN.

    Detecta columnas por alias (``fecha``, ``hora``, ``cmg``/``cmg_usd_mwh``,
    ``estado``, ``barra``), acepta coma o punto decimal (autodetectado o
    explícito), horas 1..24/25 y siglas E/P/R. Si el archivo trae varias
    barras se filtra por ``node_name`` (sin distinguir mayúsculas).

    Args:
        filepath: Ruta del archivo.
        node_name: Nodo/barra a cargar (también etiqueta la columna ``node``).
        sep: Separador de columnas.
        decimal: ``","`` o ``"."``; ``None`` autodetecta por valor.
        encoding: Codificación del archivo.
        date_col, hour_col, cmg_col, status_col, node_col: Nombres explícitos.
        date_format: Formato ``strptime`` de la fecha (autodetecta ISO).
        dayfirst: Interpretar fechas ambiguas como día/mes.
        filter_node: Filtrar por ``node_name`` si existe columna de barra.
        on_duplicates: ``raise`` (defecto), ``first``, ``last`` o ``mean``.

    Returns:
        DataFrame canónico (índice UTC creciente y único; puede tener huecos).

    Raises:
        ValueError: Formato no interpretable, ambigüedad horaria o duplicados.
    """
    raw = pd.read_csv(
        filepath, sep=sep, dtype=str, encoding=encoding, skipinitialspace=True, keep_default_na=False
    )
    if raw.empty:
        raise ValueError(f"{filepath}: archivo sin filas.")
    cols = list(raw.columns)
    c_date = _pick_column(cols, date_col, "date", True)
    c_hour = _pick_column(cols, hour_col, "hour", True)
    c_cmg = _pick_column(cols, cmg_col, "cmg", True)
    c_status = _pick_column(cols, status_col, "status", False)
    c_node = _pick_column(cols, node_col, "node", False)
    assert c_date and c_hour and c_cmg  # garantizado por required=True

    if c_node is not None and filter_node:
        keep = raw[c_node].map(lambda v: str(v).strip().casefold()) == str(node_name).strip().casefold()
        if not keep.any():
            available = sorted(raw[c_node].astype(str).str.strip().unique())[:10]
            raise ValueError(f"Nodo '{node_name}' no encontrado; disponibles: {available}.")
        raw = raw[keep].reset_index(drop=True)

    dates = _parse_dates(raw[c_date], date_format, dayfirst)
    hours = _parse_hours(raw[c_hour])
    cmg = _to_float_array(raw[c_cmg], decimal, c_cmg)
    status: Union[str, np.ndarray] = "UNKNOWN" if c_status is None else raw[c_status].to_numpy()
    index_utc = map_local_hours_to_utc(dates, hours)
    return _finalize_series(index_utc, cmg, status, node_name, on_duplicates)


def load_generic_tabular(
    filepath: PathLike,
    timestamp_col: str,
    cmg_col: str,
    node_name: str,
    tz: str = TZ_LOCAL,
    cmg_status: str = "UNKNOWN",
    sheet_name: Union[int, str] = 0,
    *,
    sep: Optional[str] = None,
    decimal: Optional[str] = None,
    dayfirst: bool = False,
    on_duplicates: DuplicatePolicy = "raise",
) -> pd.DataFrame:
    """Carga un CSV/Excel propio con una columna de timestamp y otra de CMg.

    Timestamps naive se interpretan en ``tz``; la hora repetida de otoño se
    infiere por orden cronológico del archivo (``ambiguous='infer'``) y una
    hora inexistente es error. Timestamps tz-aware se convierten a UTC.

    Args:
        filepath: ``.csv``/``.tsv``/``.txt``/``.xlsx``/``.xlsm``/``.xls``.
        timestamp_col: Columna de fecha-hora.
        cmg_col: Columna de CMg [USD/MWh].
        node_name: Etiqueta del nodo.
        tz: Zona horaria de timestamps naive.
        cmg_status: Sigla aplicada a todas las filas.
        sheet_name: Hoja (solo Excel).
        sep: Separador (CSV); ``None`` lo detecta (``.tsv`` -> tab).
        decimal: ``","``/``"."``/``None`` (autodetecta).
        dayfirst: Fechas ambiguas como día/mes.
        on_duplicates: ``raise`` (defecto), ``first``, ``last`` o ``mean``.

    Returns:
        DataFrame canónico (puede tener huecos; se registran en el log).

    Raises:
        ValueError: Formato no soportado, timestamps inválidos o duplicados.
    """
    path = Path(filepath)
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        raw = pd.read_excel(
            path, sheet_name=sheet_name, engine=None if suffix == ".xls" else "openpyxl"
        )
    elif suffix in (".csv", ".tsv", ".txt"):
        if sep is None and suffix == ".tsv":
            sep = "\t"
        raw = pd.read_csv(path, sep=sep, engine="python" if sep is None else "c", encoding="utf-8-sig")
    else:
        raise ValueError(f"Extensión no soportada: '{suffix}'.")
    for col in (timestamp_col, cmg_col):
        if col not in raw.columns:
            raise ValueError(f"Columna '{col}' no existe; columnas: {list(raw.columns)}.")

    try:
        stamps = pd.DatetimeIndex(pd.to_datetime(raw[timestamp_col], dayfirst=dayfirst))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Timestamps no interpretables en '{timestamp_col}': {exc}") from exc
    if stamps.isna().any():
        raise ValueError(f"'{timestamp_col}' contiene {int(stamps.isna().sum())} valores vacíos.")
    if stamps.tz is None:
        try:
            stamps = stamps.tz_localize(tz, ambiguous="infer", nonexistent="raise")
        except Exception as exc:  # pandas lanza tipos distintos según la versión
            raise ValueError(
                f"No se pudo localizar en {tz} (hora inexistente o ambigua sin resolver): {exc}"
            ) from exc
    index_utc = stamps.tz_convert("UTC")
    cmg = _to_float_array(raw[cmg_col], decimal, cmg_col)
    return _finalize_series(index_utc, cmg, cmg_status, node_name, on_duplicates)


# ---------------------------------------------------------------------------
# Limpieza y reindexado
# ---------------------------------------------------------------------------
def clean_and_reindex_utc(
    df: pd.DataFrame,
    max_gap_impute_hours: int = 3,
    *,
    method: ImputeMethod = "ffill",
    on_large_gap: LargeGapPolicy = "raise",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Reindexa a grilla horaria UTC continua e imputa solo huecos cortos.

    Los huecos de ``<= max_gap_impute_hours`` horas se imputan y marcan con
    ``is_imputed=True`` (estado ``UNKNOWN``). Huecos mayores nunca se
    inventan: con ``on_large_gap="raise"`` lanza ``ValueError``; con
    ``"report"`` quedan como NaN (el resultado deja de ser canónico y
    ``validate_canonical_df`` lo rechazará) y se listan en la auditoría.

    ``method="ffill"`` es causal; ``"linear"`` usa el valor posterior al
    hueco (look-ahead): solo para análisis exploratorio.

    Args:
        df: Serie con índice UTC creciente y único (puede tener huecos).
        max_gap_impute_hours: Máximo de horas consecutivas imputables.
        method: ``ffill`` (defecto) o ``linear``.
        on_large_gap: ``raise`` (defecto) o ``report``.

    Returns:
        Tupla ``(df_continuo, auditoría)``.

    Raises:
        ValueError: Parámetros inválidos, varios nodos o huecos grandes.
    """
    if max_gap_impute_hours < 0:
        raise ValueError("max_gap_impute_hours debe ser >= 0.")
    if method not in ("ffill", "linear"):
        raise ValueError("method debe ser 'ffill' o 'linear'.")
    if on_large_gap not in ("raise", "report"):
        raise ValueError("on_large_gap debe ser 'raise' o 'report'.")
    validate_index_utc(df.index, require_continuous=False)
    for col in ("node", CMG_COLUMN):
        if col not in df.columns:
            raise SchemaValidationError(f"Falta la columna '{col}'.")

    n_input = len(df)
    work = df[df[CMG_COLUMN].notna()]
    n_nan_dropped = n_input - len(work)
    if work.empty:
        raise ValueError("No hay observaciones válidas de CMg.")
    nodes = work["node"].unique()
    if len(nodes) != 1:
        raise ValueError(f"Se esperaba un único nodo, hay {len(nodes)}: {list(nodes)[:5]}.")

    grid = pd.date_range(work.index[0], work.index[-1], freq="h", name=INDEX_NAME)
    values = work[CMG_COLUMN].reindex(grid).to_numpy(dtype=np.float64).copy()
    status_src = work["cmg_status"] if "cmg_status" in work.columns else pd.Series("UNKNOWN", index=work.index)
    status = status_src.reindex(grid).fillna("UNKNOWN").to_numpy(dtype=object).copy()
    imputed_src = work["is_imputed"] if "is_imputed" in work.columns else pd.Series(False, index=work.index)
    imputed = imputed_src.reindex(grid).fillna(False).to_numpy(dtype=bool).copy()

    gaps = find_gaps(work.index)
    large = [g for g in gaps if g["n_hours"] > max_gap_impute_hours]
    if large and on_large_gap == "raise":
        shown = [(str(g["start"]), g["n_hours"]) for g in large[:3]]
        raise ValueError(
            f"{len(large)} huecos > {max_gap_impute_hours} h (inicio, horas): {shown}. "
            "No se imputan; use on_large_gap='report' para auditarlos."
        )

    audit_gaps: List[Dict[str, Any]] = []
    n_imputed = 0
    for gap in gaps:
        n = gap["n_hours"]
        i0 = int(grid.get_loc(gap["start"]))
        i1 = i0 + n - 1
        fill = n <= max_gap_impute_hours
        if fill:
            left = values[i0 - 1]
            if method == "ffill":
                values[i0 : i1 + 1] = left
            else:
                values[i0 : i1 + 1] = np.linspace(left, values[i1 + 1], n + 2)[1:-1]
            imputed[i0 : i1 + 1] = True
            status[i0 : i1 + 1] = "UNKNOWN"
            n_imputed += n
        audit_gaps.append(
            {"start": gap["start"].isoformat(), "end": gap["end"].isoformat(), "n_hours": n, "imputed": fill}
        )

    out = assemble_canonical_df(grid, str(nodes[0]), values, status, imputed)
    audit: Dict[str, Any] = {
        "n_input_rows": n_input,
        "n_nan_dropped": n_nan_dropped,
        "n_grid_hours": len(grid),
        "n_missing_hours": int(sum(g["n_hours"] for g in gaps)),
        "n_imputed_hours": n_imputed,
        "n_gaps": len(gaps),
        "n_large_gaps": len(large),
        "max_gap_impute_hours": max_gap_impute_hours,
        "imputation_method": method,
        "gaps": audit_gaps,
    }
    return out, audit


# ---------------------------------------------------------------------------
# API v4 (15 min)
# ---------------------------------------------------------------------------
def _check_stamp(raw: pd.DataFrame, column: str, expected: pd.Series, source: str) -> None:
    """Exige que ``column`` (``YYYY-MM-DD HH:MM``), si trae valor, coincida con ``expected``."""
    if column not in raw.columns:
        return
    stamped = pd.to_datetime(raw[column], format="%Y-%m-%d %H:%M", errors="coerce")
    clash = raw[column].notna() & (stamped != expected)
    if clash.any():
        raise ValueError(
            f"{int(clash.sum())} registros con '{column}' distinta de {source}, "
            f"p.ej. {raw[column][clash].iloc[0]!r}."
        )


def _api_frame(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Valida los campos de la API y devuelve ``wall, node, cmg, clp, version``."""
    if not records:
        raise ValueError("No hay registros de la API que convertir.")
    raw = pd.DataFrame.from_records(list(records))
    missing = [k for k in API_REQUIRED_KEYS if k not in raw.columns]
    if missing:
        raise ValueError(f"Faltan llaves en los registros de la API: {missing}.")
    if raw["barra_transf"].isna().any():
        raise ValueError("Hay registros con 'barra_transf' nulo.")
    try:
        day = pd.to_datetime(raw["fecha"], format="%Y-%m-%d")
        hour = pd.to_numeric(raw["hra"]).astype("float64")
        minute = pd.to_numeric(raw["min"]).astype("float64")
        cmg = pd.to_numeric(raw["cmg_usd_mwh_"]).astype("float64")
        clp = (
            pd.to_numeric(raw["cmg_clp_kwh_"]).astype("float64")
            if "cmg_clp_kwh_" in raw.columns
            else pd.Series(np.nan, index=raw.index)
        )
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Registros de la API con formato inválido: {exc}") from exc
    if day.isna().any() or not hour.isin(range(24)).all() or not minute.isin((0, 15, 30, 45)).all():
        raise ValueError("Se esperaba 'fecha' no nula, 'hra' en 0..23 y 'min' en {0, 15, 30, 45}.")
    hour_start = day + pd.to_timedelta(hour, unit="h")
    wall = hour_start + pd.to_timedelta(minute, unit="min")
    _check_stamp(raw, "fecha_hora", hour_start, "fecha/hra")
    _check_stamp(raw, "fecha_minuto", wall, "fecha/hra/min")
    version = raw["version"] if "version" in raw.columns else pd.Series("UNKNOWN", index=raw.index)
    return pd.DataFrame(
        {
            "wall": wall,
            "node": raw["barra_transf"].astype(str),
            "cmg": cmg,
            "clp": clp,
            "version": version.fillna("UNKNOWN").astype(str).str.strip(),
        }
    )


def _is_exact_zero(value: object) -> bool:
    """``True`` solo si el valor está presente y es exactamente cero."""
    try:
        return value is not None and float(str(value)) == 0.0
    except ValueError:
        return False


def _is_phantom_record(record: Mapping[str, Any]) -> bool:
    """Fila fantasma: hora local inexistente con USD y CLP exactamente en cero."""
    if not (_is_exact_zero(record.get("cmg_usd_mwh_")) and _is_exact_zero(record.get("cmg_clp_kwh_"))):
        return False
    wall = pd.Timestamp(str(record["fecha"])) + pd.Timedelta(
        hours=int(record["hra"]), minutes=int(record.get("min", 0))
    )
    return bool(pd.isna(wall.tz_localize(TZ_LOCAL, ambiguous=True, nonexistent="NaT")))


def audit_dst_rows(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Cuenta las filas crudas de la API en cada día de cambio de hora presente.

    No interpreta ni corrige nada, por lo que sirve como evidencia aunque la
    conversión posterior falle.

    Returns:
        Un dict por día con filas esperadas, recibidas, conteo por ``hra`` y
        filas fantasma descartables (``phantom_rows_dropped``).
    """
    counts: Dict[str, Dict[int, int]] = {}
    for record in records:
        hours = counts.setdefault(str(record["fecha"]), {})
        hour = int(record["hra"])
        hours[hour] = hours.get(hour, 0) + 1
    if not counts:
        return []
    transitions = dst_transition_days(pd.Timestamp(min(counts)), pd.Timestamp(max(counts)))
    phantoms = {day.isoformat(): 0 for day, n_hours in transitions.items() if n_hours == 23}
    for record in records:
        key = str(record["fecha"])
        if key in phantoms and _is_phantom_record(record):
            phantoms[key] += 1
    out: List[Dict[str, Any]] = []
    for day, n_hours in transitions.items():
        by_hour = counts.get(day.isoformat(), {})
        n_rows = sum(by_hour.values())
        out.append(
            {
                "date": day.isoformat(),
                "transition": "otoño (25 h)" if n_hours == 25 else "primavera (23 h)",
                "expected_rows": 4 * n_hours,
                "api_rows": n_rows,
                "difference": n_rows - 4 * n_hours,
                "rows_hra_0": by_hour.get(0, 0),
                "rows_hra_23": by_hour.get(23, 0),
                "phantom_rows_dropped": phantoms.get(day.isoformat(), 0),
            }
        )
    return out


def _drop_exact_duplicates(frame: pd.DataFrame, ambiguous: np.ndarray) -> pd.DataFrame:
    """Elimina repeticiones idénticas fuera de la hora ambigua; si difieren, error."""
    repeated = frame["wall"].duplicated(keep=False).to_numpy() & ~ambiguous
    if not repeated.any():
        return frame
    rows = frame[repeated]
    if rows.drop_duplicates().shape[0] != rows["wall"].nunique():
        raise ValueError(
            "Registros contradictorios para el mismo intervalo, "
            f"p.ej. {rows['wall'].iloc[0]} (valores o versiones distintas)."
        )
    keep = ~(repeated & frame["wall"].duplicated(keep="first").to_numpy())
    return frame[keep]


def _resolve_passes(frame: pd.DataFrame, ambiguous: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Asigna primera/segunda pasada en la hora repetida, por orden de aparición.

    Returns:
        Máscara "primera pasada" por fila y un resumen por día ambiguo.
    """
    first_pass = np.ones(len(frame), dtype=bool)
    summary: List[Dict[str, Any]] = []
    if not ambiguous.any():
        return first_pass, summary
    amb = frame[ambiguous]
    occurrence = amb.groupby("wall").cumcount().to_numpy()
    first_pass[ambiguous] = occurrence == 0
    for day, group in amb.groupby(amb["wall"].dt.normalize()):
        counts = group["wall"].value_counts()
        if len(counts) != 4 or counts.nunique() != 1 or counts.iloc[0] > 2:
            raise ValueError(
                f"Hora repetida incompleta el {day.date()}: {len(group)} registros "
                "(se esperaban 8, o 4 si la API omite una pasada); no se puede asignar."
            )
        both = int(counts.iloc[0]) == 2
        identical = bool(group.groupby("wall")["cmg"].nunique(dropna=False).eq(1).all())
        summary.append(
            {
                "date": str(day.date()),
                "resolution": "both_passes" if both else "single_pass_assumed_first",
                "passes_identical": identical if both else None,
            }
        )
    return first_pass, summary


def _mask_runs(mask: np.ndarray, index: pd.DatetimeIndex) -> List[Tuple[int, int, Dict[str, Any]]]:
    """Tramos contiguos ``True`` como ``(inicio, fin_exclusivo, descripción)``."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], mask, [False])).astype(np.int8)))
    return [
        (
            int(i),
            int(j),
            {
                "start": index[i].isoformat(),
                "end": index[j - 1].isoformat(),
                "n_intervals": int(j - i),
                "n_hours": float((j - i) * QUARTER / HOUR),
                "imputed": False,
            },
        )
        for i, j in zip(edges[::2], edges[1::2])
    ]


def _coverage_grid(
    index: pd.DatetimeIndex,
    passes: Sequence[Mapping[str, Any]],
    expected_start: Optional[LocalDay],
    expected_end: Optional[LocalDay],
) -> pd.DatetimeIndex:
    """Grilla UTC de 15 min que la serie debe cubrir.

    Con fechas esperadas abarca esos días locales completos. Sin inicio, parte
    al comienzo del primer día con registros (la API se consulta por días
    enteros). Sin término, llega al último registro, aunque su precio sea nulo.

    Raises:
        ValueError: Rango invertido o registros fuera de él.
    """
    first_day = index[0].tz_convert(TZ_LOCAL).date() if expected_start is None else expected_start
    first = local_day_start_utc(first_day)
    if expected_end is None:
        last = index[-1]
        for info in passes:
            if info["resolution"] != "both_passes":  # la hora omitida debe quedar en la grilla
                next_day = pd.Timestamp(info["date"]) + pd.Timedelta(days=1)
                last = max(last, local_day_start_utc(next_day) - QUARTER)
    else:
        last = local_day_start_utc(pd.Timestamp(expected_end) + pd.Timedelta(days=1)) - QUARTER
    if first > last:
        raise ValueError(f"Rango esperado vacío: {first} a {last} (UTC).")
    outside = index[(index < first) | (index > last)]
    if len(outside):
        raise ValueError(
            f"{len(outside)} registros fuera del rango esperado ({first} a {last} UTC), p.ej. {outside[0]}."
        )
    return pd.date_range(first, last, freq="15min", name=INDEX_NAME)


def api_records_to_canonical_df(
    records: Sequence[Mapping[str, Any]],
    node: Optional[str] = None,
    *,
    dst_missing_policy: DstMissingPolicy = "raise",
    max_gap_impute_hours: float = 0.0,
    expected_start: Optional[LocalDay] = None,
    expected_end: Optional[LocalDay] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Convierte registros JSON de la API v4 al esquema canónico de 15 min.

    Hora repetida de otoño: con 8 registros, la primera aparición de cada
    minuto es la primera pasada. La API v4 entrega solo 4 (verificado con el
    4-abr-2026: 96 filas de 100) sin indicar cuál pasada; se **supone** que la
    recibida es la primera y la segunda queda como hueco DST, sujeto a
    ``dst_missing_policy``.

    Otros huecos solo se imputan si duran ``<= max_gap_impute_hours`` (0 =
    nunca). Cuenta el tramo contiguo completo, incluidos los cuartos de la hora
    repetida que toque. Toda imputación es ffill (causal), copia USD y CLP de la
    última fila observada, marca ``is_imputed`` y usa ``version="IMPUTED"``. Un
    hueco al inicio no tiene de dónde imputarse y siempre aborta.

    Inicio de DST: las filas en la hora local inexistente con USD y CLP
    exactamente en cero se descartan (``n_phantom_dropped``).

    Args:
        records: Registros de ``/costo-marginal-{real,online}/v4``.
        node: ``barra_transf`` esperada; ``None`` exige que sea única.
        dst_missing_policy: ``raise`` (defecto) o ``ffill``.
        max_gap_impute_hours: Máximo hueco no DST imputable [h].
        expected_start: Primer día local que debe quedar cubierto completo;
            ``None`` = el primer día con registros.
        expected_end: Último día local (inclusive); ``None`` = hasta el último
            registro.

    Returns:
        Tupla ``(df_15min, auditoría)``.

    Raises:
        DataGapError: Huecos no imputables (lleva ``audit``).
        ValueError: Registros inválidos, contradictorios, fuera del rango
            esperado o en horas inexistentes.
    """
    if dst_missing_policy not in ("raise", "ffill"):
        raise ValueError("dst_missing_policy debe ser 'raise' o 'ffill'.")
    if not (math.isfinite(max_gap_impute_hours) and max_gap_impute_hours >= 0.0):
        raise ValueError("max_gap_impute_hours debe ser finito y >= 0.")
    frame = _api_frame(records)
    nodes = sorted(frame["node"].unique())
    if len(nodes) != 1 or (node is not None and nodes[0] != node):
        raise ValueError(f"Se esperaba una única barra ({node or 'cualquiera'}); hay {nodes[:5]}.")

    n_raw = len(frame)
    walls = pd.DatetimeIndex(frame["wall"])
    nonexistent = np.asarray(walls.tz_localize(TZ_LOCAL, ambiguous=True, nonexistent="NaT").isna())
    phantom = nonexistent & ((frame["cmg"] == 0.0) & (frame["clp"] == 0.0)).to_numpy()
    offending = frame[nonexistent & ~phantom]
    if not offending.empty:
        row = offending.iloc[0]
        raise ValueError(
            f"{len(offending)} registros en una hora local inexistente (inicio de DST) con precio "
            f"distinto de cero o ausente, p.ej. {row['wall']} (USD={row['cmg']}, CLP={row['clp']}); "
            "no se reasignan ni descartan."
        )
    n_phantom = int(phantom.sum())
    if n_phantom:
        _LOG.info("Descartadas %d filas fantasma (USD y CLP = 0) en hora inexistente.", n_phantom)
        frame = frame[~phantom].reset_index(drop=True)
        walls = pd.DatetimeIndex(frame["wall"])
    if frame.empty:
        raise ValueError("Ningún registro de la API trae CMg.")
    ambiguous = np.asarray(walls.tz_localize(TZ_LOCAL, ambiguous="NaT", nonexistent="NaT").isna())
    n_valid = len(frame)
    input_sorted = bool(walls.is_monotonic_increasing)
    frame["ambiguous"] = ambiguous
    frame = _drop_exact_duplicates(frame, ambiguous)
    ambiguous = frame.pop("ambiguous").to_numpy(dtype=bool)
    first_pass, passes = _resolve_passes(frame, ambiguous)
    if passes and not input_sorted:
        _LOG.warning("Registros fuera de orden cronológico: la asignación de pasadas DST es menos confiable.")

    utc = pd.DatetimeIndex(frame["wall"]).tz_localize(TZ_LOCAL, ambiguous=first_pass).tz_convert("UTC")
    received = frame.set_index(utc).sort_index()
    n_null = int(received["cmg"].isna().sum())
    if n_null == len(received):
        raise ValueError("Ningún registro de la API trae CMg.")

    grid = _coverage_grid(pd.DatetimeIndex(received.index), passes, expected_start, expected_end)
    full = received.reindex(grid)
    is_missing = full["cmg"].isna().to_numpy()
    repeated = compute_dst_repeated_flag(grid)
    runs = _mask_runs(is_missing, grid)
    dst_runs = _mask_runs(is_missing & repeated, grid)
    gap_runs = [run for run in runs if not repeated[run[0] : run[1]].all()]

    audit: Dict[str, Any] = {
        "node": nodes[0],
        "n_records": n_raw,
        "n_exact_duplicates_dropped": n_valid - len(frame),
        "n_phantom_dropped": n_phantom,
        "n_null_cmg": n_null,
        "input_sorted": input_sorted,
        "n_grid_intervals": len(grid),
        "n_missing_intervals": int(is_missing.sum()),
        "n_imputed_intervals": 0,
        "dst_missing_policy": dst_missing_policy,
        "max_gap_impute_hours": float(max_gap_impute_hours),
        "versions": {str(k): int(v) for k, v in full.loc[~is_missing, "version"].value_counts().items()},
        "coverage_start_utc": grid[0].isoformat(),
        "coverage_end_utc": grid[-1].isoformat(),
        "dst_days": audit_dst_rows(records),
        "dst_repeated_hour": passes,
        "dst_missing": [info for _, _, info in dst_runs],
        "gaps": [info for _, _, info in gap_runs],
    }
    if is_missing[0]:
        head = runs[0][2]
        raise DataGapError(
            f"Hueco al inicio de la serie: faltan {head['n_intervals']} cuartos ({head['n_hours']:g} h) desde "
            f"{grid[0].tz_convert(TZ_LOCAL):%Y-%m-%d %H:%M} (hora local) y no hay observación previa para ffill; "
            "imputar hacia atrás sería look-ahead.",
            audit,
        )
    blocked = [run for run in gap_runs if run[2]["n_hours"] > max_gap_impute_hours]
    if blocked:
        shown = [(info["start"], info["n_hours"]) for _, _, info in blocked[:5]]
        message = (
            f"{len(blocked)} hueco(s) fuera de DST superan max_gap={max_gap_impute_hours:g} h "
            f"(inicio UTC, horas contiguas): {shown}."
        )
        if blocked[-1][1] == len(grid):
            message += (
                " El último llega al final del rango: la última observación es "
                f"{grid[blocked[-1][0] - 1].tz_convert(TZ_LOCAL):%Y-%m-%d %H:%M} (hora local)."
            )
        raise DataGapError(message, audit)
    if dst_runs and dst_missing_policy == "raise":
        raise DataGapError(
            f"La API omite la hora repetida de otoño: {[i['start'] for _, _, i in dst_runs]} (UTC). "
            "Use dst_missing_policy='ffill' para imputarla de forma causal y marcada.",
            audit,
        )
    for _, _, info in (*dst_runs, *runs):
        info["imputed"] = True
    for _, _, info in runs:
        _LOG.warning("Hueco imputado (ffill): %s a %s UTC.", info["start"], info["end"])
    audit["n_imputed_intervals"] = int(is_missing.sum())

    version = full["version"].to_numpy(dtype=object).copy()
    version[is_missing] = IMPUTED_VERSION
    # Fila de origen de cada cuarto: la propia o, si falta, la última observada (siempre pasada).
    source = np.maximum.accumulate(np.where(is_missing, 0, np.arange(len(grid))))
    out = assemble_canonical_df(
        grid,
        nodes[0],
        full["cmg"].to_numpy()[source],
        [API_VERSION_TO_STATUS.get(str(v).upper(), "UNKNOWN") for v in version],
        is_missing,
        {CLP_COLUMN: full["clp"].to_numpy()[source], VERSION_COLUMN: version},
    )
    validate_canonical_df(out, expected_freq="15min")
    return out, audit


def resample_15min_to_hourly(
    df_15m: pd.DataFrame, *, incomplete_edges: Literal["raise", "drop"] = "raise"
) -> pd.DataFrame:
    """Promedia los 4 cuartos de cada hora, etiquetada por su inicio (UTC).

    ``is_imputed`` es ``True`` si algún cuarto fue imputado. ``cmg_status`` y
    ``version`` se conservan solo si los 4 coinciden (si no, ``UNKNOWN`` y
    ``MIXED``).

    Args:
        df_15m: DataFrame canónico de 15 min.
        incomplete_edges: Ante horas parciales al inicio o final: ``raise``
            (defecto) o ``drop``.

    Raises:
        SchemaValidationError: Si la entrada no es canónica de 15 min.
        ValueError: Si hay horas parciales y ``incomplete_edges="raise"``.
    """
    if incomplete_edges not in ("raise", "drop"):
        raise ValueError("incomplete_edges debe ser 'raise' o 'drop'.")
    validate_canonical_df(df_15m, expected_freq="15min")
    head = (4 - df_15m.index[0].minute // 15) % 4
    tail = (len(df_15m) - head) % 4
    if head or tail:
        if incomplete_edges == "raise":
            raise ValueError(f"Horas parciales: {head} cuartos al inicio y {tail} al final.")
        df_15m = df_15m.iloc[head : len(df_15m) - tail]
        if df_15m.empty:
            raise ValueError("No queda ninguna hora completa.")

    def quarters(column: str) -> np.ndarray:
        return df_15m[column].to_numpy().reshape(-1, 4)

    def common(column: str, mixed: str) -> np.ndarray:
        values = quarters(column).astype(object)
        return np.where((values == values[:, :1]).all(axis=1), values[:, 0], mixed)

    optional: Dict[str, np.ndarray] = {}
    if CLP_COLUMN in df_15m.columns:
        optional[CLP_COLUMN] = quarters(CLP_COLUMN).mean(axis=1)
    if VERSION_COLUMN in df_15m.columns:
        optional[VERSION_COLUMN] = common(VERSION_COLUMN, MIXED_VERSION)
    out = assemble_canonical_df(
        pd.DatetimeIndex(df_15m.index[::4], freq="h"),
        str(df_15m["node"].iloc[0]),
        quarters(CMG_COLUMN).mean(axis=1),
        common("cmg_status", "UNKNOWN"),
        quarters("is_imputed").any(axis=1),
        optional,
    )
    validate_canonical_df(out)
    return out


# ---------------------------------------------------------------------------
# Persistencia
# ---------------------------------------------------------------------------
def parquet_writer(df: pd.DataFrame, expected_freq: Freq = "1h") -> Writer:
    """Valida el esquema canónico y devuelve la función que escribe ``df`` en Parquet.

    Raises:
        SchemaValidationError: Si ``df`` no cumple el esquema.
    """
    validate_canonical_df(df, expected_freq=expected_freq)
    return lambda path: df.to_parquet(path, engine="pyarrow", index=True)


def save_processed_parquet(
    df: pd.DataFrame, output_path: PathLike, expected_freq: Freq = "1h"
) -> Path:
    """Valida el esquema canónico y guarda el DataFrame en Parquet de forma atómica.

    Raises:
        SchemaValidationError: Si ``df`` no cumple el esquema (no escribe).
        OSError: Falla de escritura; un archivo previo queda intacto.
    """
    path = Path(output_path)
    write_files_atomically({path: parquet_writer(df, expected_freq)})
    return path


def load_processed_parquet(filepath: PathLike, expected_freq: Freq = "1h") -> pd.DataFrame:
    """Lee un Parquet procesado y lo valida contra el esquema canónico.

    Raises:
        SchemaValidationError: Si el archivo no cumple el esquema.
    """
    df = pd.read_parquet(filepath, engine="pyarrow")
    validate_canonical_df(df, expected_freq=expected_freq)
    df.index = pd.DatetimeIndex(df.index, freq=expected_freq, name=INDEX_NAME)
    return df
