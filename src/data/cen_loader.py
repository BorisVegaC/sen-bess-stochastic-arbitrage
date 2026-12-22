"""Ingesta y limpieza temporal de series horarias de CMg del CEN.

Convención horaria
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

import logging
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from data.schema import (
    CMG_COLUMN,
    HOUR,
    INDEX_NAME,
    TZ_LOCAL,
    SchemaValidationError,
    assemble_canonical_df,
    normalize_status,
    validate_canonical_df,
    validate_index_utc,
)

_LOG = logging.getLogger(__name__)

PathLike = Union[str, Path]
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
def _local_day_start_utc(day: pd.Timestamp) -> pd.Timestamp:
    """Primer instante (UTC) del día local ``day`` (maneja 00:00 inexistente)."""
    return day.tz_localize(TZ_LOCAL, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")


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
        start = _local_day_start_utc(day)
        n_day = int((_local_day_start_utc(day + pd.Timedelta(days=1)) - start) / HOUR)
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
        raw = pd.read_excel(path, sheet_name=sheet_name)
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
# Persistencia
# ---------------------------------------------------------------------------
def save_processed_parquet(df: pd.DataFrame, output_path: PathLike) -> Path:
    """Valida el esquema canónico y guarda el DataFrame en Parquet.

    Raises:
        SchemaValidationError: Si ``df`` no cumple el esquema (no escribe).
    """
    validate_canonical_df(df)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow", index=True)
    return path


def load_processed_parquet(filepath: PathLike) -> pd.DataFrame:
    """Lee un Parquet procesado y lo valida contra el esquema canónico.

    Raises:
        SchemaValidationError: Si el archivo no cumple el esquema.
    """
    df = pd.read_parquet(filepath, engine="pyarrow")
    validate_canonical_df(df)
    df.index = pd.DatetimeIndex(df.index, freq="h", name=INDEX_NAME)
    return df
