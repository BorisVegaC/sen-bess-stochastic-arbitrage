"""Cliente HTTP de solo lectura para la API SIP v4 del Coordinador (CEN).

Seguridad de la llave
---------------------
``user_key`` viaja en la query string, por lo que cualquier URL completa es
un secreto. Este módulo:

* nunca registra ni propaga URLs, cuerpos de respuesta ni el texto de
  ``requests.RequestException``: los errores solo llevan ruta, código HTTP o
  nombre del tipo de excepción;
* lanza ``CenApiError`` fuera del bloque ``except``, de modo que la excepción
  original (que contiene la URL) no queda en ``__context__``;
* censura ``user_key`` en los logs DEBUG de ``urllib3``;
* exige HTTPS y no sigue redirecciones con la llave.

Esquema verificado (22-dic-2026)
--------------------------------
CMg real y online v4 son de **15 minutos**: ``barra_transf`` (clave),
``cmg_usd_mwh_``, ``cmg_clp_kwh_``, ``fecha``, ``hra`` (0..23, inicio),
``min`` (0/15/30/45) y ``version``. ``id_info`` y ``barra_info`` pueden ser
nulos. ``online-8b`` no trae ``data`` sino ``fecha`` y ``barras``. PCP, PID y
v3 respondían HTTP 500/502: use ``fetch_optional`` para tolerarlo.
El huso de ``epoch_ms`` en ``online-8b`` está en duda (ver
``parse_online_8b_payload``).

Causalidad
----------
``fecha``/``hra`` es la hora de **operación**, no la de **publicación**. El CMg
real se publica con rezago: usarlo como conocido en ``t-1`` dentro de un
backtest es look-ahead aunque se respete ``index <= t - 1h``.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Final,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import pandas as pd
import requests

from data.schema import TZ_LOCAL, local_day_hours

_LOG = logging.getLogger(__name__)

Record = Dict[str, Any]
DateLike = Union[str, dt.date]

BASE_URL: Final[str] = "https://sipub.api.coordinador.cl"
INFOTECNICA_BARS_URL: Final[str] = "https://api-infotecnica.coordinador.cl/v1/barras/"
ENV_KEY: Final[str] = "CEN_SIP_USER_KEY"
CMG_REAL_TYPES: Final[Tuple[str, ...]] = ("DEFINITIVO", "PRELIMINAR")

PATH_CMG_REAL: Final[str] = "/costo-marginal-real/v4/findByDate"
PATH_CMG_ONLINE: Final[str] = "/costo-marginal-online/v4/findByDate"
PATH_CMG_PCP: Final[str] = "/cmg-programado-pcp/v4/findByDate"
PATH_CMG_PID: Final[str] = "/cmg-programado-pid/v4/findByDate"
PATH_CMG_PROG_HOURLY: Final[str] = "/costo-marginal-programado/v4/findAllHourly"
PATH_CMG_PROG_V3: Final[str] = "/costo-marginal-programado/v3/findAll"
PATH_CMG_ONLINE_8B: Final[str] = "/costos-marginales-online-8b/v4/findAll"

RETRY_STATUS: Final[FrozenSet[int]] = frozenset({429, 500, 502, 503, 504})
_STATUS_HINTS: Final[Dict[int, str]] = {
    400: "solicitud rechazada; revise parámetros o reduzca 'limit'",
    401: "llave ausente o inválida",
    403: "acceso denegado; verifique la llave y que el plan SIP incluya este endpoint",
    404: "endpoint o recurso inexistente",
    413: "respuesta demasiado grande; reduzca 'limit'",
    422: "parámetros inválidos; revise fechas o reduzca 'limit'",
}
_RETRY_EXCEPTIONS: Final[Tuple[type[requests.RequestException], ...]] = (
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)
_USER_KEY_RE: Final[re.Pattern[str]] = re.compile(r"(user_key=)[^&\s\"']+", re.IGNORECASE)


class CenApiError(RuntimeError):
    """Error de la API del CEN, sin URL ni credenciales.

    Attributes:
        path: Ruta del endpoint (sin query string).
        status_code: Código HTTP, si hubo respuesta.
    """

    def __init__(self, message: str, path: str = "", status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.path: str = path
        self.status_code: Optional[int] = status_code


@dataclass(frozen=True)
class ChunkInfo:
    """Resultado de un bloque de ``fetch_cmg_real_range_chunked``.

    Attributes:
        number: Posición del bloque (desde 1).
        total: Cantidad de bloques.
        start: Primer día local del bloque.
        end: Último día local del bloque (inclusive).
        n_records: Registros obtenidos.
        sources: Registros por tipo (``DEFINITIVO``/``PRELIMINAR``).
        incomplete_days: Días sin sus 96 cuartos distintos (92 en primavera).
        from_cache: True si no se consultó la API.
    """

    number: int
    total: int
    start: str
    end: str
    n_records: int
    sources: Dict[str, int]
    incomplete_days: Tuple[str, ...]
    from_cache: bool


class _RedactUserKeyFilter(logging.Filter):
    """Censura ``user_key`` en los registros de log (urllib3 loguea la URL en DEBUG)."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if "user_key=" in message.lower():
            record.msg = _USER_KEY_RE.sub(r"\1***", message)
            record.args = ()
        return True


def _install_log_redaction() -> None:
    """Instala el filtro en los loggers de urllib3 que emiten URLs (idempotente)."""
    for name in ("urllib3.connectionpool", "urllib3.util.retry"):
        logger = logging.getLogger(name)
        if not any(isinstance(f, _RedactUserKeyFilter) for f in logger.filters):
            logger.addFilter(_RedactUserKeyFilter())


def _load_env_file() -> None:
    """Carga el ``.env`` de la raíz del repo si ``python-dotenv`` está instalado."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)


def _iso_date(value: DateLike, name: str) -> str:
    """Normaliza una fecha a ``YYYY-MM-DD``."""
    if isinstance(value, dt.datetime):
        return value.date().isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    try:
        return dt.date.fromisoformat(value.strip()).isoformat()
    except (ValueError, AttributeError):
        raise ValueError(f"{name} debe ser fecha ISO 'YYYY-MM-DD'.") from None


def _date_range_params(start_date: DateLike, end_date: DateLike) -> Dict[str, str]:
    """Construye ``startDate``/``endDate`` validando el orden."""
    start, end = _iso_date(start_date, "start_date"), _iso_date(end_date, "end_date")
    if start > end:
        raise ValueError(f"start_date ({start}) es posterior a end_date ({end}).")
    return {"startDate": start, "endDate": end}


def _days_between(start: str, end: str) -> List[str]:
    """Fechas ISO de ``start`` a ``end``, ambas inclusive."""
    first, last = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    return [(first + dt.timedelta(days=i)).isoformat() for i in range((last - first).days + 1)]


def incomplete_days(records: Sequence[Mapping[str, Any]], start: str, end: str) -> List[str]:
    """Días de ``[start, end]`` con menos intervalos de 15 min distintos que los del reloj local.

    La hora repetida de otoño comparte ``(hra, min)`` con la primera pasada,
    por lo que su ausencia **no** se detecta aquí sino al convertir.
    """
    seen: Dict[str, Set[Tuple[Any, Any]]] = {}
    for record in records:
        seen.setdefault(str(record.get("fecha")), set()).add((record.get("hra"), record.get("min")))
    return [
        day
        for day in _days_between(start, end)
        if len(seen.get(day, ())) < 4 * min(local_day_hours(dt.date.fromisoformat(day)), 24)
    ]


def chunk_cache_path(cache_dir: Path, bar_transf: str, start: str, end: str) -> Path:
    """Ruta ``<cache_dir>/<barra>/<start>_<end>.json`` (barra saneada para el disco)."""
    folder = re.sub(r"[^\w.\-]", "_", bar_transf).lstrip(".") or "_"
    return cache_dir / folder / f"{start}_{end}.json"


def parse_online_8b_payload(payload: Mapping[str, Any]) -> pd.DataFrame:
    """Convierte la respuesta de ``online-8b`` a una tabla larga.

    **Aviso de huso horario (sin confirmar).** Hay evidencia empírica
    (22-dic-2026) de que ``epoch_ms`` codifica la hora local de Chile
    (``America/Santiago``) como si fuera UTC: el último dato leído como UTC
    marcaba 06:19 con el reloj local en 06:26, y los precios 0.0 en Atacama
    comenzaban a las 08:00. La conversión se mantiene como epoch UTC estándar
    hasta confirmarlo en otro horario. Si la hipótesis es correcta,
    ``timestamp_utc`` queda **antes** del instante real (3 h en horario de
    verano, 4 h en invierno), lo que produciría look-ahead: no use estos
    timestamps en forecasting, backtest ni decisiones.

    Args:
        payload: ``{"fecha": epoch_ms, "barras": [{"nombre", "orden", "valores"}]}``.

    Returns:
        Columnas ``timestamp_utc``, ``timestamp_local``, ``node``, ``orden`` y
        ``valor`` (tal como lo publica el CEN, NaN si es nulo), ordenadas por
        barra y tiempo. ``attrs["published_utc"]`` guarda ``fecha``.

    Raises:
        CenApiError: Si la estructura no es la esperada.
    """
    path = PATH_CMG_ONLINE_8B
    bars = payload.get("barras") if isinstance(payload, Mapping) else None
    if not isinstance(bars, list):
        raise CenApiError(f"{path}: la respuesta no contiene el arreglo 'barras'.", path, 200)
    error = ""
    rows: List[Tuple[int, str, int, Optional[float]]] = []
    published: Optional[pd.Timestamp] = None
    try:
        for bar in bars:
            for item in bar["valores"]:
                value = None if item["valor"] is None else float(item["valor"])
                rows.append((int(item["fecha"]), str(bar["nombre"]), int(bar["orden"]), value))
        if payload.get("fecha") is not None:
            published = pd.Timestamp(int(payload["fecha"]), unit="ms", tz="UTC")
    except (KeyError, TypeError, ValueError) as exc:
        error = type(exc).__name__
    if error:
        raise CenApiError(f"{path}: estructura de 'barras' inesperada ({error}).", path, 200)
    frame = pd.DataFrame(rows, columns=["epoch_ms", "node", "orden", "valor"])
    utc = pd.to_datetime(frame.pop("epoch_ms").astype("int64"), unit="ms", utc=True)
    frame.insert(0, "timestamp_utc", utc)
    frame.insert(1, "timestamp_local", utc.dt.tz_convert(TZ_LOCAL))
    frame["valor"] = frame["valor"].astype("float64")
    frame = frame.sort_values(["orden", "node", "timestamp_utc"], ignore_index=True)
    frame.attrs["published_utc"] = None if published is None else published.isoformat()
    if not frame.empty:
        _LOG.warning(
            "%s: huso de 'epoch_ms' sin confirmar (podría ser hora de Chile codificada como UTC).",
            path,
        )
    return frame


class CenApiClient:
    """Cliente de la API SIP v4 del CEN con paginación y reintentos.

    Todos los ``fetch_*`` paginados aceptan ``limit`` (sobrescribe el del
    cliente) y ``sample_pages`` (descarga solo las primeras N páginas para
    inspección; el resultado puede ser parcial).

    Args:
        user_key: Llave SIP; ``None`` la lee de ``CEN_SIP_USER_KEY`` / ``.env``.
        base_url: URL base (HTTPS obligatorio).
        limit: Registros por página.
        max_pages: Tope de seguridad; alcanzarlo es error, no truncamiento.
        max_retries: Reintentos tras el primer intento.
        timeout_s: Timeout por solicitud [s]; el CEN puede superar 30 s.
        session: Sesión de ``requests`` (inyectable en pruebas).
        sleep: Función de espera (inyectable en pruebas).

    Raises:
        CenApiError: Si no hay llave disponible.
        ValueError: Si algún parámetro es inválido.
    """

    def __init__(
        self,
        user_key: Optional[str] = None,
        *,
        base_url: str = BASE_URL,
        limit: int = 1000,
        max_pages: int = 5000,
        max_retries: int = 5,
        timeout_s: float = 90.0,
        session: Optional[requests.Session] = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if user_key is None:
            _load_env_file()
            user_key = os.environ.get(ENV_KEY, "")
        key = user_key.strip()
        if not key:
            raise CenApiError(f"Falta la llave SIP: defina {ENV_KEY} en el entorno o en .env.")
        if not base_url.lower().startswith("https://"):
            raise ValueError("base_url debe usar HTTPS: la llave viaja en la URL.")
        if limit < 1 or max_pages < 1 or max_retries < 0 or timeout_s <= 0:
            raise ValueError("Se requiere limit>=1, max_pages>=1, max_retries>=0 y timeout_s>0.")
        _install_log_redaction()
        self._user_key: str = key
        self._base_url: str = base_url.rstrip("/")
        self._limit: int = limit
        self._max_pages: int = max_pages
        self._max_retries: int = max_retries
        self._timeout_s: float = timeout_s
        self._session: requests.Session = requests.Session() if session is None else session
        self._sleep: Callable[[float], None] = sleep

    def __repr__(self) -> str:
        return f"CenApiClient(base_url={self._base_url!r}, limit={self._limit}, user_key='***')"

    def redact(self, text: str) -> str:
        """Reemplaza cualquier aparición de la llave en ``text`` por ``***``."""
        return _USER_KEY_RE.sub(r"\1***", text.replace(self._user_key, "***"))

    # ------------------------------------------------------------------
    # Transporte
    # ------------------------------------------------------------------
    def _request_json(self, path: str, params: Mapping[str, Union[str, int]]) -> Any:
        """GET con reintentos; devuelve el JSON decodificado.

        Raises:
            CenApiError: Error HTTP, de red o respuesta no JSON.
        """
        query: Dict[str, Union[str, int]] = {**params, "user_key": self._user_key}
        reason, status = "", None
        for attempt in range(self._max_retries + 1):
            response: Optional[requests.Response] = None
            retryable = True
            try:
                response = self._session.get(
                    self._base_url + path,
                    params=query,
                    timeout=self._timeout_s,
                    allow_redirects=False,
                    headers={"Accept": "application/json"},
                )
            except requests.RequestException as exc:
                reason, status = type(exc).__name__, None
                retryable = isinstance(exc, _RETRY_EXCEPTIONS)
            if response is not None:
                status = response.status_code
                if status == 200:
                    return self._decode(response, path)
                reason = f"HTTP {status}"
                retryable = status in RETRY_STATUS
            if not retryable:
                break
            if attempt < self._max_retries:
                delay = float(2**attempt)
                _LOG.warning(
                    "%s: %s; reintento %d/%d en %.0f s.",
                    path, reason, attempt + 1, self._max_retries, delay,
                )
                self._sleep(delay)
        else:
            raise CenApiError(
                f"{path}: {reason} tras {self._max_retries + 1} intentos.", path, status
            )
        hint = _STATUS_HINTS.get(status) if status is not None else None
        raise CenApiError(f"{path}: {reason}" + (f" ({hint})." if hint else "."), path, status)

    @staticmethod
    def _decode(response: requests.Response, path: str) -> Any:
        """Decodifica JSON sin propagar el cuerpo de la respuesta."""
        try:
            return response.json()
        except ValueError as exc:
            error = type(exc).__name__
        raise CenApiError(f"{path}: respuesta no es JSON válido ({error}).", path, 200)

    def _paginate(
        self,
        path: str,
        params: Mapping[str, Union[str, int]],
        limit: Optional[int],
        sample_pages: Optional[int],
        single_page_key: Optional[str] = None,
        is_complete: Optional[Callable[[List[Record]], bool]] = None,
    ) -> List[Record]:
        """Descarga páginas desde ``page=0`` hasta recibir ``data`` vacío.

        Si el servidor ignora ``page`` y repite la página anterior, se detiene
        sin duplicar registros; si esa página venía exactamente llena no se
        puede descartar truncamiento y se lanza error.

        ``single_page_key`` acepta respuestas no paginadas con ese arreglo en
        vez de ``data``. ``is_complete`` permite omitir la consulta final
        vacía cuando una página corta ya cubre todo lo esperado.
        """
        size = self._limit if limit is None else limit
        if size < 1:
            raise ValueError("limit debe ser >= 1.")
        if sample_pages is not None and sample_pages < 1:
            raise ValueError("sample_pages debe ser >= 1.")
        n_pages = self._max_pages if sample_pages is None else min(sample_pages, self._max_pages)
        records: List[Record] = []
        previous: Optional[List[Record]] = None
        for page in range(n_pages):
            payload = self._request_json(path, {**params, "page": page, "limit": size})
            data = payload.get("data") if isinstance(payload, dict) else None
            if data is None and single_page_key is not None and isinstance(payload, dict):
                whole = payload.get(single_page_key)
                if isinstance(whole, list):
                    return whole
            if not isinstance(data, list):
                raise CenApiError(f"{path}: la respuesta no contiene el arreglo 'data'.", path, 200)
            if not data:
                return records
            if data == previous:
                if len(data) == size:
                    raise CenApiError(
                        f"{path}: page={page} repite la página anterior con {size} registros; "
                        "posible truncamiento, use otro 'limit'.",
                        path,
                        200,
                    )
                _LOG.warning("%s: el servidor no pagina; se usa una sola copia.", path)
                return records
            records.extend(data)
            previous = data
            if is_complete is not None and len(data) < size and is_complete(records):
                return records
        if sample_pages is not None and sample_pages <= self._max_pages:
            _LOG.info("%s: muestra de %d página(s); puede ser parcial.", path, n_pages)
            return records
        raise CenApiError(
            f"{path}: se alcanzó max_pages={self._max_pages} sin llegar al final; "
            "acote fechas o barra.",
            path,
        )

    # ------------------------------------------------------------------
    # Endpoints ex-post
    # ------------------------------------------------------------------
    def fetch_cmg_real(
        self,
        start_date: DateLike,
        end_date: DateLike,
        bar_transf: Optional[str] = None,
        cmg_type: str = "DEFINITIVO",
        *,
        limit: Optional[int] = None,
        sample_pages: Optional[int] = None,
    ) -> List[Record]:
        """CMg real entre fechas; ``cmg_type`` es ``DEFINITIVO`` o ``PRELIMINAR``."""
        kind = cmg_type.strip().upper()
        if kind not in CMG_REAL_TYPES:
            raise ValueError(f"cmg_type debe ser uno de {CMG_REAL_TYPES}.")
        params = {**_date_range_params(start_date, end_date), "type": kind}
        if bar_transf is not None:
            params["bar_transf"] = bar_transf
        return self._paginate(PATH_CMG_REAL, params, limit, sample_pages)

    def fetch_cmg_real_range_chunked(
        self,
        start_date: DateLike,
        end_date: DateLike,
        bar_transf: str,
        chunk_days: int = 7,
        cmg_type: str = "DEFINITIVO",
        fallback_preliminar: bool = False,
        *,
        cache_dir: Optional[Path] = None,
        refresh_preliminary: bool = False,
        on_chunk: Optional[Callable[[ChunkInfo], None]] = None,
    ) -> List[Record]:
        """CMg real de una barra en ventanas cortas, con caché por bloque.

        Con ``fallback_preliminar`` los días **sin ningún** registro definitivo
        se piden como ``PRELIMINAR``; un mismo día nunca mezcla ambos tipos.
        Los bloques incompletos se guardan, pero se vuelven a pedir en la
        siguiente ejecución.

        Args:
            start_date: Primer día local.
            end_date: Último día local (inclusive).
            bar_transf: Barra exacta de 17 caracteres.
            chunk_days: Días por bloque.
            cmg_type: ``DEFINITIVO`` o ``PRELIMINAR``.
            fallback_preliminar: Completar días sin definitivo.
            cache_dir: Carpeta de caché; ``None`` la desactiva.
            refresh_preliminary: Ignorar bloques en caché con preliminares.
            on_chunk: Aviso tras cada bloque.

        Returns:
            Registros en orden de bloque, tal como los entregó la API.

        Raises:
            CenApiError: Falla de la API; los bloques previos quedan en caché.
        """
        if chunk_days < 1:
            raise ValueError("chunk_days debe ser >= 1.")
        kind = cmg_type.strip().upper()
        if kind not in CMG_REAL_TYPES:
            raise ValueError(f"cmg_type debe ser uno de {CMG_REAL_TYPES}.")
        kinds = [kind] + (["PRELIMINAR"] if fallback_preliminar and kind == "DEFINITIVO" else [])
        limits = _date_range_params(start_date, end_date)
        days = _days_between(limits["startDate"], limits["endDate"])
        chunks = [(c[0], c[-1]) for c in (days[i : i + chunk_days] for i in range(0, len(days), chunk_days))]
        records: List[Record] = []
        for number, (start, end) in enumerate(chunks, start=1):
            path = None if cache_dir is None else chunk_cache_path(cache_dir, bar_transf, start, end)
            block = None if path is None else self._read_chunk(path, bar_transf, start, end, kinds)
            if block is not None and refresh_preliminary and kind == "DEFINITIVO":
                block = None if block["sources"].get("PRELIMINAR") else block
            from_cache = block is not None
            if block is None:
                block = self._download_chunk(bar_transf, start, end, kinds)
                if path is not None:
                    self._write_chunk(path, block)
            records.extend(block["records"])
            if on_chunk is not None:
                on_chunk(
                    ChunkInfo(
                        number,
                        len(chunks),
                        start,
                        end,
                        len(block["records"]),
                        dict(block["sources"]),
                        tuple(block["incomplete_days"]),
                        from_cache,
                    )
                )
        return records

    def _download_chunk(self, bar: str, start: str, end: str, kinds: Sequence[str]) -> Dict[str, Any]:
        """Descarga un bloque; cada tipo solo aporta los días aún sin registros."""
        days = _days_between(start, end)
        has_repeated_hour = any(local_day_hours(dt.date.fromisoformat(d)) == 25 for d in days)

        def is_complete(rows: List[Record]) -> bool:
            return not has_repeated_hour and not incomplete_days(rows, start, end)

        records: List[Record] = []
        sources: Dict[str, int] = {}
        pending = set(days)
        for kind in kinds:
            if not pending:
                break
            rows = self._paginate(
                PATH_CMG_REAL,
                {"startDate": start, "endDate": end, "type": kind, "bar_transf": bar},
                None,
                None,
                is_complete=is_complete,
            )
            if any(row.get("barra_transf") != bar for row in rows):
                raise CenApiError(
                    f"{PATH_CMG_REAL}: la API devolvió registros de otra barra.", PATH_CMG_REAL, 200
                )
            useful = [row for row in rows if row.get("fecha") in pending]
            if useful:
                records.extend(useful)
                sources[kind] = len(useful)
                pending -= {str(row["fecha"]) for row in useful}
        return {
            "bar_transf": bar,
            "start": start,
            "end": end,
            "sources": sources,
            "incomplete_days": incomplete_days(records, start, end),
            "records": records,
        }

    @staticmethod
    def _read_chunk(
        path: Path, bar: str, start: str, end: str, kinds: Sequence[str]
    ) -> Optional[Dict[str, Any]]:
        """Lee un bloque; ``None`` si falta, está corrupto, incompleto o es de otra consulta."""
        try:
            block = json.loads(path.read_text(encoding="utf-8"))
            matches = (block["bar_transf"], block["start"], block["end"]) == (bar, start, end)
            valid = matches and set(block["sources"]) <= set(kinds)
            if valid and block["records"] and not incomplete_days(block["records"], start, end):
                return {**block, "incomplete_days": []}
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            _LOG.warning("Caché %s ilegible (%s); se descarga de nuevo.", path.name, type(exc).__name__)
        return None

    def _write_chunk(self, path: Path, block: Mapping[str, Any]) -> None:
        """Escribe un bloque de forma atómica (una interrupción no deja archivos a medias)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(self.redact(json.dumps(block, ensure_ascii=False)), encoding="utf-8")
        os.replace(temporary, path)

    def fetch_cmg_online(
        self,
        start_date: DateLike,
        end_date: DateLike,
        bar_transf: Optional[str] = None,
        *,
        limit: Optional[int] = None,
        sample_pages: Optional[int] = None,
    ) -> List[Record]:
        """CMg online entre fechas, opcionalmente para una barra."""
        params = _date_range_params(start_date, end_date)
        if bar_transf is not None:
            params["bar_transf"] = bar_transf
        return self._paginate(PATH_CMG_ONLINE, params, limit, sample_pages)

    def fetch_cmg_online_8b(
        self, *, limit: Optional[int] = None, sample_pages: Optional[int] = None
    ) -> List[Record]:
        """Barras troncales de 220 kV: un registro por barra (``nombre``, ``valores``).

        Para una tabla, use ``fetch_online_8b_payload`` y ``parse_online_8b_payload``.
        """
        return self._paginate(
            PATH_CMG_ONLINE_8B, {}, limit, sample_pages, single_page_key="barras"
        )

    def fetch_online_8b_payload(self) -> Record:
        """Respuesta cruda de ``online-8b`` (``fecha`` y ``barras``)."""
        payload = self._request_json(PATH_CMG_ONLINE_8B, {})
        if not isinstance(payload, dict):
            raise CenApiError(
                f"{PATH_CMG_ONLINE_8B}: la respuesta no es un objeto JSON.", PATH_CMG_ONLINE_8B, 200
            )
        return payload

    def fetch_optional(self, fetch: Callable[[], List[Record]]) -> Optional[List[Record]]:
        """Ejecuta ``fetch`` tolerando fallas del servidor.

        Returns:
            Los registros, o ``None`` (con aviso) ante HTTP 404/5xx o error de
            red. Los demás errores, como 401/403, se propagan.
        """
        try:
            return fetch()
        except CenApiError as exc:
            if exc.status_code is not None and exc.status_code != 404 and exc.status_code < 500:
                raise
            _LOG.warning("Endpoint opcional no disponible: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Endpoints ex-ante
    # ------------------------------------------------------------------
    def fetch_cmg_programado_pcp(
        self,
        start_date: DateLike,
        end_date: DateLike,
        *,
        limit: Optional[int] = None,
        sample_pages: Optional[int] = None,
    ) -> List[Record]:
        """CMg programado del PCP entre fechas."""
        params = _date_range_params(start_date, end_date)
        return self._paginate(PATH_CMG_PCP, params, limit, sample_pages)

    def fetch_cmg_programado_pid(
        self,
        start_date: DateLike,
        end_date: DateLike,
        *,
        limit: Optional[int] = None,
        sample_pages: Optional[int] = None,
    ) -> List[Record]:
        """CMg programado del PID entre fechas."""
        params = _date_range_params(start_date, end_date)
        return self._paginate(PATH_CMG_PID, params, limit, sample_pages)

    def fetch_cmg_programado_hourly(
        self,
        date: DateLike,
        *,
        limit: Optional[int] = None,
        sample_pages: Optional[int] = None,
    ) -> List[Record]:
        """CMg programado horario de un día."""
        params = {"date": _iso_date(date, "date")}
        return self._paginate(PATH_CMG_PROG_HOURLY, params, limit, sample_pages)

    def fetch_cmg_programado_v3(
        self,
        start_date: DateLike,
        end_date: Optional[DateLike] = None,
        *,
        limit: Optional[int] = None,
        sample_pages: Optional[int] = None,
    ) -> List[Record]:
        """CMg programado v3 (opcional: con fecha respondía HTTP 500, 22-dic-2026).

        ``startDate`` es obligatorio: sin él la API responde HTTP 400
        (``startDate can't be null``). ``endDate`` solo se envía si se indica.
        """
        params = _date_range_params(start_date, start_date if end_date is None else end_date)
        if end_date is None:
            del params["endDate"]
        return self._paginate(PATH_CMG_PROG_V3, params, limit, sample_pages)

    # ------------------------------------------------------------------
    # Infotécnica (sin llave)
    # ------------------------------------------------------------------
    def fetch_infotecnica_bars(self) -> List[Record]:
        """Catálogo de barras de Infotécnica; ``[]`` con aviso si no está disponible.

        Nunca envía ``user_key`` a este host.
        """
        try:
            response = self._session.get(
                INFOTECNICA_BARS_URL,
                timeout=self._timeout_s,
                headers={"Accept": "application/json"},
            )
            if response.status_code != 200:
                _LOG.warning("Infotécnica no disponible: HTTP %d.", response.status_code)
                return []
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            _LOG.warning("Infotécnica no disponible: %s.", type(exc).__name__)
            return []
        if isinstance(payload, dict):
            if payload.get("next"):
                _LOG.warning("Infotécnica devolvió un catálogo paginado; solo se usa la primera página.")
            payload = payload.get("results", payload.get("data"))
        if not isinstance(payload, list):
            _LOG.warning("Infotécnica devolvió un formato no reconocido.")
            return []
        return [item for item in payload if isinstance(item, dict)]
