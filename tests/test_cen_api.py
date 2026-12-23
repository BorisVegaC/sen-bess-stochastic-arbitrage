"""Pruebas de ``CenApiClient`` con respuestas simuladas (sin red)."""

from __future__ import annotations

import datetime as dt
import json
import logging
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests

from data import cen_api
from data.cen_api import (
    CenApiClient,
    CenApiError,
    ChunkInfo,
    chunk_cache_path,
    incomplete_days,
    parse_online_8b_payload,
)

KEY = "s3cr3t-LLAVE-123"


def _resp(status: int = 200, payload: Any = None) -> MagicMock:
    response = MagicMock(spec=requests.Response)
    response.status_code = status
    response.json.return_value = payload
    response.text = f"echo user_key={KEY}"
    return response


def _page(*ids: int) -> MagicMock:
    return _resp(200, {"data": [{"id": i} for i in ids]})


def _client(*results: Any, **kwargs: Any) -> Tuple[CenApiClient, MagicMock, MagicMock]:
    """Cliente con una sesión que devuelve/lanza ``results`` en orden."""
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = list(results)
    sleep = MagicMock()
    return CenApiClient(KEY, session=session, sleep=sleep, **kwargs), session, sleep


def _params(session: MagicMock, call: int = 0) -> Dict[str, Any]:
    return dict(session.get.call_args_list[call].kwargs["params"])


def _exception_dump(exc: BaseException) -> str:
    """Todo lo que un logger podría mostrar, incluida la cadena de contexto."""
    parts: List[str] = []
    current: Optional[BaseException] = exc
    while current is not None:
        parts += [str(current), repr(current), repr(current.args), repr(vars(current))]
        current = current.__cause__ or current.__context__
    return "\n".join(parts + traceback.format_exception(exc))


# ---------------------------------------------------------------------------
# Paginación
# ---------------------------------------------------------------------------
def test_pagination_starts_at_zero_and_stops_on_empty() -> None:
    client, session, sleep = _client(_page(1, 2), _page(3), _page(), limit=2)
    data = client.fetch_cmg_online("2026-01-01", "2026-01-02")
    assert [r["id"] for r in data] == [1, 2, 3]
    assert [_params(session, i)["page"] for i in range(3)] == [0, 1, 2]
    assert {_params(session, i)["limit"] for i in range(3)} == {2}
    sleep.assert_not_called()


def test_empty_first_page_returns_empty_list() -> None:
    client, session, _ = _client(_page())
    assert client.fetch_cmg_online_8b() == []
    assert session.get.call_count == 1
    assert _params(session)["limit"] == 1000


def test_max_pages_raises_instead_of_truncating() -> None:
    client, _, _ = _client(_page(1), _page(2), max_pages=2)
    with pytest.raises(CenApiError, match="max_pages=2"):
        client.fetch_cmg_online_8b()


def test_sample_pages_returns_partial_data_and_limit_override() -> None:
    client, session, _ = _client(_page(1), _page(2))
    assert len(client.fetch_cmg_online_8b(limit=100, sample_pages=1)) == 1
    assert session.get.call_count == 1
    assert _params(session)["limit"] == 100


def test_server_ignoring_page_does_not_duplicate_records() -> None:
    client, session, _ = _client(_page(1, 2), _page(1, 2), limit=10)
    assert len(client.fetch_cmg_online_8b()) == 2
    assert session.get.call_count == 2


def test_repeated_full_page_is_reported_as_possible_truncation() -> None:
    client, _, _ = _client(_page(1, 2), _page(1, 2), limit=2)
    with pytest.raises(CenApiError, match="truncamiento"):
        client.fetch_cmg_online_8b()


@pytest.mark.parametrize("payload", [{}, {"data": None}, {"message": KEY}, [], "x"])
def test_payload_without_data_array_is_an_error(payload: Any) -> None:
    client, _, _ = _client(_resp(200, payload))
    with pytest.raises(CenApiError, match="'data'") as info:
        client.fetch_cmg_online_8b()
    assert KEY not in _exception_dump(info.value)


# ---------------------------------------------------------------------------
# Endpoints y parámetros
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "call, path, expected",
    [
        (
            lambda c: c.fetch_cmg_real("2026-01-01", dt.date(2026, 1, 2), "B1", "preliminar"),
            "/costo-marginal-real/v4/findByDate",
            {"startDate": "2026-01-01", "endDate": "2026-01-02", "type": "PRELIMINAR", "bar_transf": "B1"},
        ),
        (
            lambda c: c.fetch_cmg_real("2026-01-01", "2026-01-02"),
            "/costo-marginal-real/v4/findByDate",
            {"startDate": "2026-01-01", "endDate": "2026-01-02", "type": "DEFINITIVO"},
        ),
        (
            lambda c: c.fetch_cmg_online("2026-01-01", "2026-01-02", "B1"),
            "/costo-marginal-online/v4/findByDate",
            {"startDate": "2026-01-01", "endDate": "2026-01-02", "bar_transf": "B1"},
        ),
        (
            lambda c: c.fetch_cmg_programado_pcp("2026-01-01", "2026-01-01"),
            "/cmg-programado-pcp/v4/findByDate",
            {"startDate": "2026-01-01", "endDate": "2026-01-01"},
        ),
        (
            lambda c: c.fetch_cmg_programado_pid("2026-01-01", "2026-01-01"),
            "/cmg-programado-pid/v4/findByDate",
            {"startDate": "2026-01-01", "endDate": "2026-01-01"},
        ),
        (
            lambda c: c.fetch_cmg_programado_hourly(dt.datetime(2026, 1, 1, 15)),
            "/costo-marginal-programado/v4/findAllHourly",
            {"date": "2026-01-01"},
        ),
        (lambda c: c.fetch_cmg_online_8b(), "/costos-marginales-online-8b/v4/findAll", {}),
    ],
)
def test_endpoint_paths_and_params(
    call: Callable[[CenApiClient], Any], path: str, expected: Dict[str, str]
) -> None:
    client, session, _ = _client(_page())
    call(client)
    assert session.get.call_args.args[0] == "https://sipub.api.coordinador.cl" + path
    assert _params(session) == {**expected, "page": 0, "limit": 1000, "user_key": KEY}
    assert session.get.call_args.kwargs["allow_redirects"] is False


def test_invalid_arguments_fail_before_any_request() -> None:
    client, session, _ = _client()
    with pytest.raises(ValueError, match="cmg_type"):
        client.fetch_cmg_real("2026-01-01", "2026-01-02", cmg_type="FINAL")
    with pytest.raises(ValueError, match="posterior"):
        client.fetch_cmg_online("2026-01-03", "2026-01-02")
    with pytest.raises(ValueError, match="ISO"):
        client.fetch_cmg_programado_hourly("01/02/2026")
    with pytest.raises(ValueError, match="limit"):
        client.fetch_cmg_online_8b(limit=0)
    session.get.assert_not_called()


# ---------------------------------------------------------------------------
# Reintentos
# ---------------------------------------------------------------------------
def test_retries_429_and_503_with_exponential_backoff() -> None:
    client, session, sleep = _client(_resp(429), _resp(503), _resp(503), _page(1), _page())
    assert len(client.fetch_cmg_online_8b()) == 1
    assert [c.args[0] for c in sleep.call_args_list] == [1.0, 2.0, 4.0]
    assert [_params(session, i)["page"] for i in range(5)] == [0, 0, 0, 0, 1]


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_retry_exhaustion_reports_status(status: int) -> None:
    client, session, sleep = _client(*[_resp(status)] * 3, max_retries=2)
    with pytest.raises(CenApiError, match=f"HTTP {status} tras 3 intentos") as info:
        client.fetch_cmg_online_8b()
    assert info.value.status_code == status
    assert session.get.call_count == 3
    assert sleep.call_count == 2


def test_network_error_is_retried_then_succeeds() -> None:
    client, _, sleep = _client(requests.ConnectionError(f"user_key={KEY}"), _page(1), _page())
    assert len(client.fetch_cmg_online_8b()) == 1
    assert sleep.call_count == 1


@pytest.mark.parametrize("status", [301, 400, 401, 403, 404])
def test_non_retryable_status_fails_immediately(status: int) -> None:
    client, session, sleep = _client(_resp(status))
    with pytest.raises(CenApiError, match=f"HTTP {status}") as info:
        client.fetch_cmg_real("2026-01-01", "2026-01-02")
    assert session.get.call_count == 1
    sleep.assert_not_called()
    assert info.value.path == cen_api.PATH_CMG_REAL
    assert KEY not in _exception_dump(info.value)
    assert "user_key" not in str(info.value) and "https://" not in str(info.value)


# ---------------------------------------------------------------------------
# La llave no se filtra
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "exc_type", [requests.ConnectionError, requests.Timeout, requests.exceptions.InvalidURL]
)
def test_network_exception_never_exposes_key(
    exc_type: type[requests.RequestException], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    error = exc_type(f"https://sipub.api.coordinador.cl/x?user_key={KEY}")
    client, _, _ = _client(*[error] * 2, max_retries=1)
    with pytest.raises(CenApiError, match=exc_type.__name__) as info:
        client.fetch_cmg_online_8b()
    assert info.value.__cause__ is None and info.value.__context__ is None
    assert KEY not in _exception_dump(info.value)
    assert KEY not in caplog.text


def test_invalid_json_does_not_expose_body() -> None:
    bad = _resp(200)
    bad.json.side_effect = requests.exceptions.JSONDecodeError("msg", f"user_key={KEY}", 0)
    client, _, _ = _client(bad)
    with pytest.raises(CenApiError, match="JSONDecodeError") as info:
        client.fetch_cmg_online_8b()
    assert KEY not in _exception_dump(info.value)


def test_repr_and_redact_hide_key() -> None:
    client, _, _ = _client()
    assert KEY not in repr(client)
    assert KEY not in client.redact(f"a {KEY} b ?user_key={KEY}&x=1")


def test_urllib3_debug_logs_are_redacted(caplog: pytest.LogCaptureFixture) -> None:
    _client()
    caplog.set_level(logging.DEBUG)
    logging.getLogger("urllib3.connectionpool").debug(
        '%s "GET %s"', "https://host:443", f"/p?user_key={KEY}&page=0"
    )
    assert "user_key=***&page=0" in caplog.text
    assert KEY not in caplog.text


# ---------------------------------------------------------------------------
# Configuración de la llave
# ---------------------------------------------------------------------------
def test_key_is_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(cen_api.ENV_KEY, f" {KEY}\n")
    session = MagicMock(spec=requests.Session)
    session.get.side_effect = [_page()]
    with patch.object(cen_api, "_load_env_file") as load:
        CenApiClient(session=session).fetch_cmg_online_8b()
    load.assert_called_once()
    assert _params(session)["user_key"] == KEY


def test_missing_key_and_plain_http_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(cen_api.ENV_KEY, raising=False)
    with patch.object(cen_api, "_load_env_file"), pytest.raises(CenApiError, match=cen_api.ENV_KEY):
        CenApiClient()
    with pytest.raises(ValueError, match="HTTPS"):
        CenApiClient(KEY, base_url="http://sipub.api.coordinador.cl")


# ---------------------------------------------------------------------------
# Infotécnica
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("wrap", [lambda x: x, lambda x: {"results": x}, lambda x: {"data": x}])
def test_infotecnica_formats_and_no_key_sent(wrap: Callable[[Any], Any]) -> None:
    client, session, _ = _client(_resp(200, wrap([{"id": 1, "nombre": "BA X"}])))
    assert client.fetch_infotecnica_bars() == [{"id": 1, "nombre": "BA X"}]
    assert KEY not in repr(session.get.call_args)


@pytest.mark.parametrize("result", [_resp(401), _resp(500), requests.Timeout("x"), _resp(200, "x")])
def test_infotecnica_is_fault_tolerant(result: Any) -> None:
    client, _, _ = _client(result)
    assert client.fetch_infotecnica_bars() == []


# ---------------------------------------------------------------------------
# Fase 2.6: timeout, online-8b y endpoints opcionales
# ---------------------------------------------------------------------------
BAR = "P.MONTT_______220"


def test_default_timeout_is_90_and_configurable() -> None:
    client, session, _ = _client(_page())
    client.fetch_cmg_online_8b()
    assert session.get.call_args.kwargs["timeout"] == 90.0
    client, session, _ = _client(_page(), timeout_s=120.0)
    client.fetch_cmg_online_8b()
    assert session.get.call_args.kwargs["timeout"] == 120.0


@pytest.mark.parametrize(
    "exc_type", [requests.ReadTimeout, requests.ConnectTimeout, requests.ConnectionError]
)
def test_timeouts_are_retried_with_backoff(exc_type: type[requests.RequestException]) -> None:
    error = exc_type(f"user_key={KEY}")
    client, _, sleep = _client(error, error, _page(1), _page())
    assert len(client.fetch_cmg_real("2026-01-01", "2026-01-02", BAR)) == 1
    assert [c.args[0] for c in sleep.call_args_list] == [1.0, 2.0]


def _payload_8b() -> Dict[str, Any]:
    t0 = 1_798_000_000_000 // 900_000 * 900_000
    return {
        "fecha": t0 + 900_000,
        "barras": [
            {"nombre": "Quillota", "orden": 2, "valores": [{"fecha": t0, "valor": 55}]},
            {
                "nombre": "Crucero",
                "orden": 1,
                "valores": [{"fecha": t0 + 900_000, "valor": None}, {"fecha": t0, "valor": 41.5}],
            },
        ],
    }


def test_online_8b_real_schema_without_data_key() -> None:
    payload = _payload_8b()
    client, session, _ = _client(_resp(200, payload), _resp(200, payload))
    assert client.fetch_online_8b_payload() == payload
    assert client.fetch_cmg_online_8b() == payload["barras"]  # sin segunda página
    assert session.get.call_count == 2

    table = parse_online_8b_payload(payload)
    t0 = pd.Timestamp(payload["barras"][0]["valores"][0]["fecha"], unit="ms", tz="UTC")
    assert table["node"].tolist() == ["Crucero", "Crucero", "Quillota"]
    assert table["timestamp_utc"].tolist() == [t0, t0 + pd.Timedelta(minutes=15), t0]
    assert str(table["timestamp_utc"].dt.tz) == "UTC"
    assert (table["timestamp_local"] == table["timestamp_utc"]).all()
    assert table["valor"].iloc[0] == 41.5 and pd.isna(table["valor"].iloc[1])
    assert table.attrs["published_utc"] == (t0 + pd.Timedelta(minutes=15)).isoformat()


@pytest.mark.parametrize(
    "payload",
    [{}, {"data": []}, {"barras": None}, {"barras": [{"nombre": KEY}]}, {"barras": [KEY]}, []],
)
def test_online_8b_rejects_unexpected_structure(payload: Any) -> None:
    with pytest.raises(CenApiError, match="barras") as info:
        parse_online_8b_payload(payload)
    assert KEY not in _exception_dump(info.value)


def test_online_8b_warns_about_unconfirmed_timezone(caplog: pytest.LogCaptureFixture) -> None:
    payload = _payload_8b()
    table = parse_online_8b_payload(payload)
    assert "huso" in caplog.text
    # La conversión no cambia mientras no se confirme: epoch estándar en UTC.
    first = payload["barras"][0]["valores"][0]["fecha"]
    assert pd.Timestamp(first, unit="ms", tz="UTC") in set(table["timestamp_utc"])


def test_online_8b_empty_bars_gives_empty_typed_table() -> None:
    table = parse_online_8b_payload({"fecha": None, "barras": []})
    assert table.empty and str(table["timestamp_utc"].dt.tz) == "UTC"


@pytest.mark.parametrize("status", [404, 500, 502])
def test_optional_endpoint_tolerates_server_failure(status: int) -> None:
    client, _, _ = _client(_resp(status), max_retries=0)
    assert client.fetch_optional(lambda: client.fetch_cmg_programado_pcp("2026-01-01", "2026-01-01")) is None


def test_programado_v3_requires_start_date() -> None:
    client, session, _ = _client(_page(), _page())
    with pytest.raises(TypeError):
        client.fetch_cmg_programado_v3()  # type: ignore[call-arg]
    client.fetch_cmg_programado_v3("2026-01-01")
    assert _params(session) == {"startDate": "2026-01-01", "page": 0, "limit": 1000, "user_key": KEY}
    client.fetch_cmg_programado_v3("2026-01-01", "2026-01-02")
    assert _params(session, 1)["endDate"] == "2026-01-02"


def test_optional_endpoint_tolerates_network_but_not_credentials() -> None:
    client, session, _ = _client(requests.ReadTimeout("x"), _resp(403), _page(), max_retries=0)
    assert client.fetch_optional(lambda: client.fetch_cmg_programado_v3("2026-01-01")) is None
    assert session.get.call_args.args[0].endswith("/costo-marginal-programado/v3/findAll")
    with pytest.raises(CenApiError, match="403"):
        client.fetch_optional(client.fetch_cmg_online_8b)
    assert client.fetch_optional(lambda: client.fetch_cmg_programado_hourly("2026-01-01")) == []


# ---------------------------------------------------------------------------
# Descarga por bloques con caché
# ---------------------------------------------------------------------------
def _day_rows(day: str, version: str = "REAL-DEF", bar: str = BAR, n: int = 96) -> List[Dict[str, Any]]:
    return [
        {"barra_transf": bar, "fecha": day, "hra": i // 4, "min": 15 * (i % 4), "version": version}
        for i in range(n)
    ]


class _FakeBackend:
    """Sesión simulada: sirve ``rows[type][fecha]`` filtrando por rango y página."""

    def __init__(self, rows: Dict[str, Dict[str, List[Dict[str, Any]]]]) -> None:
        self.rows = rows
        self.calls: List[Dict[str, Any]] = []
        self.fail_from: Optional[int] = None

    def get(self, url: str, params: Dict[str, Any], **_: Any) -> MagicMock:
        self.calls.append(params)
        if self.fail_from is not None and len(self.calls) >= self.fail_from:
            return _resp(502)
        by_day = self.rows.get(params["type"], {})
        found = [
            row
            for day in sorted(by_day)
            if params["startDate"] <= day <= params["endDate"]
            for row in by_day[day]
        ]
        first = params["page"] * params["limit"]
        return _resp(200, {"data": found[first : first + params["limit"]]})


def _backend_client(backend: _FakeBackend) -> CenApiClient:
    return CenApiClient(KEY, session=backend, sleep=MagicMock(), max_retries=0)  # type: ignore[arg-type]


DAYS = [f"2026-01-{d:02d}" for d in range(1, 11)]


def test_chunked_download_splits_range_and_resumes_from_cache(tmp_path: Path) -> None:
    backend = _FakeBackend({"DEFINITIVO": {d: _day_rows(d) for d in DAYS}})
    client = _backend_client(backend)
    seen: List[ChunkInfo] = []
    rows = client.fetch_cmg_real_range_chunked(
        DAYS[0], DAYS[-1], BAR, chunk_days=4, cache_dir=tmp_path, on_chunk=seen.append
    )
    assert len(rows) == 960
    assert [(c.start, c.end) for c in seen] == [
        ("2026-01-01", "2026-01-04"),
        ("2026-01-05", "2026-01-08"),
        ("2026-01-09", "2026-01-10"),
    ]
    assert len(backend.calls) == 3  # bloque completo en una página corta: sin consulta final vacía
    assert (tmp_path / BAR / "2026-01-01_2026-01-04.json").exists()
    assert KEY not in "".join(p.read_text() for p in tmp_path.rglob("*.json"))

    seen.clear()
    again = client.fetch_cmg_real_range_chunked(
        DAYS[0], DAYS[-1], BAR, chunk_days=4, cache_dir=tmp_path, on_chunk=seen.append
    )
    assert again == rows and len(backend.calls) == 3
    assert all(c.from_cache for c in seen)


def test_interrupted_download_keeps_previous_chunks(tmp_path: Path) -> None:
    backend = _FakeBackend({"DEFINITIVO": {d: _day_rows(d) for d in DAYS}})
    client = _backend_client(backend)
    backend.fail_from = 2
    with pytest.raises(CenApiError, match="502"):
        client.fetch_cmg_real_range_chunked(DAYS[0], DAYS[-1], BAR, chunk_days=5, cache_dir=tmp_path)
    backend.fail_from = None
    backend.calls.clear()
    rows = client.fetch_cmg_real_range_chunked(DAYS[0], DAYS[-1], BAR, chunk_days=5, cache_dir=tmp_path)
    assert len(rows) == 960
    assert [c["startDate"] for c in backend.calls] == ["2026-01-06"]


@pytest.mark.parametrize("content", ["", "{", "[]", "{}", '{"bar_transf": "OTRA"}'])
def test_corrupt_cache_is_downloaded_again(tmp_path: Path, content: str) -> None:
    backend = _FakeBackend({"DEFINITIVO": {DAYS[0]: _day_rows(DAYS[0])}})
    path = chunk_cache_path(tmp_path, BAR, DAYS[0], DAYS[0])
    path.parent.mkdir(parents=True)
    path.write_text(content)
    rows = _backend_client(backend).fetch_cmg_real_range_chunked(DAYS[0], DAYS[0], BAR, cache_dir=tmp_path)
    assert len(rows) == 96 and len(backend.calls) == 1
    assert len(json.loads(path.read_text())["records"]) == 96


def test_preliminary_fallback_never_mixes_types_within_a_day(tmp_path: Path) -> None:
    backend = _FakeBackend(
        {
            "DEFINITIVO": {DAYS[0]: _day_rows(DAYS[0])},
            "PRELIMINAR": {d: _day_rows(d, "REAL-PRE") for d in DAYS[:2]},
        }
    )
    client = _backend_client(backend)
    without = client.fetch_cmg_real_range_chunked(DAYS[0], DAYS[1], BAR)
    assert {r["version"] for r in without} == {"REAL-DEF"}

    def run(**kwargs: Any) -> List[Dict[str, Any]]:
        return client.fetch_cmg_real_range_chunked(
            DAYS[0], DAYS[1], BAR, fallback_preliminar=True, cache_dir=tmp_path, **kwargs
        )

    rows = run()
    assert len(rows) == 192
    assert {(r["fecha"], r["version"]) for r in rows} == {(DAYS[0], "REAL-DEF"), (DAYS[1], "REAL-PRE")}

    # Al publicarse el definitivo, la caché solo se renueva si se pide.
    backend.rows["DEFINITIVO"][DAYS[1]] = _day_rows(DAYS[1])
    assert {r["version"] for r in run()} == {"REAL-DEF", "REAL-PRE"}
    assert {r["version"] for r in run(refresh_preliminary=True)} == {"REAL-DEF"}


def test_incomplete_chunk_is_reported_and_requested_again(tmp_path: Path) -> None:
    backend = _FakeBackend({"DEFINITIVO": {DAYS[0]: _day_rows(DAYS[0], n=90)}})
    client = _backend_client(backend)
    seen: List[ChunkInfo] = []
    client.fetch_cmg_real_range_chunked(DAYS[0], DAYS[0], BAR, cache_dir=tmp_path, on_chunk=seen.append)
    backend.rows["DEFINITIVO"][DAYS[0]] = _day_rows(DAYS[0])
    client.fetch_cmg_real_range_chunked(DAYS[0], DAYS[0], BAR, cache_dir=tmp_path, on_chunk=seen.append)
    assert [c.incomplete_days for c in seen] == [(DAYS[0],), ()]
    assert not seen[1].from_cache


def test_chunk_with_repeated_hour_is_always_paginated_to_the_end() -> None:
    """Las 4 filas de la segunda pasada podrían venir en otra página."""
    day = "2026-04-04"
    backend = _FakeBackend({"DEFINITIVO": {day: _day_rows(day)}})
    _backend_client(backend).fetch_cmg_real_range_chunked(day, day, BAR)
    assert [c["page"] for c in backend.calls] == [0, 1]


def test_incomplete_days_knows_spring_day_has_23_hours() -> None:
    day = "2026-09-06"
    rows = [r for r in _day_rows(day) if r["hra"] != 0]
    assert incomplete_days(rows, day, day) == []
    assert incomplete_days(rows[1:], day, day) == [day]


def test_chunked_rejects_foreign_bar_and_bad_arguments(tmp_path: Path) -> None:
    client = _backend_client(_FakeBackend({"DEFINITIVO": {DAYS[0]: _day_rows(DAYS[0], bar="OTRA")}}))
    with pytest.raises(CenApiError, match="otra barra"):
        client.fetch_cmg_real_range_chunked(DAYS[0], DAYS[0], BAR)
    with pytest.raises(ValueError, match="chunk_days"):
        client.fetch_cmg_real_range_chunked(DAYS[0], DAYS[0], BAR, chunk_days=0)
    escaped = chunk_cache_path(tmp_path, "../../x", "a", "b").resolve()
    assert tmp_path.resolve() in escaped.parents
