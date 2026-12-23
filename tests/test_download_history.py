"""Pruebas de ``scripts/download_history.py``: modo ``--offline``, salidas atómicas y reconciliación.

La caché de prueba la escribe el propio ``CenApiClient`` contra un servidor
simulado, de modo que el formato es el real.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import socket
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest
import requests

from data import atomic_io, cen_api
from data.api_cache import OfflineCacheError, plan_chunks, read_cached_range
from data.atomic_io import json_writer, write_files_atomically
from data.cen_api import CenApiClient, ChunkInfo, chunk_cache_path
from data.cen_loader import load_processed_parquet
from data.schema import TZ_LOCAL
from tests.test_data import API_NODE, _api_records, _phantoms

OTHER = "CRUCERO_______220"
START, END = "2026-09-05", "2026-09-18"  # incluye el inicio de DST del 6-sep (92 cuartos)
ARGS = ["--start", START, "--end", END]
CHUNKS = ("2026-09-05_2026-09-11.json", "2026-09-12_2026-09-18.json")
FIRST = pd.Timestamp("2026-09-05 04:00", tz="UTC")  # 00:00 local
GAP = pd.date_range("2026-09-15 01:30", periods=6, freq="15min", tz="UTC")  # 22:30..23:45 local
Records = List[Dict[str, Any]]


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _by_day(records: Records) -> Dict[str, Records]:
    out: Dict[str, Records] = {}
    for record in records:
        out.setdefault(record["fecha"], []).append(record)
    return out


def _records(node: str = API_NODE, phantom_usd: float = 0.0, omit: Sequence[pd.Timestamp] = tuple(GAP)) -> Records:
    """Dos semanas con filas fantasma; la segunda es PRELIMINAR y tiene un día incompleto."""
    rows = _api_records(START, END, omit_utc=omit) + _phantoms("2026-09-06", usd=phantom_usd)
    return [
        {**row, "barra_transf": node, "version": "REAL-DEF" if row["fecha"] < "2026-09-12" else "REAL-PRE"}
        for row in rows
    ]


class _FakeSession:
    """Servidor simulado: filtra por tipo y fechas, y pagina como la API."""

    def __init__(self, records: Records, status_code: int = 200) -> None:
        self.days = _by_day(records)
        self.status_code = status_code

    def get(self, _: str, params: Dict[str, Any], **__: Any) -> SimpleNamespace:
        version = "REAL-DEF" if params["type"] == "DEFINITIVO" else "REAL-PRE"
        wanted = [day for day in sorted(self.days) if params["startDate"] <= day <= params["endDate"]]
        rows = [row for day in wanted for row in self.days[day] if row["version"] == version]
        first = params["page"] * params["limit"]
        page = rows[first : first + params["limit"]]
        return SimpleNamespace(status_code=self.status_code, json=lambda: {"data": page})


def _fill_cache(cache_dir: Path, records: Records, start: str = START, end: str = END, chunk_days: int = 7) -> Records:
    """Descarga ``records`` con el cliente real desde un servidor simulado."""
    client = CenApiClient("LLAVE-DE-PRUEBA", session=_FakeSession(records))  # type: ignore[arg-type]
    return client.fetch_cmg_real_range_chunked(
        start, end, records[0]["barra_transf"], chunk_days, fallback_preliminar=True, cache_dir=cache_dir
    )


def _write_blocks(cache_dir: Path, records: Records) -> None:
    """Escribe los bloques sin instanciar el cliente (que ``no_network`` prohíbe)."""
    days = _by_day(records)
    for start, end in plan_chunks(dt.date.fromisoformat(START), dt.date.fromisoformat(END), 7):
        rows = [row for day in sorted(days) if start <= day <= end for row in days[day]]
        kind = "DEFINITIVO" if start < "2026-09-12" else "PRELIMINAR"
        path = chunk_cache_path(cache_dir, records[0]["barra_transf"], start, end)
        path.parent.mkdir(parents=True, exist_ok=True)
        block = {
            "bar_transf": records[0]["barra_transf"], "start": start, "end": end,
            "sources": {kind: len(rows)}, "incomplete_days": [], "records": rows,
        }
        path.write_text(json.dumps(block), encoding="utf-8")


@pytest.fixture
def no_wait(monkeypatch: pytest.MonkeyPatch) -> List[float]:
    """Anula las esperas entre reintentos y las registra."""
    waits: List[float] = []
    monkeypatch.setattr(atomic_io.time, "sleep", waits.append)
    return waits


def _snapshot(folder: Path) -> Dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(folder.glob("*"))} if folder.exists() else {}


@pytest.fixture
def history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """El script, con sus carpetas en ``tmp_path``."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "download_history.py"
    spec = importlib.util.spec_from_file_location("download_history", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(module, "PROCESSED_DIR", tmp_path / "processed")
    return module


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Crear el cliente, abrir una sesión o tocar un socket hace fallar la prueba."""

    def forbidden(*_: Any, **__: Any) -> None:
        raise AssertionError("acceso a la red en modo offline")

    monkeypatch.delenv(cen_api.ENV_KEY, raising=False)
    monkeypatch.setattr(cen_api, "_load_env_file", lambda: None)
    monkeypatch.setattr(cen_api.CenApiClient, "__init__", forbidden)
    monkeypatch.setattr(requests.Session, "__init__", forbidden)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)


# ---------------------------------------------------------------------------
# --offline
# ---------------------------------------------------------------------------
@pytest.mark.usefixtures("no_network")
def test_network_trap_detects_the_online_mode(history: ModuleType) -> None:
    """Sin ``--offline`` la trampa salta: las demás pruebas no pasan por casualidad."""
    with pytest.raises(AssertionError, match="acceso a la red"):
        history.main(ARGS)


def test_offline_assembles_preliminary_and_incomplete_chunks_without_network(
    history: ModuleType, request: pytest.FixtureRequest, capsys: pytest.CaptureFixture
) -> None:
    records = _records()
    _fill_cache(history.CACHE_DIR, records)
    request.getfixturevalue("no_network")
    assert history.main(["--offline", "--nodes", API_NODE, *ARGS]) == 0

    folder = history.PROCESSED_DIR
    assert sorted(_snapshot(folder)) == [f"{API_NODE}_{kind}" for kind in ("15min.parquet", "1h.parquet", "audit.json")]
    quarter = load_processed_parquet(folder / f"{API_NODE}_15min.parquet", "15min")
    hourly = load_processed_parquet(folder / f"{API_NODE}_1h.parquet", "1h")
    audit = json.loads((folder / f"{API_NODE}_audit.json").read_text(encoding="utf-8"))
    assert audit["reconciliation"] == {
        "start": START,
        "end": END,
        "total_days": 14,
        "n_chunks": 2,
        "n_chunks_from_cache": 2,
        "n_intervals_15min": 14 * 96 - 4,
        "expected_intervals_15min": 14 * 96 - 4,
        "n_intervals_1h": 14 * 24 - 1,
        "expected_intervals_1h": 14 * 24 - 1,
        "dst_ghosts_dropped": 4,
        "imputed_quarters": 6,
        "imputed_outside_dst_by_day": {"2026-09-14": 6},
        "preliminar_chunks_used": 1,
        "fx_jumps_count": 0,
    }

    # Contraste independiente con los registros crudos: ningún precio observado cambia.
    raw = {(r["fecha"], r["hra"], r["min"]): r for r in records if (r["fecha"], r["hra"]) != ("2026-09-06", 0)}
    local = quarter["timestamp_local"]
    keys = list(zip(local.dt.strftime("%Y-%m-%d"), local.dt.hour, local.dt.minute))
    observed = ~quarter["is_imputed"].to_numpy()
    assert {key for key, seen in zip(keys, observed) if seen} == set(raw)
    for column, field in (("cmg_usd_mwh", "cmg_usd_mwh_"), ("cmg_clp_kwh", "cmg_clp_kwh_")):
        values = quarter[column].to_numpy()[observed]
        np.testing.assert_array_equal(values, [raw[key][field] for key, seen in zip(keys, observed) if seen])
    assert quarter.index[~observed].equals(GAP.rename("timestamp_utc"))
    assert (quarter.loc[GAP, "cmg_usd_mwh"] == quarter.at[GAP[0] - pd.Timedelta(minutes=15), "cmg_usd_mwh"]).all()

    # Cada hora es la media de sus 4 cuartos y hereda la marca de imputación.
    for position in (0, 27, 200, len(hourly) - 1):
        chunk = quarter.iloc[4 * position : 4 * position + 4]
        assert hourly.index[position] == chunk.index[0]
        assert hourly["cmg_usd_mwh"].iloc[position] == pytest.approx(sum(chunk["cmg_usd_mwh"]) / 4, rel=1e-15)
    assert hourly.index[hourly["is_imputed"]].tolist() == [GAP[0].floor("h"), GAP[2]]

    out = capsys.readouterr().out
    assert "fantasma_desc." in out and "RECONCILIACIÓN" in out
    assert "PRELIMINAR 666" in out and "días incompletos: 2026-09-14" in out
    assert "1340 de 1340 esperados en UTC" in out and "335 de 335 esperados en UTC" in out


def test_offline_unblocks_a_run_whose_refresh_gets_http_504(
    history: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """En línea se vuelve a pedir el bloque incompleto; si el servidor cae, la caché basta."""
    command = ["--nodes", API_NODE, *ARGS]
    status = 200

    def client(timeout_s: float) -> CenApiClient:
        session = _FakeSession(_records(), status)
        return CenApiClient("LLAVE", session=session, sleep=lambda _: None, timeout_s=timeout_s)  # type: ignore[arg-type]

    monkeypatch.setattr(history, "CenApiClient", client)
    assert history.main(command) == 0
    online = _snapshot(history.PROCESSED_DIR)
    assert "Bloques: 2 (caché 0, API 2)" in capsys.readouterr().out

    status = 504
    assert history.main(command) == 1
    out = capsys.readouterr().out
    assert "HTTP 504" in out and "agregue --offline" in out
    assert _snapshot(history.PROCESSED_DIR) == online

    assert history.main(["--offline", *command]) == 0
    offline = _snapshot(history.PROCESSED_DIR)
    for name in (f"{API_NODE}_15min.parquet", f"{API_NODE}_1h.parquet"):
        assert offline[name] == online[name]


@pytest.mark.usefixtures("no_network")
def test_offline_lists_every_missing_chunk_and_writes_nothing(
    history: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """Una barra completa tampoco se escribe si a la otra le falta un bloque."""
    history.PROCESSED_DIR.mkdir()
    for name in (f"{API_NODE}_15min.parquet", f"{API_NODE}_1h.parquet", f"{API_NODE}_audit.json"):
        (history.PROCESSED_DIR / name).write_bytes(b"version anterior")
    before = _snapshot(history.PROCESSED_DIR)
    _write_blocks(history.CACHE_DIR, _records())
    _write_blocks(history.CACHE_DIR, _records(OTHER))
    (history.CACHE_DIR / OTHER / CHUNKS[1]).unlink()

    assert history.main(["--offline", "--nodes", API_NODE, OTHER, *ARGS]) == 1
    out = capsys.readouterr().out
    assert "1 de 4 bloques necesarios" in out and f"[  2/2] {CHUNKS[1]}: no existe" in out
    assert OTHER in out and f"  {API_NODE}\n" not in out and CHUNKS[0] not in out
    assert _snapshot(history.PROCESSED_DIR) == before

    assert history.main(["--offline", "--nodes", OTHER, "--start", START, "--end", "2026-10-02"]) == 1
    listed = [line for line in capsys.readouterr().out.splitlines() if ".json: no existe" in line]
    assert [line.split("] ")[1].split(":")[0] for line in listed] == [
        CHUNKS[1],
        "2026-09-19_2026-09-25.json",
        "2026-09-26_2026-10-02.json",
    ]


@pytest.mark.usefixtures("no_network")
@pytest.mark.parametrize(
    "damage, reason",
    [
        (lambda block: "{", "ilegible: JSONDecodeError"),
        (lambda block: "[]", "ilegible: TypeError"),
        (lambda block: json.dumps({**block, "records": []}), "sin registros"),
        (lambda block: json.dumps({**block, "records": block["records"][:-1]}), "no coincide con la declarada"),
        (lambda block: json.dumps({**block, "bar_transf": OTHER}), "otra barra o a otras fechas"),
        (
            lambda block: json.dumps({**block, "records": [{**r, "fecha": "2025-01-01"} for r in block["records"]]}),
            "registros de otra barra o de otras fechas",
        ),
    ],
)
def test_offline_treats_unusable_chunk_as_missing(
    history: ModuleType, capsys: pytest.CaptureFixture, damage: Callable[[Dict[str, Any]], str], reason: str
) -> None:
    _write_blocks(history.CACHE_DIR, _records())
    path = history.CACHE_DIR / API_NODE / CHUNKS[1]
    path.write_text(damage(json.loads(path.read_text(encoding="utf-8"))), encoding="utf-8")
    assert history.main(["--offline", "--nodes", API_NODE, *ARGS]) == 1
    out = capsys.readouterr().out
    assert f"{CHUNKS[1]}: " in out and reason in out
    assert not history.PROCESSED_DIR.exists()


@pytest.mark.parametrize("flag", ["--only-definitive", "--refresh-preliminary"])
def test_offline_rejects_contradictory_flags(history: ModuleType, flag: str) -> None:
    with pytest.raises(SystemExit) as info:
        history.parse_args(["--offline", flag])
    assert info.value.code == 2


@pytest.mark.parametrize("bad", ["-1", "nan", "inf"])
def test_max_gap_hours_must_be_finite(history: ModuleType, bad: str) -> None:
    with pytest.raises(SystemExit):
        history.parse_args([f"--max-gap-hours={bad}"])


# ---------------------------------------------------------------------------
# Lector de caché
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("chunk_days", [1, 4, 7, 14, 30])
def test_offline_partition_matches_the_client(tmp_path: Path, chunk_days: int) -> None:
    """Si el cliente cambiara su partición o su formato, esta prueba lo detecta."""
    downloaded = _fill_cache(tmp_path, _records(), chunk_days=chunk_days)
    start, end = dt.date.fromisoformat(START), dt.date.fromisoformat(END)
    expected = {chunk_cache_path(tmp_path, API_NODE, a, b) for a, b in plan_chunks(start, end, chunk_days)}
    assert set(tmp_path.rglob("*.json")) == expected
    seen: List[ChunkInfo] = []
    assert read_cached_range(API_NODE, start, end, chunk_days, tmp_path, seen.append) == downloaded
    assert all(info.from_cache and info.total == len(expected) for info in seen)
    assert [info.number for info in seen] == list(range(1, len(expected) + 1))
    assert sum(info.n_records for info in seen) == len(downloaded)


def test_plan_chunks_full_history_and_invalid_arguments(tmp_path: Path) -> None:
    chunks = plan_chunks(dt.date(2024, 7, 15), dt.date(2026, 12, 20), 7)
    assert len(chunks) == 127
    assert (chunks[0], chunks[119], chunks[126]) == (
        ("2024-07-15", "2024-07-21"),
        ("2026-10-26", "2026-11-01"),
        ("2026-12-14", "2026-12-20"),
    )
    with pytest.raises(ValueError, match="chunk_days"):
        plan_chunks(dt.date(2026, 1, 1), dt.date(2026, 1, 2), 0)
    with pytest.raises(ValueError, match="posterior"):
        plan_chunks(dt.date(2026, 1, 2), dt.date(2026, 1, 1), 7)
    with pytest.raises(OfflineCacheError, match="2 bloque") as info:
        read_cached_range(API_NODE, dt.date(2026, 1, 1), dt.date(2026, 1, 8), 7, tmp_path)
    assert [problem.number for problem in info.value.problems] == [1, 2]


# ---------------------------------------------------------------------------
# Corridas fallidas: nada previo se toca
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "records, message, has_audit",
    [
        (lambda: _records(phantom_usd=12.5), "hora local inexistente", False),
        (lambda: _records(omit=[*GAP, GAP[0] - pd.Timedelta(minutes=15)]), "superan max_gap=1.5 h", True),
        (lambda: _records(omit=[FIRST]), "inicio de la serie: faltan 1 cuartos", True),
        (  # el bloque existe, pero sin ningún registro del primer día
            lambda: _records(omit=pd.date_range(FIRST, periods=96, freq="15min")),
            "inicio de la serie: faltan 96 cuartos (24 h) desde 2026-09-05 00:00",
            True,
        ),
    ],
)
def test_failed_run_keeps_previous_outputs(
    history: ModuleType,
    capsys: pytest.CaptureFixture,
    records: Callable[[], Records],
    message: str,
    has_audit: bool,
) -> None:
    command = ["--offline", "--nodes", API_NODE, *ARGS]
    _write_blocks(history.CACHE_DIR, _records())
    assert history.main(command) == 0
    before = _snapshot(history.PROCESSED_DIR)

    _write_blocks(history.CACHE_DIR, records())
    capsys.readouterr()
    assert history.main(command) == 1
    assert message in capsys.readouterr().out
    after = _snapshot(history.PROCESSED_DIR)
    failed = after.pop(f"{API_NODE}_audit_failed.json", None)
    assert after == before and (failed is not None) == has_audit

    # Al corregirse, la auditoría fallida desaparece.
    _write_blocks(history.CACHE_DIR, _records())
    assert history.main(command) == 0
    assert _snapshot(history.PROCESSED_DIR) == before


def test_max_gap_hours_is_configurable(history: ModuleType) -> None:
    _write_blocks(history.CACHE_DIR, _records(omit=[*GAP, GAP[0] - pd.Timedelta(minutes=15)]))
    command = ["--offline", "--nodes", API_NODE, *ARGS]
    assert history.main(command) == 1
    assert history.main([*command, "--max-gap-hours", "1.75"]) == 0
    audit = json.loads((history.PROCESSED_DIR / f"{API_NODE}_audit.json").read_text(encoding="utf-8"))
    assert audit["reconciliation"]["imputed_quarters"] == 7 and audit["max_gap_impute_hours"] == 1.75


@pytest.mark.usefixtures("no_wait")
def test_locked_output_rolls_back_the_whole_set(
    history: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """En Windows un Parquet abierto por otro programa no se puede reemplazar."""
    command = ["--offline", "--nodes", API_NODE, *ARGS]
    _write_blocks(history.CACHE_DIR, _records())
    assert history.main(command) == 0
    before = _snapshot(history.PROCESSED_DIR)

    _write_blocks(history.CACHE_DIR, _records(omit=[]))  # sin hueco: los tres archivos cambiarían
    real_replace = os.replace

    def locked(source: Any, target: Any) -> None:
        if Path(target).name.endswith("_1h.parquet") and Path(source).name.endswith(".tmp"):
            raise PermissionError(13, "El proceso no tiene acceso al archivo")
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", locked)
    assert history.main(command) == 1
    assert "No se pudo escribir (PermissionError" in capsys.readouterr().out
    assert _snapshot(history.PROCESSED_DIR) == before

    monkeypatch.setattr(os, "replace", real_replace)
    assert history.main(command) == 0
    after = _snapshot(history.PROCESSED_DIR)
    assert after.keys() == before.keys() and all(after[name] != before[name] for name in before)


def test_reconcile_rejects_inconsistent_tables(history: ModuleType) -> None:
    args = history.parse_args(ARGS)
    _write_blocks(history.CACHE_DIR, _records())
    records = read_cached_range(API_NODE, args.start, args.end, 7, history.CACHE_DIR)
    quarter, audit = history.api_records_to_canonical_df(records, max_gap_impute_hours=1.5)
    hourly = history.resample_15min_to_hourly(quarter)
    audit["fx_implicit"] = None
    assert history.reconcile(quarter, hourly, audit, [], args)["fx_jumps_count"] is None

    wrong_mean, wrong_flag = hourly.copy(), hourly.copy()
    wrong_mean.iloc[5, wrong_mean.columns.get_loc("cmg_usd_mwh")] += 1e-6
    wrong_flag["is_imputed"] = False
    longer = history.parse_args(["--start", START, "--end", "2026-09-19"])
    for tables, bad_audit, bad_args, message in (
        ((quarter, wrong_mean), audit, args, "media de los 4 cuartos"),
        ((quarter, wrong_flag), audit, args, "imputación horaria"),
        ((quarter, hourly), {**audit, "n_records": audit["n_records"] + 1}, args, "contabilizados"),
        ((quarter, hourly), audit, longer, "cuartos frente al calendario"),
    ):
        with pytest.raises(ValueError, match=message):
            history.reconcile(*tables, bad_audit, [], bad_args)


# ---------------------------------------------------------------------------
# Escritura atómica
# ---------------------------------------------------------------------------
def test_momentary_lock_is_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_wait: List[float]) -> None:
    """Un antivirus puede retener el archivo recién escrito por unos instantes."""
    real_replace, failures = os.replace, [PermissionError(13, "en uso")] * 3

    def sometimes(source: Any, target: Any) -> None:
        if failures:
            raise failures.pop()
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", sometimes)
    write_files_atomically({tmp_path / "a.txt": lambda path: path.write_text("nuevo")})
    assert (tmp_path / "a.txt").read_text() == "nuevo" and no_wait == pytest.approx([0.1, 0.2, 0.4])


@pytest.mark.usefixtures("no_wait")
def test_atomic_write_is_all_or_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old, new, last = tmp_path / "a.txt", tmp_path / "sub" / "b.txt", tmp_path / "c.txt"
    old.write_text("previo")
    writers = {path: (lambda target: target.write_text("nuevo")) for path in (old, new, last)}

    def failing(target: Path) -> None:
        target.write_text("a medias")
        raise RuntimeError("falla")

    with pytest.raises(RuntimeError):
        write_files_atomically({**writers, last: failing})
    assert old.read_text() == "previo" and not new.exists() and not last.exists()

    real_replace = os.replace

    def locked(source: Any, target: Any) -> None:
        if Path(target) == last:
            raise PermissionError(13, "archivo en uso")
        real_replace(source, target)

    monkeypatch.setattr(os, "replace", locked)
    with pytest.raises(PermissionError):
        write_files_atomically(writers)
    assert old.read_text() == "previo" and not new.exists() and not last.exists()

    monkeypatch.setattr(os, "replace", real_replace)
    write_files_atomically(writers)
    assert {p.read_text() for p in (old, new, last)} == {"nuevo"}
    assert sorted(p.name for p in tmp_path.rglob("*") if p.is_file()) == ["a.txt", "b.txt", "c.txt"]  # sin restos


def test_json_writer_rejects_invalid_json_before_touching_disk() -> None:
    with pytest.raises(ValueError):
        json_writer({"x": float("inf")})


# ---------------------------------------------------------------------------
# Histórico completo
# ---------------------------------------------------------------------------
SPRING_DAYS = ("2024-09-08", "2025-09-07", "2026-09-06")
MISSING: Dict[str, Tuple[int, ...]] = {  # cuartos ausentes, como los verificados en la API
    "2026-10-30": (9, 22, 36, 53, 54, 55, 56),
    "2026-10-31": (12, 36, 90, 91, 92, 93, 94, 95),
    "2026-12-14": (5, 28, 29, 30, 31, 50, 72, 73, 74),
}


def _full_history() -> Tuple[Records, Dict[str, float]]:
    """889 días con las rarezas verificadas, incluido el FX invertido de 2024."""
    records: Records = []
    usd_by_day: Dict[str, float] = {}
    for i, day in enumerate(pd.date_range("2024-07-15", "2026-12-20", freq="D").strftime("%Y-%m-%d")):
        inverted = day <= "2024-11-25" and day != "2024-09-08"
        fx = 1e6 / 940.0 if inverted else 940.0
        usd_by_day[day] = 20.0 + i / 10
        for q in range(96):
            if q in MISSING.get(day, ()):
                continue
            usd = 0.0 if day in SPRING_DAYS and q < 4 else usd_by_day[day] + q
            stamp = f"{day} {q // 4:02d}"
            records.append(
                {
                    "barra_transf": API_NODE, "id_info": None, "barra_info": None, "cmg_usd_mwh_": usd,
                    "cmg_clp_kwh_": usd * fx / 1000.0, "fecha": day, "hra": q // 4, "min": 15 * (q % 4),
                    "fecha_hora": f"{stamp}:00", "fecha_minuto": f"{stamp}:{15 * (q % 4):02d}",
                    "version": "REAL-DEF" if day < "2026-12-14" else "REAL-PRE",
                }
            )
    return records, usd_by_day


def test_offline_full_history_matches_the_calendar(
    history: ModuleType, request: pytest.FixtureRequest, capsys: pytest.CaptureFixture
) -> None:
    """2024-07-15 a 2026-12-20: 889 días, 127 bloques, 85340 cuartos y 21335 horas."""
    records, usd_by_day = _full_history()
    _fill_cache(history.CACHE_DIR, records, "2024-07-15", "2026-12-20")
    request.getfixturevalue("no_network")
    assert history.main(["--offline", "--nodes", API_NODE]) == 0  # rango por defecto

    audit = json.loads((history.PROCESSED_DIR / f"{API_NODE}_audit.json").read_text(encoding="utf-8"))
    summary = audit["reconciliation"]
    assert (summary["total_days"], summary["n_chunks"]) == (889, 127)
    assert summary["n_intervals_15min"] == summary["expected_intervals_15min"] == 85_340
    assert summary["n_intervals_1h"] == summary["expected_intervals_1h"] == 21_335
    assert summary["dst_ghosts_dropped"] == 12 and summary["preliminar_chunks_used"] == 1
    assert summary["imputed_outside_dst_by_day"] == {day: len(quarters) for day, quarters in MISSING.items()}
    assert summary["imputed_quarters"] == 24 + 8  # más las dos horas repetidas de otoño
    assert [j["date"] for j in audit["fx_implicit"]["jumps"]] == ["2024-09-08", "2024-09-09", "2024-11-26"]
    assert [(d["api_rows"], d["phantom_rows_dropped"]) for d in audit["dst_days"]] == [
        (96, 4), (96, 0), (96, 4), (96, 0), (96, 4)
    ]

    df = load_processed_parquet(history.PROCESSED_DIR / f"{API_NODE}_15min.parquet", "15min")
    local = df["timestamp_local"]
    position = local.dt.hour * 4 + local.dt.minute // 15
    expected = local.dt.strftime("%Y-%m-%d").map(usd_by_day) + position
    observed = ~df["is_imputed"]
    pd.testing.assert_series_equal(df.loc[observed, "cmg_usd_mwh"], expected[observed], check_names=False)
    sizes = local.dt.strftime("%Y-%m-%d").value_counts()
    assert {day: int(n) for day, n in sizes.items() if n != 96} == {
        **{day: 92 for day in SPRING_DAYS}, "2025-04-05": 100, "2026-04-04": 100
    }
    assert str(local.iloc[0].tz) == TZ_LOCAL
    assert "85340 de 85340 esperados en UTC" in capsys.readouterr().out
