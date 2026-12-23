"""Descarga una muestra pequeña de la API SIP v4 para inspeccionar esquemas.

Uso, desde la raíz del repo::

    python scripts/fetch_sample.py [--bar "QUILLOTA______220"] [--days-back 2]

Guarda los JSON crudos en ``data/raw/`` y nunca imprime la ``user_key``. Los
endpoints programados y v3 son opcionales: si el servidor falla, se informa
sin afectar el código de salida.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Final, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

ROOT: Final[Path] = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from data.cen_api import (  # noqa: E402
    CMG_REAL_TYPES,
    CenApiClient,
    CenApiError,
    Record,
    parse_online_8b_payload,
)

RAW_DIR: Final[Path] = ROOT / "data" / "raw"
SAMPLE_LIMIT: Final[int] = 100
DEFAULT_BAR: Final[str] = "QUILLOTA______220"
FALLBACK_DAYS_BACK: Final[Tuple[int, ...]] = (10, 40, 75)


def save_json(client: CenApiClient, name: str, content: Any) -> None:
    """Guarda ``content`` en ``data/raw/<name>.json`` sin credenciales."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{name}.json"
    path.write_text(client.redact(json.dumps(content, ensure_ascii=False, indent=2)), encoding="utf-8")
    print(f"Archivo:   {path.relative_to(ROOT)}")


def save_and_report(client: CenApiClient, name: str, records: List[Record]) -> None:
    """Guarda los registros e imprime conteo, llaves y tres ejemplos."""
    print(f"\n=== {name} ===")
    print(f"Registros: {len(records)}")
    if not records:
        print("Sin datos; no se guarda archivo.")
        return
    save_json(client, name, records)
    print(f"Llaves:    {list(records[0])}")
    for row in records[:3]:
        print("  " + client.redact(json.dumps(row, ensure_ascii=False)))


def sample_online_8b(client: CenApiClient, today: dt.date) -> bool:
    """Descarga y resume ``online-8b``; devuelve si tuvo éxito."""
    name = f"cmg_online_8b_{today}"
    print(f"\n=== {name} ===")
    try:
        payload = client.fetch_online_8b_payload()
        table = parse_online_8b_payload(payload)
    except CenApiError as exc:
        print(f"[ERROR] {exc}")
        return False
    print(f"Registros: {len(table)} valores en {table['node'].nunique()} barras")
    save_json(client, name, payload)
    print(f"Llaves:    {list(payload)}")
    print(f"Publicado (UTC): {table.attrs['published_utc']}")
    if table.empty:
        return True
    latest = table.groupby("node", sort=False).tail(1)
    print("Último valor por barra. Huso sin confirmar: la columna UTC debería coincidir con el")
    print("reloj de Chile si el CEN codifica hora local como UTC (repetir a otra hora del día):")
    for row in latest.itertuples(index=False):
        print(
            f"  {row.node:<24}UTC {row.timestamp_utc:%Y-%m-%d %H:%M}"
            f"   local {row.timestamp_local:%H:%M %z}{row.valor:>12.2f}"
        )
    return True


def find_real_window(
    client: CenApiClient, today: dt.date, days_back: int, bar: str
) -> Optional[Tuple[str, dt.date, List[Record]]]:
    """Ventana de 2 días más reciente con CMg real: ``DEFINITIVO`` y luego ``PRELIMINAR``."""
    for offset in (days_back, *(d for d in FALLBACK_DAYS_BACK if d > days_back)):
        start = today - dt.timedelta(days=offset)
        end = start + dt.timedelta(days=1)
        for kind in CMG_REAL_TYPES:
            rows = client.fetch_cmg_real(
                start, end, bar_transf=bar, cmg_type=kind, limit=SAMPLE_LIMIT, sample_pages=1
            )
            print(f"CMg real {kind} {start} a {end}: {len(rows)} registros en la primera página")
            if rows:
                return kind, start, rows
    return None


def sample_cmg_real(client: CenApiClient, today: dt.date, days_back: int, bar: str) -> bool:
    """Descarga y resume CMg real de ``bar``; devuelve si tuvo éxito."""
    print(f"\n--- CMg real, barra {bar} ---")
    try:
        found = find_real_window(client, today, days_back, bar)
    except CenApiError as exc:
        print(f"[ERROR] {exc}")
        return False
    if found is None:
        print("Sin CMg real en las ventanas probadas; revise --bar o use un --days-back mayor.")
        return False
    kind, start, rows = found
    save_and_report(client, f"cmg_real_{kind.lower()}_{start}", rows)
    return True


def sample_optional(client: CenApiClient, today: dt.date) -> bool:
    """Prueba los endpoints opcionales; solo falla ante errores del cliente (p. ej. 403)."""
    fetchers: Dict[str, Callable[[], List[Record]]] = {
        "cmg_programado_pcp": lambda: client.fetch_cmg_programado_pcp(
            today, today, limit=SAMPLE_LIMIT, sample_pages=1
        ),
        "cmg_programado_pid": lambda: client.fetch_cmg_programado_pid(
            today, today, limit=SAMPLE_LIMIT, sample_pages=1
        ),
        "cmg_programado_hourly": lambda: client.fetch_cmg_programado_hourly(
            today, limit=SAMPLE_LIMIT, sample_pages=1
        ),
        "cmg_programado_v3": lambda: client.fetch_cmg_programado_v3(
            today, today, limit=SAMPLE_LIMIT, sample_pages=1
        ),
    }
    ok = True
    print("\n--- Endpoints opcionales ---")
    for name, fetch in fetchers.items():
        try:
            rows = client.fetch_optional(fetch)
        except CenApiError as exc:
            print(f"[ERROR] {exc}")
            ok = False
            continue
        if rows is None:
            print(f"[OPCIONAL] {name}: no disponible en el servidor.")
        else:
            save_and_report(client, f"{name}_{today}", rows)
    return ok


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    """Interpreta los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(description="Muestra de esquemas de la API SIP v4 del CEN.")
    parser.add_argument("--bar", default=DEFAULT_BAR, help="Valor exacto de barra_transf.")
    parser.add_argument(
        "--days-back", type=int, default=2, help="Inicio de la ventana de CMg real, en días atrás."
    )
    args = parser.parse_args(argv)
    if args.days_back < 1:
        parser.error("--days-back debe ser >= 1.")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Ejecuta la exploración; devuelve 0 si lo obligatorio respondió."""
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="[%(levelname)s] %(message)s")
    try:
        client = CenApiClient()
        optional_client = CenApiClient(max_retries=1)
    except CenApiError as exc:
        print(f"[ERROR] {exc}")
        return 2
    today = dt.datetime.now(ZoneInfo("America/Santiago")).date()
    results = {
        "online_8b": sample_online_8b(client, today),
        "cmg_real": sample_cmg_real(client, today, args.days_back, args.bar),
        "opcionales": sample_optional(optional_client, today),
    }
    failures = [name for name, ok in results.items() if not ok]
    print("\n" + (f"Terminado con fallas: {failures}" if failures else "Terminado sin errores."))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
