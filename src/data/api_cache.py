"""Lectura sin red de los bloques que ``CenApiClient`` dejó en caché.

A diferencia de la descarga, que vuelve a pedir los bloques con días
incompletos, aquí se usan tal como están: preliminares e incompletos incluidos.
Los huecos los juzga después ``api_records_to_canonical_df``. Este módulo no
crea el cliente HTTP, no requiere llave y nunca escribe.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from data.cen_api import ChunkInfo, Record, chunk_cache_path, incomplete_days


@dataclass(frozen=True)
class ChunkProblem:
    """Bloque necesario que no se puede usar.

    Attributes:
        number: Posición del bloque (desde 1).
        total: Cantidad de bloques del rango.
        path: Archivo esperado.
        reason: Motivo, legible.
    """

    number: int
    total: int
    path: Path
    reason: str


class OfflineCacheError(ValueError):
    """La caché no contiene todos los bloques del rango.

    Attributes:
        problems: Todos los bloques faltantes o inutilizables.
    """

    def __init__(self, problems: Sequence[ChunkProblem]) -> None:
        names = ", ".join(f"{p.path.name} ({p.reason})" for p in problems)
        super().__init__(f"{len(problems)} bloque(s) no disponibles en caché: {names}.")
        self.problems: Tuple[ChunkProblem, ...] = tuple(problems)


def plan_chunks(start: dt.date, end: dt.date, chunk_days: int) -> List[Tuple[str, str]]:
    """Bloques ``(inicio, fin)`` de ``[start, end]``, con la misma partición de la descarga.

    Raises:
        ValueError: Rango invertido o ``chunk_days < 1``.
    """
    if chunk_days < 1:
        raise ValueError("chunk_days debe ser >= 1.")
    if start > end:
        raise ValueError(f"start ({start}) es posterior a end ({end}).")
    step = dt.timedelta(days=chunk_days)
    firsts = [start + i * step for i in range((end - start).days // chunk_days + 1)]
    return [
        (first.isoformat(), min(first + step - dt.timedelta(days=1), end).isoformat()) for first in firsts
    ]


def _load_chunk(path: Path, bar: str, start: str, end: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """Lee y valida un bloque; devuelve ``(bloque, "")`` o ``(None, motivo)``."""
    try:
        block = json.loads(path.read_text(encoding="utf-8"))
        if (block["bar_transf"], block["start"], block["end"]) != (bar, start, end):
            return None, "corresponde a otra barra o a otras fechas"
        records, sources = block["records"], block["sources"]
        if not records:
            return None, "sin registros"
        if sum(sources.values()) != len(records):
            return None, "la cantidad de registros no coincide con la declarada"
        if any(row["barra_transf"] != bar or not start <= row["fecha"] <= end for row in records):
            return None, "contiene registros de otra barra o de otras fechas"
    except FileNotFoundError:
        return None, "no existe"
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return None, f"ilegible: {type(exc).__name__}"
    return block, ""


def read_cached_range(
    bar_transf: str,
    start: dt.date,
    end: dt.date,
    chunk_days: int,
    cache_dir: Path,
    on_chunk: Optional[Callable[[ChunkInfo], None]] = None,
) -> List[Record]:
    """Registros cacheados de ``[start, end]``, en orden de bloque.

    Args:
        bar_transf: Barra exacta.
        start: Primer día local.
        end: Último día local (inclusive).
        chunk_days: Días por bloque; debe ser el mismo de la descarga.
        cache_dir: Carpeta de caché.
        on_chunk: Aviso tras cada bloque utilizable, igual que en la descarga.

    Raises:
        OfflineCacheError: Algún bloque falta o no es utilizable; los lista todos.
    """
    chunks = plan_chunks(start, end, chunk_days)
    records: List[Record] = []
    problems: List[ChunkProblem] = []
    for number, (first, last) in enumerate(chunks, start=1):
        path = chunk_cache_path(cache_dir, bar_transf, first, last)
        block, reason = _load_chunk(path, bar_transf, first, last)
        if block is None:
            problems.append(ChunkProblem(number, len(chunks), path, reason))
            continue
        records.extend(block["records"])
        if on_chunk is not None:
            on_chunk(
                ChunkInfo(
                    number=number,
                    total=len(chunks),
                    start=first,
                    end=last,
                    n_records=len(block["records"]),
                    sources=dict(block["sources"]),
                    incomplete_days=tuple(incomplete_days(block["records"], first, last)),
                    from_cache=True,
                )
            )
    if problems:
        raise OfflineCacheError(problems)
    return records
