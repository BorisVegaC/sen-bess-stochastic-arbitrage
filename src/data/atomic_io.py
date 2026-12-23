"""Escritura atómica de archivos: temporal en la misma carpeta y ``os.replace``."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, Final, List, Mapping, Optional, Tuple

Writer = Callable[[Path], object]
REPLACE_ATTEMPTS: Final[int] = 5  # con esperas de 0.1, 0.2, 0.4 y 0.8 s


def _sibling(path: Path, kind: str) -> Path:
    """Ruta auxiliar en la misma carpeta (mismo volumen) y propia del proceso."""
    return path.with_name(f".{path.name}.{os.getpid()}.{kind}")


def _flush_to_disk(path: Path) -> None:
    """Fuerza la escritura física antes de reemplazar el destino."""
    with open(path, "rb+") as handle:
        os.fsync(handle.fileno())


def _replace(source: Path, target: Path) -> None:
    """``os.replace`` con reintentos: en Windows un antivirus puede retener el archivo un instante."""
    for attempt in range(1, REPLACE_ATTEMPTS + 1):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == REPLACE_ATTEMPTS:
                raise
            time.sleep(0.05 * 2**attempt)


def _discard(path: Optional[Path]) -> None:
    """Borra un auxiliar; si no se puede, queda como resto inofensivo."""
    if path is not None:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def json_writer(payload: Mapping[str, Any]) -> Writer:
    """Serializa ``payload`` de inmediato y devuelve la función que lo escribe.

    Raises:
        ValueError: Si contiene NaN o infinitos, que no son JSON válido.
    """
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    return lambda path: path.write_text(text, encoding="utf-8")


def write_files_atomically(writers: Mapping[Path, Writer]) -> None:
    """Escribe un conjunto de archivos: quedan todos los nuevos o ninguno.

    Primero se escriben completos en temporales; recién entonces se reemplaza
    cada destino. Si un reemplazo falla (en Windows, porque otro programa tiene
    abierto el archivo) se restauran los ya reemplazados.

    Args:
        writers: Destino -> función que escribe su contenido en la ruta dada.

    Raises:
        OSError: No se pudo escribir o reemplazar; los destinos quedan como estaban.
    """
    staged: Dict[Path, Path] = {target: _sibling(target, "tmp") for target in writers}
    replaced: List[Tuple[Path, Optional[Path]]] = []
    try:
        for target, write in writers.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            write(staged[target])
            _flush_to_disk(staged[target])
        for position, (target, temporary) in enumerate(staged.items(), start=1):
            backup: Optional[Path] = None
            try:
                if position < len(staged) and target.exists():  # tras el último ya nada puede fallar
                    backup = _sibling(target, "bak")
                    shutil.copy2(target, backup)
                _replace(temporary, target)
            except OSError:
                _discard(backup)
                raise
            replaced.append((target, backup))
    except BaseException:
        for target, backup in reversed(replaced):
            if backup is None:
                target.unlink(missing_ok=True)
            else:
                _replace(backup, target)
        raise
    finally:
        for temporary in staged.values():
            _discard(temporary)
    for _, backup in replaced:
        _discard(backup)
