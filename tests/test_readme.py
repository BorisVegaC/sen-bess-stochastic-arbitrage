"""El README debe mostrarse bien en GitHub y decir lo mismo que los resultados."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
MAX_IMAGE_BYTES = 400 * 1024


@pytest.fixture(scope="module")
def text() -> str:
    if not README.is_file():
        pytest.skip("copia sin README")
    return README.read_text(encoding="utf-8")


def test_images_are_published_and_light(text: str) -> None:
    images = re.findall(r"!\[(.*?)\]\((.*?)\)", text)
    assert len(images) == 5
    for alternative, target in images:
        path = ROOT / target
        assert alternative and path.is_file() and target.startswith("docs/figures/"), target
        assert path.stat().st_size < MAX_IMAGE_BYTES, target


def test_local_links_and_commands_exist(text: str) -> None:
    links = [target for target in re.findall(r"(?<!!)\[.*?\]\((.*?)\)", text) if not target.startswith("http")]
    scripts = {found.replace("\\", "/") for found in re.findall(r"scripts[\\/]\w+\.py", text)}
    assert links and scripts
    assert [target for target in (*links, *scripts) if not (ROOT / target).exists()] == []
    assert "{{" not in text, "quedó un marcador sin completar"
    assert not re.search(r"[A-Z]:\\Users|/home/|@gmail", text), "quedó una ruta o un dato personal"


def shown(text: str) -> Dict[str, List[str]]:
    """Filas de la tabla de resultados: estrategia -> celdas."""
    lines = [line for line in text.splitlines() if line.startswith("| ") and line.count("|") == 6]
    rows = [line.strip("| ").split(" | ") for line in lines]
    return {row[0].replace("*", ""): [cell.replace("*", "") for cell in row[1:]] for row in rows[1:]}


def number(cell: str) -> float:
    return float(cell.split(" ")[0].replace("−", "-").replace(",", "."))


def test_the_summary_table_matches_the_results(text: str) -> None:
    value, ladder = (ROOT / "results" / name for name in (
        "phase5/f11_comparacion.csv", "phase4b3/informe/i1_economia.csv"))
    if not (value.is_file() and ladder.is_file()):
        pytest.skip("los resultados no se publican")
    npv = pd.read_csv(value).query("regimen == '517d'").set_index(["node", "estrategia"])["vpn_regulado_usd"] / 1e6
    net = pd.read_csv(ladder).query("rrep == 100000").set_index(["node", "model", "lag"])["neto_usd_mw_yr"] / 1e3
    rows, checked = shown(text), 0
    cases = {"sma_7d": ("sma_7d", 0, "sma_7d"), "ensemble": ("ensemble", 0, "ensemble"),
             "CVaR": ("estoc_cvar", 0, None), "1 h de atraso": ("mpc_ar_da", 1, "mpc_1h"),
             "MPC cada 15 min": ("mpc_ar_da", 0, "mpc_15min"), "Techo": ("techo_15min", 0, "techo_15min")}
    for key, (model, lag, strategy) in cases.items():
        cells = next(cells for name, cells in rows.items() if key in name)
        for place, node in enumerate(("P.MONTT_______220", "CRUCERO_______220")):
            assert number(cells[place]) == pytest.approx(net[node, model, lag], abs=0.051), (key, node)
            if strategy:
                assert number(cells[2 + place]) == pytest.approx(npv[node, strategy], abs=0.051), (key, node)
            checked += 1
    assert checked == 12
