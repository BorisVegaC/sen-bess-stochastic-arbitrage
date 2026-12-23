"""Pruebas del módulo ``src/data``: esquema, vista causal, cargadores y diagnóstico."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

from data.cen_loader import (
    DataGapError,
    _parse_number,
    api_records_to_canonical_df,
    audit_dst_rows,
    clean_and_reindex_utc,
    find_gaps,
    load_cen_tsv,
    load_generic_tabular,
    load_processed_parquet,
    resample_15min_to_hourly,
    save_processed_parquet,
)
from data.diagnostics import (
    autocorrelation,
    compute_market_diagnostics,
    format_diagnostics_report,
    format_resolution_comparison,
    fx_implicit_quality,
    intraday_spreads,
)
from data.schema import (
    HOUR,
    TZ_LOCAL,
    CausalPriceView,
    SchemaValidationError,
    assemble_canonical_df,
    dst_transition_days,
    validate_canonical_df,
)

HEADER = "Fecha\tHora\tBarra\tCMg [USD/MWh]\tEstado"
NODE = "Quillota220"
OTHER_NODE = "Polpaico220"


# ---------------------------------------------------------------------------
# Utilidades de prueba
# ---------------------------------------------------------------------------
def _fmt(value: float, decimal: str = ",") -> str:
    return f"{value:.1f}".replace(".", decimal)


def _tsv_rows(
    node: str,
    days: Sequence[Tuple[str, Sequence[int]]],
    base: float = 100.0,
    decimal: str = ",",
    status: str = "R",
) -> Tuple[List[str], np.ndarray]:
    """Genera filas TSV y los valores esperados (``base + 0.5*i`` en orden de archivo)."""
    lines: List[str] = []
    i = 0
    for date, horas in days:
        for h in horas:
            lines.append(f"{date}\t{h}\t{node}\t{_fmt(base + 0.5 * i, decimal)}\t{status}")
            i += 1
    return lines, base + 0.5 * np.arange(i)


def _write(path: Path, lines: Sequence[str], header: str = HEADER) -> Path:
    path.write_text("\n".join([header, *lines]) + "\n", encoding="utf-8")
    return path


def _fall_file(tmp_path: Path) -> Tuple[Path, np.ndarray]:
    """3 días: 24 h (3-abr), 25 h (4-abr, fin de DST) y 24 h (5-abr); más otra barra."""
    days = [
        ("2026-04-03", range(1, 25)),
        ("2026-04-04", range(1, 26)),
        ("2026-04-05", range(1, 25)),
    ]
    lines, expected = _tsv_rows(NODE, days)
    noise, _ = _tsv_rows(OTHER_NODE, days, base=900.0)
    mixed = [x for pair in zip(lines, noise) for x in pair] + lines[len(noise):]
    return _write(tmp_path / "fall.tsv", mixed), expected


def _spring_file(tmp_path: Path) -> Tuple[Path, np.ndarray]:
    """3 días: 24 h (5-sep), 23 h (6-sep, inicio de DST) y 24 h (7-sep)."""
    days = [
        ("2026-09-05", range(1, 25)),
        ("2026-09-06", range(1, 24)),
        ("2026-09-07", range(1, 25)),
    ]
    lines, expected = _tsv_rows(NODE, days)
    return _write(tmp_path / "spring.tsv", lines), expected


def _make_df(n: int = 48, start: str = "2025-07-01 04:00", node: str = NODE) -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq="h", tz="UTC")
    return assemble_canonical_df(idx, node, np.linspace(10.0, 100.0, n), "P", False)


def _profile_df(
    days: int,
    start: str = "2025-07-01 04:00",
    profile: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Perfil diario por hora local (julio: UTC-4 sin DST, medianoche local = 04:00Z)."""
    prof = _default_profile() if profile is None else profile
    idx = pd.date_range(start, periods=24 * days, freq="h", tz="UTC")
    return assemble_canonical_df(idx, NODE, np.tile(prof, days), "R", False)


def _default_profile() -> np.ndarray:
    p = np.full(24, 80.0)
    p[10], p[16] = 40.0, 30.0
    p[11:16] = 0.0  # 5 horas solares en cero
    p[17] = 90.0
    p[18:23] = 150.0
    p[20] = 180.0
    p[23] = 120.0
    return p


# ---------------------------------------------------------------------------
# Cargador TSV del CEN: cambios de hora
# ---------------------------------------------------------------------------
def test_tsv_fall_back_25_hour_day(tmp_path: Path) -> None:
    path, expected = _fall_file(tmp_path)
    df = load_cen_tsv(path, NODE)

    # Horas UTC exactas: 24 + 25 + 24 = 73, sin duplicados, estrictamente crecientes.
    ref = pd.date_range("2026-04-03 03:00", periods=73, freq="h", tz="UTC")
    assert len(df) == 73
    assert df.index.equals(ref.rename("timestamp_utc"))
    assert df.index.is_unique and df.index.is_monotonic_increasing
    assert bool(((df.index[1:] - df.index[:-1]) == HOUR).all())
    assert (df.index[-1] - df.index[0]) / HOUR == 72

    # Exactamente una hora repetida, la segunda pasada de las 23:00 del 4-abr.
    flagged = df[df["is_dst_repeated_hour"]]
    assert len(flagged) == 1
    assert flagged.index[0] == pd.Timestamp("2026-04-05 03:00", tz="UTC")
    wall = pd.Timestamp("2026-04-04 23:00")  # reloj de pared, ambos pases idénticos
    assert flagged["timestamp_local"].iloc[0].tz_localize(None) == wall
    assert flagged["timestamp_local"].iloc[0].utcoffset() == pd.Timedelta(hours=-4)
    first_pass = df.loc[pd.Timestamp("2026-04-05 02:00", tz="UTC")]
    assert first_pass["timestamp_local"].tz_localize(None) == wall
    assert first_pass["timestamp_local"].utcoffset() == pd.Timedelta(hours=-3)
    assert not first_pass["is_dst_repeated_hour"]

    # hora=25 va a la segunda pasada: los valores siguen el orden del archivo.
    np.testing.assert_allclose(df["cmg_usd_mwh"].to_numpy(), expected)
    assert (df["cmg_status"] == "R").all() and (df["node"] == NODE).all()
    validate_canonical_df(df)


def test_tsv_spring_forward_23_hour_day(tmp_path: Path) -> None:
    path, expected = _spring_file(tmp_path)
    df = load_cen_tsv(path, NODE)

    ref = pd.date_range("2026-09-05 04:00", periods=71, freq="h", tz="UTC")
    assert len(df) == 71  # 24 + 23 + 24: sin perder ni duplicar registros
    assert df.index.equals(ref.rename("timestamp_utc"))
    assert bool(((df.index[1:] - df.index[:-1]) == HOUR).all())
    assert not df["is_dst_repeated_hour"].any()
    # El 6-sep arranca a las 01:00 local (la 00:00 no existe).
    assert df["timestamp_local"].iloc[24] == pd.Timestamp("2026-09-06 01:00", tz=TZ_LOCAL)
    assert df["timestamp_local"].iloc[24 + 22] == pd.Timestamp("2026-09-06 23:00", tz=TZ_LOCAL)
    np.testing.assert_allclose(df["cmg_usd_mwh"].to_numpy(), expected)
    validate_canonical_df(df)


def test_tsv_repeated_hour_written_as_hora_24_twice(tmp_path: Path) -> None:
    """Formato alternativo: hora 24 repetida; se resuelve por orden de aparición."""
    seq_path, expected = _fall_file(tmp_path)
    seq = load_cen_tsv(seq_path, NODE)
    days = [
        ("2026-04-03", list(range(1, 25))),
        ("2026-04-04", list(range(1, 25)) + [24]),
        ("2026-04-05", list(range(1, 25))),
    ]
    lines, _ = _tsv_rows(NODE, days)
    alt = load_cen_tsv(_write(tmp_path / "alt.tsv", lines), NODE)
    assert alt.index.equals(seq.index)
    assert alt["is_dst_repeated_hour"].sum() == 1
    np.testing.assert_allclose(alt["cmg_usd_mwh"].to_numpy(), expected)


def test_tsv_ambiguous_and_nonexistent_hours_raise(tmp_path: Path) -> None:
    only_one_pass = _tsv_rows(NODE, [("2026-04-04", range(1, 25))])[0]
    with pytest.raises(ValueError, match="ambigua"):
        load_cen_tsv(_write(tmp_path / "a.tsv", only_one_pass), NODE)
    spring_24 = _tsv_rows(NODE, [("2026-09-06", range(1, 25))])[0]
    with pytest.raises(ValueError, match="inexistente"):
        load_cen_tsv(_write(tmp_path / "b.tsv", spring_24), NODE)


def test_tsv_duplicates_raise_or_resolve(tmp_path: Path) -> None:
    lines, _ = _tsv_rows(NODE, [("2026-06-10", range(1, 25))])
    lines.append(lines[5])  # (fecha, hora) repetida en un día normal
    path = _write(tmp_path / "dup.tsv", lines)
    with pytest.raises(ValueError, match="duplicados"):
        load_cen_tsv(path, NODE)
    df = load_cen_tsv(path, NODE, on_duplicates="last")
    assert len(df) == 24 and df.index.is_unique


def test_tsv_decimal_formats_and_node_filter(tmp_path: Path) -> None:
    lines, expected = _tsv_rows(NODE, [("10/06/2026", range(1, 25))], decimal=".")
    df = load_cen_tsv(_write(tmp_path / "dot.tsv", lines), NODE)
    np.testing.assert_allclose(df["cmg_usd_mwh"].to_numpy(), expected)
    assert df.index[0] == pd.Timestamp("2026-06-10 04:00", tz="UTC")  # fecha dd/mm/aaaa, UTC-4
    with pytest.raises(ValueError, match="no encontrado"):
        load_cen_tsv(tmp_path / "dot.tsv", "NodoInexistente")


@pytest.mark.parametrize(
    "token, decimal, expected",
    [
        ("12,5", None, 12.5),
        ("12.5", None, 12.5),
        ("1.234,56", None, 1234.56),
        ("1,234.56", None, 1234.56),
        ("-3,25", ",", -3.25),
        ("1.234", ".", 1.234),
        ("1.234", ",", 1234.0),
    ],
)
def test_parse_number(token: str, decimal: Optional[str], expected: float) -> None:
    assert _parse_number(token, decimal) == pytest.approx(expected)


def test_tsv_invalid_status_maps_to_unknown(tmp_path: Path) -> None:
    lines, _ = _tsv_rows(NODE, [("2026-06-10", range(1, 25))])
    lines[0] = lines[0].rsplit("\t", 1)[0] + "\tX"
    lines[1] = lines[1].rsplit("\t", 1)[0] + "\tp"
    df = load_cen_tsv(_write(tmp_path / "st.tsv", lines), NODE)
    assert df["cmg_status"].iloc[0] == "UNKNOWN"
    assert df["cmg_status"].iloc[1] == "P"


# ---------------------------------------------------------------------------
# Cargador genérico
# ---------------------------------------------------------------------------
def _local_naive_frame() -> Tuple[pd.DataFrame, pd.DatetimeIndex]:
    utc = pd.date_range("2026-04-04 23:00", periods=8, freq="h", tz="UTC")  # cruza fin de DST
    local = utc.tz_convert(TZ_LOCAL).tz_localize(None)
    frame = pd.DataFrame({"fecha_hora": local, "cmg": np.arange(8) * 1.5 + 10.0})
    return frame, utc


def test_generic_csv_infers_repeated_hour(tmp_path: Path) -> None:
    frame, utc = _local_naive_frame()
    path = tmp_path / "hist.csv"
    frame.to_csv(path, index=False)
    df = load_generic_tabular(path, "fecha_hora", "cmg", NODE, cmg_status="R")
    assert df.index.equals(utc.rename("timestamp_utc"))
    assert df["is_dst_repeated_hour"].sum() == 1
    assert (df["cmg_status"] == "R").all()
    validate_canonical_df(df)


def test_generic_excel(tmp_path: Path) -> None:
    pytest.importorskip("openpyxl")
    frame, utc = _local_naive_frame()
    path = tmp_path / "hist.xlsx"
    frame.to_excel(path, index=False, sheet_name="Datos")
    df = load_generic_tabular(path, "fecha_hora", "cmg", NODE, sheet_name="Datos")
    assert df.index.equals(utc.rename("timestamp_utc"))
    np.testing.assert_allclose(df["cmg_usd_mwh"].to_numpy(), frame["cmg"].to_numpy())


def test_generic_duplicates_and_bad_inputs(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {"t": ["2026-06-01 00:00", "2026-06-01 01:00", "2026-06-01 01:00"], "c": ["1,5", "2,5", "3,5"]}
    )
    path = tmp_path / "d.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicados"):
        load_generic_tabular(path, "t", "c", NODE)
    mean_df = load_generic_tabular(path, "t", "c", NODE, on_duplicates="mean")
    assert mean_df["cmg_usd_mwh"].tolist() == [1.5, 3.0]
    with pytest.raises(ValueError, match="no existe"):
        load_generic_tabular(path, "t", "falta", NODE)
    with pytest.raises(ValueError, match="Extensión"):
        load_generic_tabular(tmp_path / "x.json", "t", "c", NODE)


# ---------------------------------------------------------------------------
# Limpieza y reindexado
# ---------------------------------------------------------------------------
def test_clean_ffill_imputes_short_gap_only() -> None:
    df = _make_df(24)
    holed = df.drop(df.index[[5, 6]])
    clean, audit = clean_and_reindex_utc(holed, max_gap_impute_hours=3)
    validate_canonical_df(clean)
    assert len(clean) == 24
    assert clean["is_imputed"].sum() == 2
    assert clean["is_imputed"].iloc[[5, 6]].all()
    assert (clean["cmg_usd_mwh"].iloc[[5, 6]] == df["cmg_usd_mwh"].iloc[4]).all()  # ffill causal
    assert (clean["cmg_status"].iloc[[5, 6]] == "UNKNOWN").all()
    assert audit["n_imputed_hours"] == 2 and audit["n_gaps"] == 1 and audit["gaps"][0]["imputed"]
    # Las observaciones originales no cambian.
    orig = clean.drop(clean.index[[5, 6]])
    np.testing.assert_allclose(orig["cmg_usd_mwh"].to_numpy(), holed["cmg_usd_mwh"].to_numpy())


def test_clean_linear_method_interpolates() -> None:
    df = _make_df(10)
    holed = df.drop(df.index[[3, 4]])
    clean, _ = clean_and_reindex_utc(holed, method="linear")
    np.testing.assert_allclose(clean["cmg_usd_mwh"].to_numpy(), df["cmg_usd_mwh"].to_numpy())


def test_clean_large_gap_raises_or_reports() -> None:
    df = _make_df(48)
    holed = df.drop(df.index[10:15])  # hueco de 5 h > 3 h
    with pytest.raises(ValueError, match="huecos"):
        clean_and_reindex_utc(holed, max_gap_impute_hours=3)
    out, audit = clean_and_reindex_utc(holed, max_gap_impute_hours=3, on_large_gap="report")
    assert audit["n_large_gaps"] == 1 and audit["n_imputed_hours"] == 0
    assert audit["gaps"][0]["n_hours"] == 5 and not audit["gaps"][0]["imputed"]
    assert out["cmg_usd_mwh"].iloc[10:15].isna().all()  # no se inventan datos
    assert not out["is_imputed"].any()
    with pytest.raises(SchemaValidationError, match="NaN"):
        validate_canonical_df(out)


def test_clean_rejects_bad_input() -> None:
    df = _make_df(10)
    with pytest.raises(ValueError):
        clean_and_reindex_utc(pd.concat([df, df.iloc[[3]]]))
    two_nodes = df.copy()
    two_nodes.loc[two_nodes.index[:3], "node"] = "Otro"
    with pytest.raises(ValueError, match="único nodo"):
        clean_and_reindex_utc(two_nodes)
    with pytest.raises(ValueError):
        clean_and_reindex_utc(df, max_gap_impute_hours=-1)


def test_find_gaps() -> None:
    idx = pd.date_range("2025-01-01", periods=10, freq="h", tz="UTC").delete([2, 3, 7])
    gaps = find_gaps(idx)
    assert [g["n_hours"] for g in gaps] == [2, 1]
    assert gaps[0]["start"] == pd.Timestamp("2025-01-01 02:00", tz="UTC")
    assert gaps[0]["end"] == pd.Timestamp("2025-01-01 03:00", tz="UTC")


def test_parquet_roundtrip_and_validation(tmp_path: Path) -> None:
    path, _ = _fall_file(tmp_path)
    df = load_cen_tsv(path, NODE)
    out = tmp_path / "processed" / "cmg_quillota.parquet"
    save_processed_parquet(df, out)
    loaded = load_processed_parquet(out)
    assert loaded.index.equals(df.index)
    assert loaded.index.freq is not None
    for col in ("cmg_usd_mwh", "cmg_status", "node", "is_dst_repeated_hour", "is_post_jul2024_regime", "is_imputed"):
        assert loaded[col].tolist() == df[col].tolist()
    assert (pd.DatetimeIndex(loaded["timestamp_local"]).tz_convert("UTC") == loaded.index).all()

    bad = df.drop(df.index[5])
    bad_path = tmp_path / "bad.parquet"
    with pytest.raises(SchemaValidationError):
        save_processed_parquet(bad, bad_path)
    assert not bad_path.exists()
    bad.to_parquet(bad_path)  # escrito a mano, sin validación
    with pytest.raises(SchemaValidationError):
        load_processed_parquet(bad_path)


# ---------------------------------------------------------------------------
# validate_canonical_df
# ---------------------------------------------------------------------------
def test_validate_accepts_valid_df() -> None:
    validate_canonical_df(_make_df())


def test_validate_rejects_gap() -> None:
    df = _make_df()
    with pytest.raises(SchemaValidationError, match="Salto"):
        validate_canonical_df(df.drop(df.index[10]))


def test_validate_rejects_non_utc_and_naive_index() -> None:
    df = _make_df()
    local = df.copy()
    local.index = local.index.tz_convert(TZ_LOCAL).rename("timestamp_utc")
    with pytest.raises(SchemaValidationError, match="UTC"):
        validate_canonical_df(local)
    naive = df.copy()
    naive.index = naive.index.tz_localize(None).rename("timestamp_utc")
    with pytest.raises(SchemaValidationError, match="UTC"):
        validate_canonical_df(naive)
    with pytest.raises(SchemaValidationError, match="DatetimeIndex"):
        validate_canonical_df(df.reset_index(drop=True))


def test_validate_rejects_duplicates_and_unsorted() -> None:
    df = _make_df()
    with pytest.raises(SchemaValidationError, match="duplicados"):
        validate_canonical_df(pd.concat([df, df.iloc[[7]]]).sort_index())
    shuffled = df.iloc[::-1]
    with pytest.raises(SchemaValidationError, match="creciente"):
        validate_canonical_df(shuffled)


def test_validate_rejects_nan_inf_and_bad_dtype() -> None:
    df = _make_df()
    nan_df = df.copy()
    nan_df.iloc[3, nan_df.columns.get_loc("cmg_usd_mwh")] = np.nan
    with pytest.raises(SchemaValidationError, match="NaN"):
        validate_canonical_df(nan_df)
    inf_df = df.copy()
    inf_df.iloc[3, inf_df.columns.get_loc("cmg_usd_mwh")] = np.inf
    with pytest.raises(SchemaValidationError, match="infinitos"):
        validate_canonical_df(inf_df)
    f32 = df.copy()
    f32["cmg_usd_mwh"] = f32["cmg_usd_mwh"].astype(np.float32)
    with pytest.raises(SchemaValidationError, match="float64"):
        validate_canonical_df(f32)
    int_flag = df.copy()
    int_flag["is_imputed"] = int_flag["is_imputed"].astype(int)
    with pytest.raises(SchemaValidationError, match="bool"):
        validate_canonical_df(int_flag)


def test_validate_rejects_missing_columns_status_and_incoherent_flags() -> None:
    df = _make_df()
    with pytest.raises(SchemaValidationError, match="Faltan columnas"):
        validate_canonical_df(df.drop(columns=["node"]))
    bad_status = df.copy()
    bad_status["cmg_status"] = "Z"
    with pytest.raises(SchemaValidationError, match="cmg_status"):
        validate_canonical_df(bad_status)
    bad_dst = df.copy()
    bad_dst.iloc[4, bad_dst.columns.get_loc("is_dst_repeated_hour")] = True
    with pytest.raises(SchemaValidationError, match="is_dst_repeated_hour"):
        validate_canonical_df(bad_dst)
    bad_regime = df.copy()
    bad_regime["is_post_jul2024_regime"] = False
    with pytest.raises(SchemaValidationError, match="is_post_jul2024_regime"):
        validate_canonical_df(bad_regime)
    bad_local = df.copy()
    bad_local["timestamp_local"] = bad_local["timestamp_local"] + HOUR
    with pytest.raises(SchemaValidationError, match="timestamp_local"):
        validate_canonical_df(bad_local)


# ---------------------------------------------------------------------------
# CausalPriceView
# ---------------------------------------------------------------------------
def test_causal_view_never_returns_t_or_future() -> None:
    df = _make_df(100)
    view = CausalPriceView(df)
    for k in (1, 2, 17, 50, 99):
        t = df.index[k]
        hist = view.history_until(t)
        assert len(hist) == k
        assert hist.index.max() == t - HOUR
        assert (hist.index <= t - HOUR).all()
        assert t not in hist.index
        np.testing.assert_array_equal(hist.to_numpy(), df["cmg_usd_mwh"].iloc[:k].to_numpy())


def test_causal_view_boundaries_and_timezone() -> None:
    df = _make_df(24)
    view = CausalPriceView(df)
    assert view.history_until(df.index[0]).empty
    assert len(view.history_until(df.index[-1] + 10 * HOUR)) == 24
    t = df.index[10]
    same = view.history_until(t.tz_convert(TZ_LOCAL))
    pd.testing.assert_series_equal(same, view.history_until(t))
    with pytest.raises(ValueError, match="tz-aware"):
        view.history_until(pd.Timestamp("2025-07-01 12:00"))
    assert len(view.history_window(t, 4)) == 4
    assert view.history_window(t, 4).index.max() == t - HOUR


def test_causal_view_ignores_changes_at_or_after_t() -> None:
    df = _make_df(72)
    t = df.index[40]
    tampered = df.copy()
    tampered.loc[tampered.index >= t, "cmg_usd_mwh"] = 1e9  # futuro manipulado
    clean_hist = CausalPriceView(df).history_until(t)
    tampered_hist = CausalPriceView(tampered).history_until(t)
    pd.testing.assert_series_equal(clean_hist, tampered_hist)
    assert tampered_hist.max() < 1e9
    # No trivial: avanzar una hora sí incorpora el precio de t.
    assert CausalPriceView(tampered).history_until(t + HOUR).iloc[-1] == 1e9


def test_causal_view_is_isolated_from_source_and_outputs() -> None:
    df = _make_df(48)
    view = CausalPriceView(df)
    t = df.index[30]
    before = view.history_until(t).copy()
    df["cmg_usd_mwh"] = -1.0  # mutar la fuente después de construir la vista
    out = view.history_until(t)
    pd.testing.assert_series_equal(before, out)
    out.iloc[:] = 123.0  # mutar el resultado
    pd.testing.assert_series_equal(before, view.history_until(t))


def test_causal_view_accepts_series_and_validates() -> None:
    df = _make_df(24)
    assert len(CausalPriceView(df["cmg_usd_mwh"]).history_until(df.index[5])) == 5
    with pytest.raises(SchemaValidationError):
        CausalPriceView(df.drop(df.index[3]))


# ---------------------------------------------------------------------------
# Diagnósticos
# ---------------------------------------------------------------------------
def test_diagnostics_zero_fraction_spread_and_acf_exact() -> None:
    days = 30
    df = _profile_df(days)
    stats = compute_market_diagnostics(df)
    prof = _default_profile()

    assert stats["n_hours"] == 24 * days
    assert stats["zero_fraction"] == pytest.approx(5 / 24)  # 11:00-15:59 local en cero
    assert stats["negative_fraction"] == 0.0
    assert stats["imputation_rate"] == 0.0
    assert stats["mean"] == pytest.approx(prof.mean())
    # Spread = max(18-23h)=180 - min(10-16h)=0 en los 30 días.
    assert stats["intraday_spread"]["n_days"] == days
    assert stats["intraday_spread"]["mean"] == pytest.approx(180.0)
    assert stats["intraday_spread"]["p90"] == pytest.approx(180.0)
    # Serie periódica de 24 h con ciclos completos: r_k = (n - k) / n para k múltiplo de 24.
    n = 24 * days
    assert stats["autocorrelation"]["lag_24"] == pytest.approx((days - 1) / days)
    assert stats["autocorrelation"]["lag_48"] == pytest.approx((n - 48) / n)
    assert stats["autocorrelation"]["lag_168"] == pytest.approx((n - 168) / n)
    assert -1.0 <= stats["autocorrelation"]["lag_1"] <= 1.0
    assert stats["regime_breakdown"] is None  # solo tramo post 2024-07-15
    q = stats["quantiles"]
    assert q["p05"] == pytest.approx(np.quantile(df["cmg_usd_mwh"], 0.05))
    assert q["p99"] == pytest.approx(np.quantile(df["cmg_usd_mwh"], 0.99))


def test_diagnostics_spread_mean_and_p90_across_days() -> None:
    days = 10
    parts = []
    for i in range(days):
        prof = _default_profile()
        prof[18:24] = 90.0
        prof[20] = 100.0 + 10.0 * i  # peak diario creciente, mínimo solar = 0
        parts.append(prof)
    idx = pd.date_range("2025-07-01 04:00", periods=24 * days, freq="h", tz="UTC")
    df = assemble_canonical_df(idx, NODE, np.concatenate(parts), "R", False)
    expected = 100.0 + 10.0 * np.arange(days)
    spreads = intraday_spreads(df)
    np.testing.assert_allclose(spreads.to_numpy(), expected)
    stats = compute_market_diagnostics(df)
    assert stats["intraday_spread"]["mean"] == pytest.approx(145.0)
    assert stats["intraday_spread"]["p90"] == pytest.approx(np.percentile(expected, 90))
    assert stats["intraday_spread"]["p90"] == pytest.approx(181.0)


def test_diagnostics_regime_flag_2024_07_15() -> None:
    # 10 días locales: 10-14 jul (pre) y 15-19 jul (post); julio = UTC-4.
    idx = pd.date_range("2024-07-10 04:00", periods=240, freq="h", tz="UTC")
    values = np.concatenate([np.full(120, 100.0), np.tile(_default_profile(), 5)])
    df = assemble_canonical_df(idx, NODE, values, "R", False)

    first_post = df[df["is_post_jul2024_regime"]].index[0]
    assert df.loc[first_post, "timestamp_local"] == pd.Timestamp("2024-07-15 00:00", tz=TZ_LOCAL)
    # La regla usa la fecha local: 2024-07-15 00:00 UTC (= 14-jul 20:00 local) sigue en "pre".
    assert not df.loc[pd.Timestamp("2024-07-15 00:00", tz="UTC"), "is_post_jul2024_regime"]

    stats = compute_market_diagnostics(df)
    bd = stats["regime_breakdown"]
    assert bd is not None
    assert bd["pre"]["n_hours"] == 120 and bd["post"]["n_hours"] == 120
    assert bd["pre"]["mean"] == pytest.approx(100.0)
    assert bd["pre"]["zero_fraction"] == 0.0
    assert bd["post"]["zero_fraction"] == pytest.approx(5 / 24)
    assert bd["post"]["mean"] == pytest.approx(_default_profile().mean())
    assert bd["post"]["intraday_spread"]["mean"] == pytest.approx(180.0)
    assert bd["pre"]["intraday_spread"]["mean"] == pytest.approx(0.0)
    assert stats["regime_cutoff"] == "2024-07-15"


def test_diagnostics_counts_negative_and_imputed() -> None:
    idx = pd.date_range("2025-07-01 04:00", periods=240, freq="h", tz="UTC")
    values = np.full(240, 50.0)
    values[:12] = 0.0
    values[12:18] = -5.0
    imputed = np.zeros(240, dtype=bool)
    imputed[100:106] = True
    df = assemble_canonical_df(idx, NODE, values, "R", imputed)
    stats = compute_market_diagnostics(df)
    assert stats["zero_fraction"] == pytest.approx(18 / 240)  # incluye negativas
    assert stats["negative_fraction"] == pytest.approx(6 / 240)
    assert stats["n_imputed"] == 6
    assert stats["imputation_rate"] == pytest.approx(6 / 240)


def test_autocorrelation_edge_cases() -> None:
    x = np.arange(10, dtype=float)
    assert np.isnan(autocorrelation(x, 10))
    assert np.isnan(autocorrelation(np.ones(10), 1))
    with pytest.raises(ValueError):
        autocorrelation(x, 0)


def test_diagnostics_rejects_non_canonical_and_formats_report() -> None:
    df = _profile_df(10)
    with pytest.raises(SchemaValidationError):
        compute_market_diagnostics(df.drop(df.index[3]))
    report = format_diagnostics_report(compute_market_diagnostics(df))
    assert NODE in report and "Horas totales" in report and "no aplica" in report
    idx = pd.date_range("2024-07-10 04:00", periods=240, freq="h", tz="UTC")
    both = assemble_canonical_df(idx, NODE, np.tile(_default_profile(), 10), "R", False)
    report2 = format_diagnostics_report(compute_market_diagnostics(both))
    assert "pre" in report2 and "post" in report2 and "Spread p90" in report2


# ---------------------------------------------------------------------------
# Fase 2.6: API v4 de 15 minutos
# ---------------------------------------------------------------------------
API_NODE = "P.MONTT_______220"
QUARTER = pd.Timedelta(minutes=15)
FALL_SECOND_PASS = pd.date_range("2026-04-05 03:00", periods=4, freq="15min", tz="UTC")


def _api_records(
    start: str, end: str, omit_utc: Sequence[pd.Timestamp] = (), version: str = "REAL-DEF"
) -> List[Dict[str, Any]]:
    """Registros con el esquema real para los días locales ``[start, end]``; CMg = 0, 1, 2..."""
    first = pd.Timestamp(start).tz_localize(TZ_LOCAL, nonexistent="shift_forward").tz_convert("UTC")
    last = (pd.Timestamp(end) + pd.Timedelta(days=1)).tz_localize(TZ_LOCAL).tz_convert("UTC")
    omitted = set(omit_utc)
    out: List[Dict[str, Any]] = []
    for i, ts in enumerate(pd.date_range(first, last, freq="15min", inclusive="left")):
        if ts in omitted:
            continue
        local = ts.tz_convert(TZ_LOCAL)
        out.append(
            {
                "barra_transf": API_NODE,
                "id_info": None,
                "barra_info": None,
                "cmg_usd_mwh_": float(i),
                "cmg_clp_kwh_": i * 0.9,
                "fecha": f"{local:%Y-%m-%d}",
                "hra": local.hour,
                "min": local.minute,
                "fecha_hora": f"{local:%Y-%m-%d %H}:00",
                "fecha_minuto": f"{local:%Y-%m-%d %H:%M}",
                "version": version,
            }
        )
    return out


def _quarter_df(n: int = 96, start: str = "2025-07-01 04:00") -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq="15min", tz="UTC")
    return assemble_canonical_df(idx, API_NODE, np.arange(n, dtype=float), "R", False)


def test_api_records_basic_mapping_with_null_info_fields() -> None:
    df, audit = api_records_to_canonical_df(_api_records("2026-06-10", "2026-06-11"))
    validate_canonical_df(df, expected_freq="15min")
    assert len(df) == 192
    assert df.index[0] == pd.Timestamp("2026-06-10 04:00", tz="UTC")
    assert (df["node"] == API_NODE).all()
    np.testing.assert_array_equal(df["cmg_usd_mwh"].to_numpy(), np.arange(192.0))
    np.testing.assert_allclose(df["cmg_clp_kwh"].to_numpy(), np.arange(192) * 0.9)
    assert (df["version"] == "REAL-DEF").all() and (df["cmg_status"] == "R").all()
    assert audit["n_imputed_intervals"] == 0 and audit["dst_days"] == []


@pytest.mark.parametrize(
    "version, status", [("REAL-DEF", "R"), ("REAL-PRE", "P"), ("EN LINEA", "E"), ("OTRA", "UNKNOWN")]
)
def test_api_version_maps_to_status(version: str, status: str) -> None:
    df, _ = api_records_to_canonical_df(_api_records("2026-06-10", "2026-06-10", version=version))
    assert set(df["cmg_status"]) == {status} and set(df["version"]) == {version}


@pytest.mark.parametrize("grouped_by_pass", [True, False])
def test_api_fall_transition_with_both_passes(grouped_by_pass: bool) -> None:
    records = _api_records("2026-04-04", "2026-04-05")
    if not grouped_by_pass:  # 23:00, 23:00, 23:15, 23:15, ...
        records.sort(key=lambda r: r["fecha_hora"])
    df, audit = api_records_to_canonical_df(records)
    assert len(df) == 100 + 96
    np.testing.assert_array_equal(df["cmg_usd_mwh"].to_numpy(), np.arange(196.0))
    assert df.index[df["is_dst_repeated_hour"]].equals(FALL_SECOND_PASS.rename("timestamp_utc"))
    assert not df["is_imputed"].any()
    assert audit["dst_repeated_hour"][0]["resolution"] == "both_passes"
    assert audit["dst_days"][0]["api_rows"] == 100 and audit["dst_days"][0]["rows_hra_23"] == 8


@pytest.mark.parametrize("end", ["2026-04-04", "2026-04-05"])  # también si el rango termina ese día
def test_api_fall_transition_with_omitted_hour(end: str) -> None:
    records = _api_records("2026-04-04", end, omit_utc=list(FALL_SECOND_PASS))
    with pytest.raises(DataGapError, match="hora repetida") as info:
        api_records_to_canonical_df(records)
    assert info.value.audit["dst_missing"][0]["n_intervals"] == 4
    assert not info.value.audit["dst_missing"][0]["imputed"]

    df, audit = api_records_to_canonical_df(records, dst_missing_policy="ffill")
    validate_canonical_df(df, expected_freq="15min")
    assert df.index[df["is_imputed"]].equals(FALL_SECOND_PASS.rename("timestamp_utc"))
    imputed = df.loc[FALL_SECOND_PASS]
    assert (imputed["cmg_usd_mwh"] == df["cmg_usd_mwh"].loc[FALL_SECOND_PASS[0] - QUARTER]).all()
    assert imputed["is_dst_repeated_hour"].all()
    assert set(imputed["version"]) == {"IMPUTED"} and set(imputed["cmg_status"]) == {"UNKNOWN"}
    assert audit["n_imputed_intervals"] == 4 and audit["gaps"] == []
    assert audit["dst_repeated_hour"][0]["resolution"] == "single_pass_assumed_first"
    row = audit["dst_days"][0]
    assert (row["expected_rows"], row["api_rows"], row["difference"]) == (100, 96, -4)


def test_api_partial_repeated_hour_is_rejected() -> None:
    records = _api_records("2026-04-04", "2026-04-04", omit_utc=[FALL_SECOND_PASS[2]])
    with pytest.raises(ValueError, match="incompleta"):
        api_records_to_canonical_df(records, dst_missing_policy="ffill")


def test_api_spring_transition_and_nonexistent_hour() -> None:
    records = _api_records("2026-09-05", "2026-09-07")
    df, audit = api_records_to_canonical_df(records)
    assert len(df) == 96 + 92 + 96
    assert not df["is_dst_repeated_hour"].any()
    assert audit["dst_days"][0]["expected_rows"] == audit["dst_days"][0]["api_rows"] == 92
    ghost = {**records[96], "hra": 0, "fecha_hora": "2026-09-06 00:00", "fecha_minuto": "2026-09-06 00:00"}
    with pytest.raises(ValueError, match="inexistente"):
        api_records_to_canonical_df([*records, ghost])
    assert audit_dst_rows([*records, ghost])[0]["rows_hra_0"] == 1


def test_api_ordinary_gap_needs_explicit_permission() -> None:
    gap = pd.date_range("2026-06-10 12:00", periods=6, freq="15min", tz="UTC")
    records = _api_records("2026-06-10", "2026-06-10", omit_utc=list(gap))
    with pytest.raises(DataGapError, match="fuera de DST") as info:
        api_records_to_canonical_df(records, dst_missing_policy="ffill")
    assert info.value.audit["gaps"][0]["n_hours"] == 1.5
    with pytest.raises(DataGapError):
        api_records_to_canonical_df(records, max_gap_impute_hours=1.0)
    df, audit = api_records_to_canonical_df(records, max_gap_impute_hours=1.5)
    assert df["is_imputed"].sum() == 6 and audit["gaps"][0]["imputed"]


def test_api_null_price_counts_as_gap() -> None:
    records = _api_records("2026-06-10", "2026-06-10")
    records[10]["cmg_usd_mwh_"] = None
    with pytest.raises(DataGapError) as info:
        api_records_to_canonical_df(records)
    assert info.value.audit["n_null_cmg"] == 1


def test_api_duplicates_identical_dropped_conflicting_rejected() -> None:
    records = _api_records("2026-06-10", "2026-06-10")
    df, audit = api_records_to_canonical_df([*records, dict(records[5])])
    assert len(df) == 96 and audit["n_exact_duplicates_dropped"] == 1
    with pytest.raises(ValueError, match="contradictorios"):
        api_records_to_canonical_df([*records, {**records[5], "cmg_usd_mwh_": 999.0}])


def test_api_rejects_malformed_records() -> None:
    records = _api_records("2026-06-10", "2026-06-10")
    with pytest.raises(ValueError, match="No hay registros"):
        api_records_to_canonical_df([])
    with pytest.raises(ValueError, match="Faltan llaves"):
        api_records_to_canonical_df([{"fecha": "2026-06-10"}])
    with pytest.raises(ValueError, match="única barra"):
        api_records_to_canonical_df(records, "CRUCERO_______220")
    with pytest.raises(ValueError, match="única barra"):
        api_records_to_canonical_df([*records, {**records[0], "barra_transf": "OTRA"}])
    for field, bad in (("hra", 24), ("min", 5)):
        with pytest.raises(ValueError, match="Se esperaba"):
            api_records_to_canonical_df([{**records[0], field: bad}])
    with pytest.raises(ValueError, match="fecha_hora"):
        api_records_to_canonical_df([{**records[0], "fecha_hora": "2026-06-10 07:00"}])


def test_api_real_timestamp_fields() -> None:
    """``fecha_hora`` viene truncada a la hora; ``fecha_minuto`` lleva los minutos."""
    records = _api_records("2026-04-01", "2026-04-01")
    assert [r["fecha_hora"] for r in records[:4]] == ["2026-04-01 00:00"] * 4
    assert [r["fecha_minuto"][-5:] for r in records[:4]] == ["00:00", "00:15", "00:30", "00:45"]
    df, _ = api_records_to_canonical_df(records)
    assert len(df) == 96


@pytest.mark.parametrize("missing", [None, "absent"])
def test_api_fecha_minuto_is_optional(missing: Optional[str]) -> None:
    records = _api_records("2026-06-10", "2026-06-10")
    for record in records:
        if missing is None:
            record["fecha_minuto"] = None
        else:
            del record["fecha_minuto"]
    df, _ = api_records_to_canonical_df(records)
    assert len(df) == 96


@pytest.mark.parametrize(
    "field, value",
    [
        ("fecha_hora", "2026-06-10 00:15"),  # con minutos: ya no es el formato de la API
        ("fecha_hora", "2026-06-10 01:00"),
        ("fecha_hora", "sin formato"),
        ("fecha_minuto", "2026-06-10 00:00"),
        ("fecha_minuto", "2026-06-11 00:15"),
        ("fecha_minuto", "sin formato"),
    ],
)
def test_api_rejects_inconsistent_stamps(field: str, value: str) -> None:
    records = _api_records("2026-06-10", "2026-06-10")
    records[1][field] = value  # intervalo 00:15
    with pytest.raises(ValueError, match=f"1 registros con '{field}'"):
        api_records_to_canonical_df(records)


def test_dst_transition_days() -> None:
    days = dst_transition_days(pd.Timestamp("2024-07-15"), pd.Timestamp("2026-12-20"))
    assert {d.isoformat(): h for d, h in days.items()} == {
        "2024-09-08": 23,
        "2025-04-05": 25,
        "2025-09-07": 23,
        "2026-04-04": 25,
        "2026-09-06": 23,
    }


# ---------------------------------------------------------------------------
# Esquema y vista causal en 15 minutos
# ---------------------------------------------------------------------------
def test_validate_checks_requested_frequency() -> None:
    quarter, hourly = _quarter_df(), _make_df()
    validate_canonical_df(quarter, expected_freq="15min")
    with pytest.raises(SchemaValidationError, match="Salto distinto de 1h"):
        validate_canonical_df(quarter)
    with pytest.raises(SchemaValidationError, match="Salto distinto de 15min"):
        validate_canonical_df(hourly, expected_freq="15min")
    with pytest.raises(SchemaValidationError, match="Salto"):
        validate_canonical_df(quarter.drop(quarter.index[7]), expected_freq="15min")
    with pytest.raises(SchemaValidationError, match="alineado"):
        validate_canonical_df(_quarter_df(start="2025-07-01 04:05"), expected_freq="15min")
    with pytest.raises(ValueError, match="Frecuencia"):
        validate_canonical_df(quarter, expected_freq="5min")  # type: ignore[arg-type]


def test_validate_optional_columns() -> None:
    df = _quarter_df()
    df["version"], df["cmg_clp_kwh"] = "REAL-DEF", 1.0
    df.iloc[0, df.columns.get_loc("cmg_clp_kwh")] = np.nan
    validate_canonical_df(df, expected_freq="15min")
    with pytest.raises(SchemaValidationError, match="cmg_clp_kwh"):
        validate_canonical_df(df.assign(cmg_clp_kwh=np.inf), expected_freq="15min")
    with pytest.raises(SchemaValidationError, match="version"):
        validate_canonical_df(df.assign(version=1), expected_freq="15min")


def test_causal_view_15min_has_no_look_ahead() -> None:
    df = _quarter_df(400)
    view = CausalPriceView(df, freq="15min")
    for k in (1, 2, 3, 4, 5, 137, 399):
        t = df.index[k]
        hist = view.history_until(t)
        assert len(hist) == k and hist.index.max() == t - QUARTER
        tampered = df.copy()
        tampered.loc[tampered.index >= t, "cmg_usd_mwh"] = 1e9
        pd.testing.assert_series_equal(hist, CausalPriceView(tampered, freq="15min").history_until(t))
    # Entre cuartos, el intervalo en curso todavía no se conoce.
    t = df.index[8]
    assert view.history_until(t + pd.Timedelta(minutes=14)).index.max() == t - QUARTER
    assert view.history_until(t + QUARTER).index.max() == t
    window = view.history_window(df.index[100], 2)
    assert len(window) == 8 and window.index.max() == df.index[99]


def test_causal_view_requires_matching_frequency() -> None:
    with pytest.raises(SchemaValidationError):
        CausalPriceView(_quarter_df())
    with pytest.raises(SchemaValidationError):
        CausalPriceView(_make_df()["cmg_usd_mwh"], freq="15min")


# ---------------------------------------------------------------------------
# Remuestreo 15 min -> 1 h
# ---------------------------------------------------------------------------
def test_resample_averages_and_propagates_imputation() -> None:
    records = _api_records("2026-04-04", "2026-04-05", omit_utc=list(FALL_SECOND_PASS))
    df, _ = api_records_to_canonical_df(records, dst_missing_policy="ffill")
    hourly = resample_15min_to_hourly(df)
    validate_canonical_df(hourly)
    assert len(hourly) == 25 + 24
    assert hourly["cmg_usd_mwh"].iloc[0] == 1.5  # (0+1+2+3)/4, etiqueta = inicio de la hora
    assert hourly.index[0] == df.index[0]
    assert hourly.index[hourly["is_imputed"]].tolist() == [FALL_SECOND_PASS[0]]
    assert hourly["is_dst_repeated_hour"].sum() == 1
    assert hourly["cmg_usd_mwh"].mean() == pytest.approx(df["cmg_usd_mwh"].mean())


@pytest.mark.parametrize("quarter", [0, 1, 2, 3])
def test_resample_one_imputed_quarter_flags_only_its_hour(quarter: int) -> None:
    df = _quarter_df(12)
    df["version"] = "REAL-DEF"
    row = 4 + quarter
    df.iloc[row, df.columns.get_loc("is_imputed")] = True
    df.iloc[row, df.columns.get_loc("cmg_status")] = "UNKNOWN"
    df.iloc[row, df.columns.get_loc("version")] = "IMPUTED"
    hourly = resample_15min_to_hourly(df)
    assert hourly["is_imputed"].tolist() == [False, True, False]
    assert hourly["cmg_status"].tolist() == ["R", "UNKNOWN", "R"]
    assert hourly["version"].tolist() == ["REAL-DEF", "MIXED", "REAL-DEF"]


def test_resample_partial_hours_and_invalid_input() -> None:
    df = _quarter_df(16).iloc[1:-1]
    with pytest.raises(ValueError, match="parciales"):
        resample_15min_to_hourly(df)
    hourly = resample_15min_to_hourly(df, incomplete_edges="drop")
    assert hourly["cmg_usd_mwh"].tolist() == [5.5, 9.5]
    with pytest.raises(SchemaValidationError):
        resample_15min_to_hourly(df.drop(df.index[5]))
    with pytest.raises(SchemaValidationError):
        resample_15min_to_hourly(_make_df())


def test_parquet_roundtrip_15min_preserves_optional_columns(tmp_path: Path) -> None:
    df, _ = api_records_to_canonical_df(_api_records("2026-04-04", "2026-04-05"))
    path = save_processed_parquet(df, tmp_path / "q.parquet", expected_freq="15min")
    loaded = load_processed_parquet(path, expected_freq="15min")
    assert loaded.index.equals(df.index) and loaded.index.freq == pd.tseries.frequencies.to_offset("15min")
    for col in ("cmg_usd_mwh", "cmg_clp_kwh", "version", "cmg_status", "is_dst_repeated_hour"):
        assert loaded[col].tolist() == df[col].tolist()
    with pytest.raises(SchemaValidationError):
        load_processed_parquet(path)


def test_diagnostics_15min_matches_hourly_on_flat_quarters() -> None:
    hourly = _profile_df(20)
    idx = pd.date_range(hourly.index[0], periods=4 * len(hourly), freq="15min")
    quarter = assemble_canonical_df(idx, NODE, np.repeat(hourly["cmg_usd_mwh"].to_numpy(), 4), "R")
    s15, s1 = compute_market_diagnostics(quarter, "15min"), compute_market_diagnostics(hourly)
    assert s15["n_hours"] == s1["n_hours"] == 480 and s15["n_obs"] == 1920
    for key in ("mean", "zero_fraction", "imputation_rate"):
        assert s15[key] == pytest.approx(s1[key])
    assert s15["intraday_spread"] == pytest.approx(s1["intraday_spread"])
    assert s15["autocorrelation"]["lag_24"] == pytest.approx(s1["autocorrelation"]["lag_24"])
    table = format_resolution_comparison(s15, s1)
    assert "Curtosis" in table and "imputación" in table
    report15, report1 = format_diagnostics_report(s15), format_diagnostics_report(s1)
    assert "(15min)" in report15
    assert "Intervalos cmg <= 1e-6" in report15 and "Intervalos cmg < 0" in report15
    assert "Horas cmg" not in report15 and "Horas cmg <= 1e-6" in report1
    for lag in (1, 2, 24, 48, 168):
        assert f"L{lag}h=" in report15 and f"L{lag}h=" in report1


# ---------------------------------------------------------------------------
# Filas fantasma de primavera, huecos cortos y FX implícito
# ---------------------------------------------------------------------------
SPRING_DAYS = ("2024-09-08", "2025-09-07", "2026-09-06")


def _phantoms(day: str, usd: Any = 0.0, clp: Any = 0.0) -> List[Dict[str, Any]]:
    """Las 4 filas que la API inventa en la hora inexistente ``00:00..00:45``."""
    template = _api_records(day, day)[0]
    return [
        {
            **template,
            "cmg_usd_mwh_": usd,
            "cmg_clp_kwh_": clp,
            "hra": 0,
            "min": minute,
            "fecha_hora": f"{day} 00:00",
            "fecha_minuto": f"{day} 00:{minute:02d}",
        }
        for minute in (0, 15, 30, 45)
    ]


@pytest.mark.parametrize("day", SPRING_DAYS)
@pytest.mark.parametrize("zero", [0.0, "0", "0.0"])
def test_api_spring_phantom_zero_rows_are_dropped(day: str, zero: Any) -> None:
    before = (pd.Timestamp(day) - pd.Timedelta(days=1)).date().isoformat()
    records = _api_records(before, day)
    clean_df, clean_audit = api_records_to_canonical_df(records)
    df, audit = api_records_to_canonical_df([*records, *_phantoms(day, zero, zero)])
    pd.testing.assert_frame_equal(df, clean_df)
    assert len(df) == 96 + 92 and not df["is_imputed"].any()
    assert audit["n_phantom_dropped"] == 4 and clean_audit["n_phantom_dropped"] == 0
    assert audit["n_exact_duplicates_dropped"] == 0 and audit["n_records"] == len(records) + 4
    row = audit["dst_days"][0]
    assert (row["api_rows"], row["expected_rows"], row["phantom_rows_dropped"]) == (96, 92, 4)


@pytest.mark.parametrize(
    "usd,clp", [(50.0, 0.0), (0.0, 45.0), (-1.0, 0.0), (1e-9, 0.0), (0.0, None), (None, 0.0)]
)
def test_api_nonexistent_row_with_any_nonzero_or_missing_price_aborts(usd: Any, clp: Any) -> None:
    records = [*_api_records("2026-09-06", "2026-09-06"), *_phantoms("2026-09-06", usd, clp)]
    with pytest.raises(ValueError, match="inexistente"):
        api_records_to_canonical_df(records)
    assert audit_dst_rows(records)[0]["phantom_rows_dropped"] == 0


def test_api_zero_price_in_existing_hour_is_kept() -> None:
    records = _api_records("2026-09-06", "2026-09-06")
    records[0].update(cmg_usd_mwh_=0.0, cmg_clp_kwh_=0.0)
    df, audit = api_records_to_canonical_df(records)
    assert len(df) == 92 and df["cmg_usd_mwh"].iloc[0] == 0.0 and audit["n_phantom_dropped"] == 0


def test_api_six_quarter_gap_is_ffilled_with_explicit_limit() -> None:
    """Patrón del 31-oct-2026: faltan 6 cuartos seguidos (22:30..23:45) y 2 aislados."""
    day = pd.Timestamp("2026-10-31").tz_localize(TZ_LOCAL)
    block = pd.date_range(day + pd.Timedelta(hours=22.5), periods=6, freq="15min").tz_convert("UTC")
    singles = [(day + pd.Timedelta(hours=h)).tz_convert("UTC") for h in (3, 9)]
    records = _api_records("2026-10-31", "2026-11-01", omit_utc=[*block, *singles], version="REAL-PRE")
    with pytest.raises(DataGapError):
        api_records_to_canonical_df(records, max_gap_impute_hours=1.25)
    df, audit = api_records_to_canonical_df(records, max_gap_impute_hours=1.5)
    assert audit["n_imputed_intervals"] == 8 == int(df["is_imputed"].sum())
    assert (df.loc[block, "version"] == "IMPUTED").all()
    assert (df.loc[block, "cmg_usd_mwh"] == df.at[block[0] - QUARTER, "cmg_usd_mwh"]).all()


def _fx_df(rates: Sequence[float]) -> pd.DataFrame:
    """Un día local de 96 cuartos por tasa, con USD = 50."""
    n = 96 * len(rates)
    idx = pd.date_range("2025-07-01 04:00", periods=n, freq="15min", tz="UTC")
    usd = np.full(n, 50.0)
    clp = usd * np.repeat(np.asarray(rates, dtype=float), 96) / 1000.0
    return assemble_canonical_df(idx, API_NODE, usd, "R", False, {"cmg_clp_kwh": clp})


def test_fx_implicit_flags_only_jumps_above_threshold() -> None:
    df = _fx_df([1064.0, 1070.0, 940.0, 950.0, 990.0])
    before = df.copy()
    result = fx_implicit_quality(df)
    assert result is not None and result["n_days"] == 5
    assert [j["date"] for j in result["jumps"]] == ["2025-07-03", "2025-07-05"]
    first = result["jumps"][0]
    assert first["prev_date"] == "2025-07-02"
    assert first["change"] == pytest.approx(940.0 / 1070.0 - 1.0)
    pd.testing.assert_frame_equal(df, before)


def test_fx_implicit_ignores_near_zero_and_imputed_and_skips_empty_days() -> None:
    df = _fx_df([950.0, 950.0, 950.0])
    df.iloc[0, df.columns.get_loc("cmg_usd_mwh")] = 0.0
    df.iloc[1, df.columns.get_loc("cmg_usd_mwh")] = 0.01
    df.iloc[96:192, df.columns.get_loc("is_imputed")] = True
    result = fx_implicit_quality(df)
    assert result is not None and result["n_days"] == 2 and result["jumps"] == []


def test_fx_implicit_without_clp_column_and_report() -> None:
    assert fx_implicit_quality(_quarter_df()) is None
    assert "FX implícito" not in format_diagnostics_report(
        compute_market_diagnostics(_quarter_df(), expected_freq="15min")
    )
    stats = compute_market_diagnostics(_fx_df([1064.0, 940.0]), expected_freq="15min")
    assert "2025-07-01 -> 2025-07-02: 1064.00 -> 940.00" in format_diagnostics_report(stats)
    with pytest.raises(ValueError):
        fx_implicit_quality(_quarter_df(), threshold=0.0)


@pytest.mark.parametrize("usd, clp", [(0.0, 0.0), (0.0, 45.0), (50.0, np.nan), (50.0, 0.0)])
def test_fx_implicit_survives_zero_or_missing_values_and_reports_the_day(usd: float, clp: float) -> None:
    df = _fx_df([950.0, 950.0, 950.0])
    df.iloc[96:192, df.columns.get_loc("cmg_usd_mwh")] = usd
    df.iloc[96:192, df.columns.get_loc("cmg_clp_kwh")] = clp
    with np.errstate(all="raise"):  # cualquier división por cero sería un error
        result = fx_implicit_quality(df)
    assert result is not None and result["n_days"] == 2 and result["jumps"] == []
    assert result["days_without_fx"] == ["2025-07-02"]
    json.dumps(result, allow_nan=False)
    report = format_diagnostics_report(compute_market_diagnostics(df, expected_freq="15min"))
    assert "1 días sin FX calculable" in report


def test_fx_implicit_when_usd_is_always_zero_or_api_omits_clp() -> None:
    df = _fx_df([950.0, 950.0]).assign(cmg_usd_mwh=0.0)
    records = _api_records("2026-06-10", "2026-06-11")
    for record in records:
        del record["cmg_clp_kwh_"]
    for series in (df, api_records_to_canonical_df(records)[0]):
        with np.errstate(all="raise"):
            result = fx_implicit_quality(series)
        assert result is not None and result["n_days"] == 0 and result["jumps"] == []
        assert len(result["days_without_fx"]) == 2


# ---------------------------------------------------------------------------
# Cobertura exacta, hora repetida y causalidad de la imputación
# ---------------------------------------------------------------------------
def _shift(day: str, days: int) -> str:
    return (pd.Timestamp(day) + pd.Timedelta(days=days)).date().isoformat()


@pytest.mark.parametrize("omitted", [False, True])
@pytest.mark.parametrize("day", ["2025-04-05", "2026-04-04"])
def test_api_fall_day_keeps_its_100_quarters_in_place(day: str, omitted: bool) -> None:
    """Los 4 cuartos repetidos no se colapsan, no se duplican ni desplazan a los siguientes."""
    next_midnight = pd.Timestamp(_shift(day, 1)).tz_localize(TZ_LOCAL).tz_convert("UTC")
    repeated = pd.date_range(next_midnight - HOUR, periods=4, freq="15min", name="timestamp_utc")
    records = _api_records(_shift(day, -1), _shift(day, 1), omit_utc=list(repeated) if omitted else [])
    df, audit = api_records_to_canonical_df(records, dst_missing_policy="ffill")

    first = pd.Timestamp(_shift(day, -1)).tz_localize(TZ_LOCAL).tz_convert("UTC")
    assert df.index.equals(pd.date_range(first, periods=96 + 100 + 96, freq="15min"))
    fall = df[df["timestamp_local"].dt.strftime("%Y-%m-%d") == day]
    assert len(fall) == 100 and fall.index.is_unique
    hour_23 = fall[fall["timestamp_local"].dt.hour == 23]
    assert hour_23["is_dst_repeated_hour"].tolist() == [False] * 4 + [True] * 4
    assert df.index[df["is_dst_repeated_hour"]].equals(repeated)

    expected = np.arange(292.0)  # el generador numera los cuartos UTC, omitidos incluidos
    if omitted:
        expected[192:196] = 191.0
    np.testing.assert_array_equal(df["cmg_usd_mwh"].to_numpy(), expected)
    assert df.index[df["is_imputed"]].equals(repeated if omitted else repeated[:0])
    assert audit["n_imputed_intervals"] == (4 if omitted else 0)


@pytest.mark.parametrize("as_null", [True, False])
@pytest.mark.parametrize("expected_start", [None, dt.date(2026, 6, 10)])
def test_api_gap_at_start_aborts_even_if_shorter_than_max_gap(
    as_null: bool, expected_start: Optional[dt.date]
) -> None:
    head = pd.date_range("2026-06-10 04:00", periods=2, freq="15min", tz="UTC")
    records = _api_records("2026-06-10", "2026-06-10", omit_utc=[] if as_null else list(head))
    if as_null:
        for record in records[:2]:
            record["cmg_usd_mwh_"] = None
    with pytest.raises(DataGapError, match="inicio de la serie: faltan 2 cuartos") as info:
        api_records_to_canonical_df(records, max_gap_impute_hours=1.5, expected_start=expected_start)
    gap = info.value.audit["gaps"][0]
    assert (gap["start"], gap["n_intervals"], gap["imputed"]) == (head[0].isoformat(), 2, False)
    assert info.value.audit["n_imputed_intervals"] == 0


def test_api_missing_first_day_is_a_gap_at_start() -> None:
    records = _api_records("2026-06-11", "2026-06-12")
    assert len(api_records_to_canonical_df(records)[0]) == 192
    with pytest.raises(DataGapError, match="faltan 96 cuartos .24 h. desde 2026-06-10 00:00"):
        api_records_to_canonical_df(records, max_gap_impute_hours=1.5, expected_start=dt.date(2026, 6, 10))


def test_api_expected_end_turns_a_missing_tail_into_a_gap() -> None:
    end = dt.date(2026, 6, 10)
    tail = pd.date_range("2026-06-11 02:30", periods=6, freq="15min", tz="UTC")  # 22:30..23:45 local
    records = _api_records("2026-06-10", "2026-06-10", omit_utc=list(tail))
    assert len(api_records_to_canonical_df(records)[0]) == 90  # sin fin esperado no hay cómo saberlo
    df, _ = api_records_to_canonical_df(records, max_gap_impute_hours=1.5, expected_end=end)
    assert len(df) == 96 and df.index[df["is_imputed"]].equals(tail.rename("timestamp_utc"))
    with pytest.raises(DataGapError, match="última observación es 2026-06-10 22:15"):
        api_records_to_canonical_df(records, max_gap_impute_hours=1.25, expected_end=end)


def test_api_records_outside_expected_range_are_rejected() -> None:
    records = _api_records("2026-06-10", "2026-06-12")
    for bounds in ({"expected_end": dt.date(2026, 6, 11)}, {"expected_start": dt.date(2026, 6, 11)}):
        with pytest.raises(ValueError, match="96 registros fuera del rango"):
            api_records_to_canonical_df(records, **bounds)


def test_api_gap_touching_the_repeated_hour_is_measured_as_one() -> None:
    """6 cuartos más los 4 de la hora repetida son 2.5 h seguidas de ffill, no 1.5 h y 1 h."""
    block = pd.date_range("2026-04-05 01:30", periods=10, freq="15min", tz="UTC")
    records = _api_records("2026-04-04", "2026-04-05", omit_utc=list(block))
    with pytest.raises(DataGapError, match="fuera de DST superan max_gap=1.5 h") as info:
        api_records_to_canonical_df(records, dst_missing_policy="ffill", max_gap_impute_hours=1.5)
    assert [gap["n_hours"] for gap in info.value.audit["gaps"]] == [2.5]
    df, _ = api_records_to_canonical_df(records, dst_missing_policy="ffill", max_gap_impute_hours=2.5)
    assert df.index[df["is_imputed"]].equals(block.rename("timestamp_utc"))
    with pytest.raises(DataGapError, match="hora repetida"):  # la política DST sigue aplicando
        api_records_to_canonical_df(records, dst_missing_policy="raise", max_gap_impute_hours=2.5)


def test_api_imputation_is_causal_and_copies_one_single_row() -> None:
    gap = pd.date_range("2026-06-10 12:00", periods=6, freq="15min", tz="UTC")
    records = _api_records("2026-06-10", "2026-06-10", omit_utc=list(gap))
    tampered = [dict(r) for r in records]
    for record in tampered[32:]:  # todo lo posterior al hueco
        record.update(cmg_usd_mwh_=1e6, cmg_clp_kwh_=1e6)
    columns = ["cmg_usd_mwh", "cmg_clp_kwh"]
    original, altered = (api_records_to_canonical_df(r, max_gap_impute_hours=1.5)[0] for r in (records, tampered))
    pd.testing.assert_frame_equal(original.loc[gap, columns], altered.loc[gap, columns])
    assert (original.loc[gap, columns] == original.loc[gap[0] - QUARTER, columns]).all(axis=None)

    records[31]["cmg_clp_kwh_"] = None  # si la fila de origen no trae CLP, no se toma de otra más antigua
    df, _ = api_records_to_canonical_df(records, max_gap_impute_hours=1.5)
    assert (df.loc[gap, "cmg_usd_mwh"] == 31.0).all() and df.loc[gap, "cmg_clp_kwh"].isna().all()


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_api_rejects_invalid_max_gap(bad: float) -> None:
    with pytest.raises(ValueError, match="finito y >= 0"):
        api_records_to_canonical_df(_api_records("2026-06-10", "2026-06-10"), max_gap_impute_hours=bad)


def test_api_second_pass_without_prices_is_not_reported_as_identical() -> None:
    records = _api_records("2026-04-04", "2026-04-04")
    for record in records[-4:]:
        record["cmg_usd_mwh_"] = None
    _, audit = api_records_to_canonical_df(records, dst_missing_policy="ffill")
    assert audit["dst_repeated_hour"][0]["passes_identical"] is False


def test_failed_parquet_write_keeps_previous_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = save_processed_parquet(_quarter_df(), tmp_path / "q.parquet", expected_freq="15min")
    before = path.read_bytes()

    def interrupted(_: pd.DataFrame, target: Path, **__: Any) -> None:
        Path(target).write_bytes(before[:100])
        raise OSError("disco lleno")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", interrupted)
    with pytest.raises(OSError, match="disco lleno"):
        save_processed_parquet(_quarter_df(192), path, expected_freq="15min")
    assert path.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == ["q.parquet"]
