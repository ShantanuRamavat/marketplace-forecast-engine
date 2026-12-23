"""Offline checks of the BigQuery loader and comparison. Nothing here contacts Google Cloud."""
import importlib.util
from pathlib import Path

import pytest

sqlglot = pytest.importorskip("sqlglot")
FOLDER = Path(__file__).resolve().parents[1] / "infra" / "bigquery"


def module(name):
    spec = importlib.util.spec_from_file_location(name, FOLDER / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_insert_casts_and_skips_absent_columns():
    m = module("load_tlc")
    old_file = [c for c in m.COLUMNS if c != "cbd_congestion_fee"]
    sql = m.insert_sql("p.raw.t", "p.raw.s", "f.parquet", old_file)
    sqlglot.parse_one(sql, read="bigquery")
    assert "cast(request_datetime as timestamp)" in sql
    assert "cbd_congestion_fee" not in sql
    with pytest.raises(ValueError, match="surprise"):
        m.insert_sql("p.raw.t", "p.raw.s", "f.parquet", ["surprise"])


def test_table_and_delete_need_a_date_filter():
    m = module("load_tlc")
    assert "require_partition_filter = true" in m.ddl("p.raw.t")
    sqlglot.parse_one(m.ddl("p.raw.t"), read="bigquery")
    sqlglot.parse_one(f"delete from `t` where {m.month_filter('2026-02')}", read="bigquery")


def test_compare_flags_a_difference():
    m = module("compare")
    a = {"t": {"n": 5, "pay": 1e9}}
    assert all(c["equal"] for c in m.compare(a, {"t": {"n": 5, "pay": 1e9 + 1}})["t"].values())
    assert not m.compare(a, {"t": {"n": 6, "pay": 1e9}})["t"]["n"]["equal"]
    assert not m.compare(a, {"t": {"n": 5, "pay": 1.001e9}})["t"]["pay"]["equal"]
    for sql in m.CHECKS.values():
        sqlglot.parse_one(sql.format(d="`p`.mfe."), read="bigquery")
