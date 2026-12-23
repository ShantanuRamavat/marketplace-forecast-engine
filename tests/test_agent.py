"""Ops agent: SQL guard, tool loop and scoring, checked with a scripted fake client (no API calls)."""
import json
from types import SimpleNamespace as NS

import duckdb
import pandas as pd
import pytest

from mfe.agent import evaluate, ops_agent, sql_guard, tools


@pytest.mark.parametrize("sql", [
    "delete from fct_zone_hour_demand",
    "drop table dim_zones",
    "create table t as select * from dim_zones",
    "select 1; select 2",
    "insert into dim_zones select * from dim_zones",
    "copy dim_zones to 'x.csv'",
    "attach 'x.duckdb'",
    "pragma database_list",
    "set enable_external_access = true",
    "select * from stg_trips",
    "select * from wh.main.fct_zone_hour_demand",
    "select * from read_parquet('data/raw/*.parquet')",
    "select * from 'data/processed/demand_hourly.parquet'",
    "select * from information_schema.tables",
    "with x as (select * from stg_trips) select * from x",
    "select (select count(*) from duckdb_settings())",
    "select * into t from dim_zones",
    "this is not sql",
])
def test_guard_rejects(sql):
    with pytest.raises(sql_guard.QueryRejected):
        sql_guard.check(sql)


@pytest.mark.parametrize("sql", [
    "select count(*) from dim_zones",
    "with d as (select zone_id, sum(trips) s from fct_zone_hour_demand group by 1) select max(s) from d",
    "select zone_id from dim_zones union all select zone_id from fct_zone_hour_demand limit 3;",
    "select a.zone_id from dim_zones a join fct_zone_hour_demand b using (zone_id)",
])
def test_guard_allows_reads(sql):
    assert sql_guard.check(sql)


@pytest.fixture(scope="module")
def warehouse(tmp_path_factory):
    db = tmp_path_factory.mktemp("wh") / "w.duckdb"
    con = duckdb.connect(str(db))
    for t, (cols, _) in sql_guard.TABLES.items():
        types = {c: "timestamp" if c in ("hour_ts", "month", "min_request", "max_request")
                 else "varchar" if c in ("borough", "zone_name", "service_zone", "source_file") else "double"
                 for c in cols.split(", ")}
        con.execute(f"create table {t} ({', '.join(f'{c} {k}' for c, k in types.items())})")
    con.execute("insert into fct_zone_hour_demand (zone_id, hour_ts, trips) values "
                "(1, '2026-09-05 23:00', 7), (1, '2026-09-06 00:00', 1000)")
    con.close()
    return db


def test_views_hide_the_holdout_and_files(warehouse):
    con = sql_guard.connect(warehouse)
    assert sql_guard.run_query("select sum(trips) from fct_zone_hour_demand", con)["rows"] == [[7.0]]
    for bad in (f"select * from read_csv('{__file__}')".replace("\\", "/"),
                "set enable_external_access = true", "delete from wh.main.fct_zone_hour_demand"):
        with pytest.raises(duckdb.Error):       # even if a query got past the parser
            con.execute(bad)
    con.close()


@pytest.fixture
def fake_data(monkeypatch, warehouse):
    hours = pd.date_range("2026-08-10", periods=24, freq="h")
    f = pd.DataFrame({"zone_id": 1, "target": hours, "h": 1, "q10": 1.0, "q50": range(24), "q90": 30.0})
    monkeypatch.setattr(tools, "forecasts", lambda: f.set_index(["zone_id", "target"]))
    monkeypatch.setattr(tools, "_names", lambda: {"astoria": 1})
    monkeypatch.setattr(tools.sql_guard, "WAREHOUSE_DB", warehouse)
    real = sql_guard.connect
    monkeypatch.setattr(tools.sql_guard, "connect", lambda: real(warehouse))


def test_forecast_tool(fake_data):
    q = tools.query_forecast
    assert q("Astoria", "2026-08-10 00:00", "2026-08-10 23:00", "total")["total_median_forecast"] == 276
    assert q("1", "2026-08-10 00:00", "2026-08-10 23:00", "peak")["peak_hour"].endswith("23:00:00")
    assert q("1", "2026-08-10 05:00", "2026-08-10 05:00", "hourly")["rows"][0]["q50"] == 5
    for args in (("Nowhere", "2026-08-10 00:00", "2026-08-10 01:00", "total"),
                 ("1", "2026-10-31 22:00", "2026-10-31 22:00", "hourly")):
        assert tools.call("query_forecast", dict(zip(("zone", "start", "end", "statistic"), args)))[1]


def test_compare_policies_reads_any_simulation_report(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "REPORTS", tmp_path)
    assert tools.call("compare_policies", {"policy_a": "x", "policy_b": "y"})[1]
    (tmp_path / "simulation_test.json").write_text(json.dumps({"runs": {"policies": {
        "naive": {"cost": {"mean": 10, "ci": [9, 11]}, "late": 0.1},
        "ours": {"cost": {"mean": 8, "ci": [7, 9]}, "late": 0.1}}}}))
    (tmp_path / "simulation_holdout.json").write_text(json.dumps({"policies": {"secret": {"cost": 1}}}))
    assert "secret" not in str(tools.list_policies())
    r = tools.compare_policies("naive", "ours")
    assert r["simulated"] and r["metrics"]["cost"]["pct_change"] == pytest.approx(-20)
    assert "naive" in tools.call("compare_policies", {"policy_a": "naive", "policy_b": "zzz"})[0]


class FakeClient:
    """Replays a script of responses and records every request."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})
        r = self.script.pop(0)
        return r(kw["messages"]) if callable(r) else r


def reply(stop, *blocks):
    return NS(stop_reason=stop, content=list(blocks), usage=NS(input_tokens=10, output_tokens=5))


def use(i, name, **args):
    return NS(type="tool_use", id=i, name=name, input=args)


def text(t):
    return NS(type="text", text=t)


def test_loop_answers_parallel_calls_in_one_message(fake_data):
    c = FakeClient([
        reply("tool_use", text("Checking."),
              use("a", "query_forecast", zone="Astoria", start="2026-08-10 05:00", end="2026-08-10 05:00",
                  statistic="hourly"),
              use("b", "run_sql", query="drop table dim_zones")),
        lambda m: reply("end_turn", text(f"Seen {len(m[-1]['content'])} results.\nANSWER: 5")),
    ])
    r = ops_agent.ask(c, "q")
    results = c.requests[1]["messages"][-1]["content"]
    assert [x["tool_use_id"] for x in results] == ["a", "b"]
    assert [x["is_error"] for x in results] == [False, True] and "rejected" in results[1]["content"]
    assert r.answer == "5" and [x["error"] for x in r.calls] == [False, True] and r.input_tokens == 20
    assert c.requests[0]["tools"] and all(t["strict"] for t in c.requests[0]["tools"])


def test_loop_stops_on_refusal_and_at_the_turn_limit(fake_data):
    r = ops_agent.ask(FakeClient([reply("refusal")]), "q")
    assert r.answer is None and r.stop_reason == "refusal"
    loop = [reply("tool_use", use("a", "run_sql", query="select 1 from dim_zones"))] * 3
    r = ops_agent.ask(FakeClient(loop), "q", max_turns=3)
    assert r.answer is None and len(r.calls) == 3


@pytest.mark.parametrize("t,want", [("x\nANSWER: 1,234.5", "1234.5"), ("ANSWER: -3", "-3"), ("ANSWER: $4.20", "4.20"),
                                    ("ANSWER: REFUSE", "REFUSE"), ("I think 5", None),
                                    ("ANSWER: 1\nANSWER: 2", "2")])
def test_parse_answer(t, want):
    assert ops_agent.parse_answer(t) == want


def test_scoring_end_to_end(fake_data):
    items = [{"id": "f1", "kind": "forecast", "question": "f", "answer": 5.0, "tools": ["query_forecast"]},
             {"id": "s1", "kind": "sql", "question": "s", "answer": 7.0, "tools": ["run_sql"]},
             {"id": "r1", "kind": "refusal", "question": "r", "answer": "REFUSE", "tools": []}]
    sql = use("a", "run_sql", query="select sum(trips) from fct_zone_hour_demand")
    script = [reply("end_turn", text("ANSWER: 5.01")),                      # right number, no tool used
              reply("tool_use", sql), lambda m: reply("end_turn", text(
                  f"ANSWER: {json.loads(m[-1]['content'][0]['content'])['rows'][0][0]}")),
              reply("end_turn", text("Not available.\nANSWER: REFUSE"))]
    s = evaluate.evaluate(FakeClient(script), items, True, workers=1)["summary"]
    assert s["numeric_accuracy"] == 1 and s["tool_choice"] == 0.5 and s["refusal_accuracy"] == 1
    c = FakeClient([reply("end_turn", text("ANSWER: 1"))] * 3)
    s = evaluate.evaluate(c, items, False, workers=1)["summary"]
    assert s["correct_answers"] == 0 and "tools" not in c.requests[0]


ITEMS = [{"id": f"{k}-{i}", "kind": k, "question": f"{k}{i}", "answer": 5.0, "tools": []}
         for k in ("sql", "forecast") for i in range(3)]


def test_cost_counts_cached_tokens_and_a_schema_failure_is_asked_again(fake_data):
    u = NS(input_tokens=1000, output_tokens=100, cache_creation_input_tokens=2000, cache_read_input_tokens=5000)
    bad, good = reply("schema_enforcement_failed", use("a", "run_sql", query="x")), reply("end_turn", text("ANSWER: 5"))
    bad.usage = good.usage = u
    c = FakeClient([bad, good])
    r = ops_agent.ask(c, "q")
    assert r.answer == "5" and r.calls == [] and len(c.requests[1]["messages"]) == 1
    assert r.cost() == pytest.approx(2 * (1000 * 4 + 2000 * 5 + 5000 * 0.2 + 100 * 20) / 1e6)


def test_trial_answers_are_reused_and_cover_every_kind(tmp_path, capsys):
    assert [x["id"] for x in evaluate.spread(ITEMS, 3)] == ["sql-0", "forecast-0", "sql-1"]
    log = tmp_path / "p.jsonl"
    ok = reply("end_turn", text("ANSWER: 5"))
    trial = FakeClient([ok] * 4)
    evaluate.run_paid(trial, ITEMS, 2, evaluate.Ledger(log))
    assert len(trial.requests) == 4 and "trial only" in capsys.readouterr().out
    full = FakeClient([ok] * 8)                             # 6 questions twice, minus the 4 already paid
    res = evaluate.run_paid(full, ITEMS, None, evaluate.Ledger(log))
    assert len(full.requests) == 8 and res["with_tools"]["summary"]["questions"] == 6
    changed = {**ITEMS[0], "question": "other"}
    assert evaluate.Ledger.key(changed, True) not in evaluate.Ledger(log).done


def test_spending_cap_and_errors_stop_the_run_but_keep_paid_answers(tmp_path):
    log = tmp_path / "p.jsonl"
    c = FakeClient([reply("end_turn", text("ANSWER: 5"))] * 6)
    with pytest.raises(evaluate.BudgetReached):
        evaluate.evaluate(c, ITEMS, True, workers=1, ledger=evaluate.Ledger(log, max_usd=1e-9))
    assert len(c.requests) == 1 and len(evaluate.Ledger(log).done) == 1

    def fail(_):
        raise ConnectionError("down")
    c = FakeClient([reply("end_turn", text("ANSWER: 5")), fail] + [reply("end_turn", text("ANSWER: 5"))] * 4)
    with pytest.raises(ConnectionError):
        evaluate.evaluate(c, ITEMS, True, workers=1, ledger=evaluate.Ledger(log))
    assert len(evaluate.Ledger(log).done) >= 2
