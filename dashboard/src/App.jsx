import { useEffect, useMemo, useState } from "react";
import HexMap, { ScaleLegend } from "./HexMap.jsx";
import { VIEWS, clock, fmt, loadAll, pct, zoneValues } from "./data.js";

const STATUS = { ok: ["✓", "OK"], stale: ["!", "Stale"], slow: ["!", "Slow"], unknown: ["?", "Not measured"], miss: ["!", "Over limit"] };

function Status({ s }) {
  const [icon, text] = STATUS[s] || STATUS.unknown;
  return <span className={`status ${s}`}><b aria-hidden="true">{icon}</b>{text}</span>;
}

function Tile({ label, value, note }) {
  return (
    <div className="tile">
      <span className="muted">{label}</span>
      <strong>{value}</strong>
      <small className="muted">{note}</small>
    </div>
  );
}

function Alerts({ alerts }) {
  if (!alerts) return <p className="muted">No alert report found. Run <code>python -m mfe.coverage.export</code>.</p>;
  const m = alerts.missed_forecasts;
  return (
    <>
      <h3>Missed forecasts</h3>
      <p>
        <Status s={m.zones_over_limit ? "miss" : "ok"} />{" "}
        {m.zones_over_limit} of {m.zones_checked} zones left the 80% interval in more than {pct(m.limit)} of
        hours in the last week shown. About {pct(m.expected_miss_share)} is expected; the overall share was {pct(m.overall_miss_share, 1)}.
      </p>
      {m.zones.length > 0 && (
        <table>
          <thead><tr><th>Zone</th><th className="num">Hours missed</th><th className="num">Above interval</th><th className="num">WAPE</th></tr></thead>
          <tbody>
            {m.zones.slice(0, 6).map((z) => (
              <tr key={z.zone_id}><td>{z.zone_name}</td><td className="num">{pct(z.miss_share)}</td><td className="num">{pct(z.above_share)}</td><td className="num">{pct(z.wape)}</td></tr>
            ))}
          </tbody>
        </table>
      )}
      <h3>Data freshness</h3>
      <ul className="rows">
        {alerts.stale_data.map((s) => (
          <li key={s.source}><Status s={s.status} /> <span>{s.source}: {s.age_days == null ? "no report" : `${fmt(s.age_days, 0)} days old (limit ${s.limit_days})`}</span></li>
        ))}
      </ul>
      <h3>Response time</h3>
      {alerts.slow_responses.length === 0 ? (
        <p><Status s="unknown" /> <span className="muted">No latency report has been exported yet.</span></p>
      ) : (
        <ul className="rows">
          {alerts.slow_responses.map((s) => (
            <li key={s.report}><Status s={s.status} /> <span>{s.report.replace(".json", "")}: p95 {fmt(s.p95_ms)} ms{s.target_ms ? ` (target ${fmt(s.target_ms, 0)} ms)` : ""}</span></li>
          ))}
        </ul>
      )}
      <p className="muted small">Checked {alerts.generated_at}.</p>
    </>
  );
}

function Ranking({ network, onPick, zoneIndex }) {
  const [all, setAll] = useState(false);
  if (!network) return <p className="muted">No coverage report found.</p>;
  const rows = network.ranking.slice(0, all ? 25 : 10);
  return (
    <>
      <table>
        <thead>
          <tr><th className="num">#</th><th>Zone</th><th>Borough</th><th className="num">New orders / day</th><th className="num">Driver cost</th><th className="num">Cost / package</th></tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.zone_id} onPointerEnter={() => onPick(zoneIndex[r.zone_id])} onPointerLeave={() => onPick(null)}>
              <td className="num">{r.rank}</td><td>{r.zone_name}</td><td className="muted">{r.borough}</td>
              <td className="num">{fmt(r.new_orders_per_day, 0)}</td>
              <td className="num">${r.driver_cost_per_package.toFixed(2)}</td>
              <td className="num">${r.cost_per_package.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <button className="link" onClick={() => setAll(!all)}>{all ? "Show 10" : `Show ${network.ranking.length} of ${network.zones_ranked}`}</button>
      <p className="muted small">
        Orders and hubs are synthetic: {pct(network.assumptions.orders_per_ride)} of forecast rides, {network.assumptions.hubs} hubs,
        {" "}{network.assumptions.service_minutes}-minute reach, ${fmt(network.assumptions.hub_fixed_dollars_per_day, 0)} per hub per day.
        Rank averages the percentiles of new orders and cost per package. Each zone is scored alone, so neighbours can overlap.
      </p>
    </>
  );
}

function ZoneTable({ map, values, view }) {
  const rows = map.zones
    .map((z, i) => ({ ...z, ...values[i], sort: values[i][view] }))
    .filter((z) => z.sort != null)
    .sort((a, b) => b.sort - a.sort)
    .slice(0, 15);
  return (
    <details>
      <summary>Table: top zones for this view</summary>
      <table>
        <thead><tr><th>Zone</th><th className="num">Forecast / h</th><th className="num">80% interval</th><th className="num">Width</th><th className="num">Nearest hub</th></tr></thead>
        <tbody>
          {rows.map((z) => (
            <tr key={z.id}><td>{z.name}</td><td className="num">{fmt(z.q50)}</td><td className="num">{fmt(z.q10)} – {fmt(z.q90)}</td><td className="num">{pct(z.uncertainty)}</td><td className="num">{fmt(z.minutes, 0)} min</td></tr>
          ))}
        </tbody>
      </table>
    </details>
  );
}

export default function App() {
  const [data, setData] = useState(null);
  const [view, setView] = useState("demand");
  const [day, setDay] = useState(0);
  const [hour, setHour] = useState(18);
  const [zone, setZone] = useState(null);
  useEffect(() => { loadAll().then(setData); }, []);

  const values = useMemo(
    () => (data?.map ? data.map.zones.map((_, i) => zoneValues(data, day, hour, i)) : null),
    [data, day, hour],
  );
  const zoneIndex = useMemo(
    () => Object.fromEntries((data?.map?.zones || []).map((z, i) => [z.id, i])),
    [data],
  );
  if (!data) return <main><p className="muted">Loading…</p></main>;
  const { map, network, alerts } = data;

  const sum = (f) => (values ? values.reduce((a, v) => a + (f(v) || 0), 0) : null);
  const total = sum((v) => v.q50);
  const orders = sum((v) => v.orders);
  const reached = sum((v) => (v.covered ? v.orders : 0));
  const typical = sum((v) => v.q90 - v.q10) / total;
  return (
    <main>
      <header>
        <h1>NYC ride demand forecast and delivery coverage</h1>
        <p className="muted">
          {map ? `Mean forecast by hour, ${map.window[0].slice(0, 10)} to ${map.window[1].slice(0, 10)}. ` : ""}
          Demand is completed Uber and Lyft pickups. Delivery hubs and orders are synthetic. This page shows saved results, not a live feed.
        </p>
      </header>

      <div className="filters">
        <div className="seg" role="group" aria-label="Day type">
          {["Weekdays", "Weekends"].map((d, i) => <button key={d} aria-pressed={day === i} onClick={() => setDay(i)}>{d}</button>)}
        </div>
        <label className="slider">
          <span>Hour</span>
          <input type="range" min="0" max="23" value={hour} onChange={(e) => setHour(Number(e.target.value))} aria-valuetext={clock(hour)} />
          <output>{clock(hour)}</output>
        </label>
        <div className="seg" role="group" aria-label="Map view">
          {Object.entries(VIEWS).map(([k, v]) => <button key={k} aria-pressed={view === k} onClick={() => setView(k)}>{v.label}</button>)}
        </div>
      </div>

      {map && (
        <div className="tiles">
          <Tile label="Forecast pickups this hour" value={fmt(total, 0)} note="all zones" />
          <Tile label="Typical interval width" value={pct(typical)} note="80% interval, demand-weighted" />
          <Tile label="Synthetic orders reached" value={orders ? pct(reached / orders) : "–"} note={`within ${map.service_minutes} minutes of a hub`} />
          <Tile label="Backtest coverage of 80% interval" value={pct(alerts?.backtest?.coverage80_conformal, 1)} note="all folds before the holdout" />
        </div>
      )}

      <div className="grid">
        <section className="card">
          <h2>{VIEWS[view].title}</h2>
          {map ? (
            <>
              <ScaleLegend view={view} />
              <HexMap map={map} values={values} view={view} hour={hour} highlight={zone} onHighlight={setZone}
                hubs={(network?.hubs || []).map((h) => zoneIndex[h.zone_id])} />
              {map.zones_not_drawn.length > 0 && (
                <p className="muted small" title={map.zones_not_drawn.join(", ")}>
                  {map.zones_not_drawn.length} small zones share a hexagon with a neighbour and are not drawn. All totals and tables include them.
                </p>
              )}
              <ZoneTable map={map} values={values} view={view} />
            </>
          ) : <p className="muted">No map data found. Run <code>python -m mfe.coverage.export</code>.</p>}
        </section>
        <div className="side">
          <section className="card"><h2>Alerts</h2><Alerts alerts={alerts} /></section>
          <section className="card"><h2>Where to open the next hub (synthetic)</h2><Ranking network={network} zoneIndex={zoneIndex} onPick={setZone} /></section>
        </div>
      </div>
    </main>
  );
}
