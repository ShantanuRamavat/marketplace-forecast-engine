import { useMemo, useState } from "react";
import { cellToBoundary } from "h3-js";
import { VIEWS, bin, clock, fmt, pct } from "./data.js";

const W = 720;
const PAD = 8;

export default function HexMap({ map, values, view, hubs, highlight, onHighlight, hour }) {
  const [tip, setTip] = useState(null);

  // Equirectangular projection around the city's mid latitude: fine at this scale.
  const { paths, project, height } = useMemo(() => {
    const k = Math.cos((40.72 * Math.PI) / 180);
    const polys = map.cells.map(([h3, z]) => ({ z, pts: cellToBoundary(h3).map(([la, lo]) => [lo * k, -la]) }));
    const all = polys.flatMap((p) => p.pts);
    const xs = all.map((p) => p[0]);
    const ys = all.map((p) => p[1]);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const s = (W - 2 * PAD) / (x1 - x0);
    const px = ([x, y]) => [PAD + (x - x0) * s, PAD + (y - y0) * s];
    const out = polys.map(({ z, pts }) => ({
      z,
      d: `M${pts.map((p) => px(p).map((v) => v.toFixed(1)).join(",")).join("L")}Z`,
    }));
    return { paths: out, project: (z) => px([z.lon * k, -z.lat]), height: PAD * 2 + (y1 - y0) * s };
  }, [map]);

  const spec = VIEWS[view];
  const cls = (z) => {
    const v = values[z][view];
    if (v == null) return view === "gaps" ? "cell covered" : "cell none";
    return `cell s${bin(v, spec.breaks)}`;
  };
  const move = (e) => {
    const z = e.target.dataset?.z;
    if (z === undefined) return leave();
    const box = e.currentTarget.getBoundingClientRect();
    setTip({ x: e.clientX - box.left, y: e.clientY - box.top, w: box.width });
    if (Number(z) !== highlight) onHighlight(Number(z));
  };
  const leave = () => {
    setTip(null);
    onHighlight(null);
  };

  const zone = highlight != null ? map.zones[highlight] : null;
  const v = highlight != null ? values[highlight] : null;
  return (
    <div className="map" onPointerMove={move} onPointerLeave={leave}>
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={`${spec.title} at ${clock(hour)}. The same values are in the table below.`}>
        {paths.map((p, i) => (
          <path key={i} d={p.d} data-z={p.z} className={cls(p.z) + (p.z === highlight ? " on" : "")} />
        ))}
        {view === "gaps" &&
          hubs.map((z) => {
            const [x, y] = project(map.zones[z]);
            return <circle key={z} cx={x} cy={y} r="5" className="hub" data-z={z} />;
          })}
      </svg>
      {tip && zone && (
        <div className="tip" style={{ left: Math.min(tip.x + 14, tip.w - 230), top: tip.y + 14 }}>
          <strong>{zone.name}</strong>
          <span className="muted">{zone.borough}</span>
          <dl>
            <dt>Forecast</dt><dd>{fmt(v.q50)} / h</dd>
            <dt>80% interval</dt><dd>{fmt(v.q10)} – {fmt(v.q90)}</dd>
            <dt>Actual (mean)</dt><dd>{fmt(v.actual)} / h</dd>
            <dt>Interval width</dt><dd>{pct(v.uncertainty)}</dd>
            <dt>Nearest hub</dt><dd>{fmt(v.minutes, 0)} min{v.covered ? "" : ", not covered"}</dd>
          </dl>
        </div>
      )}
    </div>
  );
}

export function ScaleLegend({ view }) {
  const { breaks, unit } = VIEWS[view];
  return (
    <div className="scale">
      <span className="muted">{unit}</span>
      <div className="ramp">
        {Array.from({ length: breaks.length + 1 }, (_, i) => (
          <div key={i}>
            <i className={`swatch s${i}`} />
            <small>{i === 0 ? `< ${breaks[0]}` : i === breaks.length ? `${breaks[i - 1]}+` : `${breaks[i - 1]}–${breaks[i]}`}</small>
          </div>
        ))}
        {view === "gaps" && (
          <>
            <div><i className="swatch covered" /><small>covered</small></div>
            <div><i className="swatch hubkey" /><small>hub</small></div>
          </>
        )}
        {view === "uncertainty" && <div><i className="swatch none" /><small>too quiet</small></div>}
      </div>
    </div>
  );
}
