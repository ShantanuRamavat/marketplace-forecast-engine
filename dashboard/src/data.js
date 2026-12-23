// Loads the exported JSON. A missing file becomes null and its panel says so.
export async function loadAll() {
  const get = async (name) => {
    try {
      const r = await fetch(`./data/${name}.json`);
      return r.ok ? await r.json() : null;
    } catch {
      return null;
    }
  };
  const [map, network, alerts] = await Promise.all(["map", "network", "alerts"].map(get));
  return { map, network, alerts };
}

export const STEPS = 7;

export const VIEWS = {
  demand: {
    label: "Demand",
    title: "Forecast ride pickups per hour, by zone",
    unit: "pickups per hour",
    breaks: [5, 25, 50, 100, 200, 400],
  },
  uncertainty: {
    label: "Uncertainty",
    title: "Width of the 80% interval, relative to the forecast",
    unit: "interval width / median forecast",
    breaks: [0.4, 0.6, 0.8, 1, 1.5, 2.5],
  },
  gaps: {
    label: "Coverage gaps",
    title: "Synthetic orders per hour that no hub reaches in time",
    unit: "unreached orders per hour (synthetic)",
    breaks: [0.05, 0.2, 0.5, 1, 1.5, 2.5],
  },
};

// Every value the map, tooltip and table show for one zone comes from here.
export function zoneValues(d, day, hour, i) {
  const { map, network } = d;
  const [q10, q50, q90, actual] = ["q10", "q50", "q90", "actual"].map((k) => map[k][day][hour][i]);
  const minutes = map.hub_minutes[hour][i];
  const covered = minutes <= map.service_minutes;
  const orders = network ? q50 * network.assumptions.orders_per_ride : null;
  return {
    q10, q50, q90, actual, minutes, covered, orders,
    demand: q50,
    // Too little demand makes the ratio meaningless.
    uncertainty: q50 >= 0.5 ? (q90 - q10) / q50 : null,
    gaps: covered ? null : orders,
  };
}

export const bin = (v, breaks) => {
  const k = breaks.findIndex((b) => v < b);
  return k < 0 ? breaks.length : k;
};

export const fmt = (v, digits = 1) =>
  v == null ? "–" : v.toLocaleString("en-US", { maximumFractionDigits: digits, minimumFractionDigits: 0 });
export const pct = (v, digits = 0) => (v == null ? "–" : `${(100 * v).toFixed(digits)}%`);
export const clock = (h) => `${String(h).padStart(2, "0")}:00`;
