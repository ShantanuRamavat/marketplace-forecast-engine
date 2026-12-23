"""Summarise warehouse quality checks into reports/data_quality.{json,csv}.

Also checks the congestion-zone flag, which comes from geometry, against the data:
pickups inside the zone should carry the congestion fee after January 5, 2025.

    python -m mfe.warehouse.quality
"""
from __future__ import annotations

import json

from mfe.config import CONGESTION_START, REPORTS
from mfe.data.tables import load_zones
from mfe.forecast.data import _query


def run() -> dict:
    qa = _query("select * from main.qa_trip_quality order by source_file")
    qa.to_csv(REPORTS / "data_quality_by_file.csv", index=False)
    n = int(qa.n_rows.sum())
    demand = _query("""select sum(trips) as trips, count(*) as zone_hours,
                              avg(case when trips = 0 then 1.0 else 0 end) as zero_share
                       from main.fct_zone_hour_demand""").iloc[0]
    fee = _query(f"""select zone_id, sum(cbd_fee_trips) * 1.0 / nullif(sum(trips), 0) as fee_share,
                            sum(trips) as trips
                     from main.fct_zone_hour_demand
                     where hour_ts >= timestamp '{CONGESTION_START}' + interval 1 day
                     group by 1""").merge(load_zones()[["zone_id", "zone_name", "in_crz"]])
    fee = fee[fee.trips > 0]
    fee["by_fee"] = (fee.fee_share > 0.9).astype(int)
    wrong = fee[fee.by_fee != fee.in_crz].sort_values("trips", ascending=False)
    out = {
        "files": len(qa), "rows_in_window": n,
        "first_request": str(qa.min_request.min()), "last_request": str(qa.max_request.max()),
        "duplicate_rows": int(qa.n_duplicates.sum()),
        "bad_time_rows": int(qa.n_bad_time.sum()), "bad_time_share": float(qa.n_bad_time.sum() / n),
        "missing_zone_rows": int(qa.n_missing_zone.sum()),
        "missing_zone_share": float(qa.n_missing_zone.sum() / n),
        "worst_file_bad_time_share": float((qa.n_bad_time / qa.n_rows).max()),
        "out_of_month_rows": int(qa.n_out_of_month.sum()),
        "clean_trips": int(demand.trips), "zone_hours": int(demand.zone_hours),
        "zero_zone_hour_share": float(demand.zero_share),
        "crz_check": {
            "rule": "share of pickups with a congestion fee > 0.9",
            "zones_flagged_by_geometry": int(fee.in_crz.sum()),
            "zones_flagged_by_fee": int(fee.by_fee.sum()),
            "min_fee_share_inside": float(fee[fee.in_crz == 1].fee_share.min()),
            "max_fee_share_outside": float(fee[fee.in_crz == 0].fee_share.max()),
            "disagreements": wrong[["zone_id", "zone_name", "in_crz", "fee_share", "trips"]]
            .to_dict(orient="records"),
        },
    }
    (REPORTS / "data_quality.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=float))
