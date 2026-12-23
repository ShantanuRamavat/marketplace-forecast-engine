import numpy as np
import pandas as pd
import pytest

from mfe.pay.model import FEATURES, TravelLookup, build_features


@pytest.fixture
def setup():
    zones = pd.DataFrame({"zone_id": [1, 2, 3], "lat": [40.70, 40.75, 40.80],
                          "lon": [-74.0, -73.98, -73.95], "in_crz": [1, 0, 0], "is_airport": [0, 0, 1]})
    travel = pd.DataFrame({"pu_zone": [1, 1, 2], "do_zone": [2, 2, 1], "hour_of_day": [8, 9, 8],
                           "median_miles": [4.0, 6.0, 4.5], "median_minutes": [20.0, 30.0, 22.0],
                           "n_trips": [10, 30, 10]})
    trips = pd.DataFrame({"request_ts": pd.to_datetime(["2026-08-03 08:10", "2026-08-03 23:00",
                                                        "2026-08-04 08:00", "2026-08-04 08:00"]),
                          "pu_zone": [1, 1, 3, 1], "do_zone": [2, 2, 1, 265], "is_uber": [1, 0, 1, 1],
                          "miles": [5.0, 5, 5, 5], "minutes": [25.0, 25, 25, 25], "driver_pay": [20.0] * 4})
    return zones, TravelLookup(travel, zones), trips


def test_lookup_fallbacks(setup):
    zones, lookup, trips = setup
    X = build_features(trips, lookup, zones)
    assert X.exp_miles[0] == 4.0                       # exact pair and hour
    assert np.isclose(X.exp_miles[1], (4 * 10 + 6 * 30) / 40)  # pair average over hours
    assert X.exp_miles[2] > 0                          # unseen pair: distance-based estimate
    assert X[["exp_miles", "exp_minutes"]].notna().all().all()  # even for out-of-town dropoffs


def test_trip_outcomes_never_reach_the_features(setup):
    zones, lookup, trips = setup
    a = build_features(trips, lookup, zones)
    b = build_features(trips.assign(miles=99.0, minutes=999.0, driver_pay=-1.0), lookup, zones)
    pd.testing.assert_frame_equal(a, b)
    assert not {"miles", "minutes", "driver_pay"} & set(FEATURES)
