import numpy as np
import pandas as pd
import pytest

from mfe.coverage.network import (Network, greedy_expansion, hourly_profile, load_cells, pick_hubs,
                                  rank_candidates)


@pytest.fixture
def net():
    """Five zones in a line, 10 minutes apart; the hub sits at zone 1."""
    d = np.abs(np.arange(5)[:, None] - np.arange(5)[None]).astype(float)
    minutes = np.broadcast_to(d * 10, (24, 5, 5))
    orders = np.full((24, 5), 5.0)
    orders[:, 4] = 10.0
    return Network(np.arange(1, 6), minutes, minutes / 5, orders, (4.0, 1.0, 0.5))


def test_reach_and_gap(net):
    cov = net.reach(net.idx([1]))
    assert cov.shape == (24, 5) and cov[0].tolist() == [True, True, True, False, False]


def test_ranking_counts_only_uncovered_orders(net):
    r = rank_candidates(net, [1], np.ones(5, bool), fixed=0).set_index("zone_id")
    assert 1 not in r.index
    assert r.new_orders_per_day[2] == 24 * 5            # only zone 4 is new
    assert r.new_orders_per_day[4] == 24 * 15           # zones 4 and 5
    # Zone 5 as hub: its own orders cost 4 + 3 * 0.5, zone 4 adds 2 miles and 10 minutes.
    assert np.isclose(r.cost_per_package[5], (10 * 5.5 + 5 * (4 + 2 + 6.5)) / 15)
    assert r["rank"].is_unique and r.index[0] == 5


def test_fixed_cost_is_spread_over_new_orders(net):
    a = rank_candidates(net, [1], np.ones(5, bool), fixed=0).set_index("zone_id")
    b = rank_candidates(net, [1], np.ones(5, bool), fixed=360).set_index("zone_id")
    assert np.isclose(b.cost_per_package[4] - a.cost_per_package[4], 360 / (24 * 15))


def test_greedy_expansion_reaches_full_cover_and_stops(net):
    steps = greedy_expansion(net, [1], np.ones(5, bool))
    assert len(steps) == 1 and steps[0]["order_share_covered"] == 1.0


def test_hubs_keep_their_distance():
    z = pd.DataFrame({"zone_id": [1, 2, 3, 4], "lat": [40.70, 40.705, 40.80, 40.9],
                      "lon": [-74.0] * 4, "is_airport": [0, 0, 0, 1]})
    assert pick_hubs(z, pd.Series([9, 8, 1, 99], index=[1, 2, 3, 4]), n=3, spacing_km=4) == [1, 3]


def test_profile_uses_the_freshest_forecast():
    t = pd.Timestamp("2026-08-10 08:00")
    p = pd.DataFrame({"target": [t, t], "zone_id": 1, "h": [20, 2], "y": 10.0, "q10": [0.0, 8.0],
                      "q50": [5.0, 10.0], "q90": [9.0, 12.0]})
    r = hourly_profile(p).iloc[0]
    assert r.q50 == 10 and r.n == 1 and r.coverage == 1 and r.weekend == 0 and r.hour == 8


def test_small_zones_get_a_cell_without_emptying_a_neighbour():
    import h3

    c = h3.latlng_to_cell(40.758, -73.985, 8)
    ring = sorted(h3.grid_disk(c, 1))
    cells = pd.DataFrame({"zone_id": [1] * 6 + [2], "h3": [x for x in ring if x != c] + [c]})
    zones = pd.DataFrame({"zone_id": [1, 2, 3], "lat": [40.758] * 3, "lon": [-73.985] * 3})
    out = load_cells(zones, cells)
    assert set(out.zone_id) == {1, 2, 3} and out.h3.is_unique and len(out) == 7
