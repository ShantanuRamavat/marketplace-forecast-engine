import numpy as np
import pytest

from mfe.features.spec import HOURLY
from mfe.forecast.data import Panel

torch = pytest.importorskip("torch")
from mfe.forecast.deep import H, STNet, Tensors, fit, pinball, predict  # noqa: E402


@pytest.fixture
def panel(synthetic):
    Y, slots, zones, A, res = synthetic
    if res is not HOURLY:
        pytest.skip("hourly model")
    return Panel(Y, slots, zones, A, HOURLY)


def _net(D, n):
    torch.manual_seed(0)
    return STNet(n, D.ctx.shape[1], D.static.shape[1], c=8, d=16)


def test_future_demand_does_not_reach_the_network(panel):
    o = np.array([len(panel.slots) - H - 5])
    D = Tensors(panel, "cpu")
    net = _net(D, panel.Y.shape[1])
    a = predict(net, D, o)
    Y2 = panel.Y.copy()
    Y2[o[0] + 1:] = 1e6
    D2 = Tensors(Panel(Y2, panel.slots, panel.zones, panel.adjacency, HOURLY), "cpu")
    np.testing.assert_array_equal(a, predict(net, D2, o))
    Y3 = panel.Y.copy()
    Y3[o[0]] += 50                                    # the origin hour itself must matter
    D3 = Tensors(Panel(Y3, panel.slots, panel.zones, panel.adjacency, HOURLY), "cpu")
    assert not np.allclose(a, predict(net, D3, o))


def test_shapes_order_and_training(panel):
    D = Tensors(panel, "cpu")
    net = _net(D, panel.Y.shape[1])
    origins = np.arange(D.min_origin, D.min_origin + 20)
    q = predict(net, D, origins)
    assert q.shape == (20, panel.Y.shape[1], H, 3) and (np.diff(q, axis=-1) >= 0).all()
    t = torch.as_tensor(origins)
    net.eval()
    with torch.no_grad():
        before = float(pinball(net(*D.batch(t), D.A, D.static), D.target(t)))
    fit(net, D, 0, D.min_origin + H + 64, epochs=4, lr=5e-3, batch=8, seed=0)
    net.eval()
    with torch.no_grad():
        assert float(pinball(net(*D.batch(t), D.A, D.static), D.target(t))) < before
