"""Deep spatiotemporal demand model, compared with LightGBM on the same rows.

For one origin the network sees all zones at once:
  1. temporal encoder: strided convolutions over the last week of normalised demand, plus the
     last 24 hours as they are
  2. graph layers: each zone mixes with its map neighbours and with a learned zone graph
  3. decoder: per horizon, joins the zone state with same-hour history and everything known
     about the target hour (calendar, holidays, weather forecast, events)
  4. quantile heads: q10, q50, q90 as corrections to the four-week seasonal mean

Windows, evaluation origins, calibration and metrics are those of ``backtest.py``. The network
for the first fold is trained from scratch; later folds continue from the previous fold's
weights, which only ever saw earlier data. No data after the start of the holdout is loaded.

    python -m mfe.forecast.deep                   # train, then compare, on the six rolling folds
    python -m mfe.forecast.deep --stage evaluate  # reuse saved raw predictions
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from mfe.config import MODELS, REPORTS, SETTINGS
from mfe.features.spec import CONTEXT_COLS
from mfe.forecast.backtest import (CAL_WEEKS, FOLD_WEEKS, PRED_DIR, TRAIN_WEEKS, eval_origins,
                                   fold_starts, raw_path)
from mfe.forecast.conformal import MondrianCQR
from mfe.forecast.data import Panel, holdout_start, load_panel
from mfe.forecast.metrics import summarize

HIST = 168
H = 24
QS = (0.1, 0.5, 0.9)


def pre_holdout_panel() -> Panel:
    p = load_panel("hourly")
    n = p.idx(holdout_start())
    return Panel(p.Y[:n], p.slots[:n], p.zones, p.adjacency, p.res)


class Tensors:
    """Everything the network reads, as arrays on the device. Mirrors features/spec.py."""

    def __init__(self, p: Panel, device: str):
        fb = p.builder()
        self.Y = torch.tensor(p.Y, device=device)                    # T x Z
        self.scale = torch.tensor(fb.scale, device=device)
        c = fb.ctx
        cols = [np.sin(2 * np.pi * c.hour / 24), np.cos(2 * np.pi * c.hour / 24),
                np.sin(4 * np.pi * c.hour / 24), np.cos(4 * np.pi * c.hour / 24),
                np.sin(2 * np.pi * c.dow / 7), np.cos(2 * np.pi * c.dow / 7), (c.dow >= 5) * 1.0,
                np.sin(2 * np.pi * c.month / 12), np.cos(2 * np.pi * c.month / 12),
                c.is_holiday, c.is_fed_holiday, c.xmas_period, c.days_to_holiday / 30,
                c.days_from_holiday / 30, c.temp_c / 20, np.log1p(c.precipitation),
                np.log1p(c.snowfall), c.wind_kmh / 30, np.log1p(c.events_city)]
        assert set(CONTEXT_COLS) <= set(c.columns)
        self.ctx = torch.tensor(np.nan_to_num(np.column_stack(cols)).astype(np.float32), device=device)
        self.bev = torch.tensor(np.log1p(fb.bev[:, fb.zone_borough]), device=device)     # T x Z
        self.static = torch.tensor(fb.static[:, 1:], device=device)
        A = p.adjacency / np.maximum(p.adjacency.sum(1, keepdims=True), 1)
        self.A = torch.tensor(A, dtype=torch.float32, device=device)
        self.min_origin = fb.min_origin
        self.h = torch.arange(1, H + 1, device=device)
        self.back = torch.arange(-HIST + 1, 1, device=device)

    def batch(self, t: torch.Tensor):
        """Inputs for origins t. Demand is read at slots <= t only."""
        sc = self.scale[t]                                              # B x Z
        hist = self.Y[t[:, None] + self.back] / sc[:, None]             # B x HIST x Z
        tau = t[:, None] + self.h                                       # B x H
        seas = torch.stack([self.Y[tau - 168 * k] for k in (1, 2, 3, 4)] + [self.Y[tau - 24]], -1)
        seas = seas / sc[:, None, :, None]                              # B x H x Z x 5
        return hist.transpose(1, 2), seas, self.ctx[tau], self.bev[tau], torch.log(sc)

    def target(self, t: torch.Tensor) -> torch.Tensor:
        return self.Y[t[:, None] + self.h] / self.scale[t][:, None]     # B x H x Z


class Encoder(nn.Module):
    """Strided convolutions over the last 168 hours: 3-hour patches, halved three times."""

    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, c, 3, stride=3), nn.GELU(), nn.Conv1d(c, c, 3, padding=1), nn.GELU(),   # 56
            nn.Conv1d(c, c, 4, stride=2, padding=1), nn.GELU(),                                  # 28
            nn.Conv1d(c, 2 * c, 4, stride=2, padding=1), nn.GELU(),                              # 14
            nn.Conv1d(2 * c, 2 * c, 4, stride=2, padding=1), nn.GELU())                          # 7
        self.out = nn.Linear(14 * c, 2 * c)

    def forward(self, x):
        return self.out(self.net(x).flatten(1))


class STNet(nn.Module):
    def __init__(self, n_zones: int, n_ctx: int, n_static: int, c: int = 32, d: int = 96, emb: int = 16):
        super().__init__()
        self.zone = nn.Embedding(n_zones, emb)
        self.e1, self.e2 = nn.Embedding(n_zones, 10), nn.Embedding(n_zones, 10)
        self.enc = Encoder(c)
        self.mix = nn.Linear(2 * c + 24 + emb + n_static + 1, d)
        self.g_self = nn.ModuleList([nn.Linear(d, d) for _ in range(2)])
        self.g_nb = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
        self.g_ad = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        self.h_emb = nn.Embedding(H, 12)
        self.fut = nn.Linear(2 * 5 + n_ctx + 1 + 12 + emb, d)
        self.dec = nn.Sequential(nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Dropout(0.05), nn.Linear(d, 3))
        self.state = nn.Linear(d, d)

    def forward(self, hist, seas, ctx, bev, log_sc, A, static):
        B, Z, T = hist.shape
        x = self.enc(hist.reshape(B * Z, 1, T)).view(B, Z, -1)
        z = self.zone.weight.expand(B, Z, -1)
        s = torch.cat([x, hist[:, :, -24:], z,
                       static.expand(B, Z, -1), log_sc[..., None] / 5], -1)
        s = nn.functional.gelu(self.mix(s))
        adapt = torch.softmax(torch.relu(self.e1.weight @ self.e2.weight.T), 1)
        for gs, gn, ga, nm in zip(self.g_self, self.g_nb, self.g_ad, self.norm):
            s = nm(s + nn.functional.gelu(gs(s) + gn(A @ s) + ga(adapt @ s)))
        nb = A @ seas                                                    # neighbours' same-hour history
        base = seas[..., :4].mean(-1, keepdim=True)
        f = torch.cat([seas, nb, ctx[:, :, None].expand(B, H, Z, -1), bev[..., None],
                       self.h_emb.weight[None, :, None].expand(B, H, Z, -1),
                       z[:, None].expand(B, H, Z, -1)], -1)
        o = self.dec(self.fut(f) + self.state(s)[:, None])
        mid = o[..., 1:2]
        lo, hi = nn.functional.softplus(o[..., :1]), nn.functional.softplus(o[..., 2:])
        return torch.cat([base + mid - lo, base + mid, base + mid + hi], -1)   # quantiles never cross


def pinball(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    q = torch.tensor(QS, device=pred.device)
    e = y[..., None] - pred
    return torch.maximum(q * e, (q - 1) * e).mean()


def fit(net: STNet, D: Tensors, start: int, end: int, epochs: float, lr: float, batch: int, seed: int) -> dict:
    """Train on origins whose 24 targets all lie before ``end``."""
    dev = D.Y.device.type
    origins = np.arange(max(start, D.min_origin), end - H)
    rng = np.random.default_rng(seed)
    steps = int(epochs * len(origins) / batch)
    order = np.concatenate([rng.permutation(origins) for _ in range(int(np.ceil(epochs)) + 1)])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=0.15)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    net.train()
    t0, tail = time.time(), []
    for i in range(steps):
        t = torch.as_tensor(order[i * batch:(i + 1) * batch], device=D.Y.device)
        with torch.autocast(dev, enabled=dev == "cuda"):
            out = net(*D.batch(t), D.A, D.static)
        loss = pinball(out.float(), D.target(t))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if i >= steps - 50:
            tail.append(loss.detach())
    return {"steps": steps, "seconds": time.time() - t0, "train_loss": float(torch.stack(tail).mean())}


@torch.no_grad()
def predict(net: STNet, D: Tensors, origins: np.ndarray, batch: int = 16) -> np.ndarray:
    """(origins, zones, horizons, 3) in trips; same row order as FeatureBuilder.grid."""
    net.eval()
    dev, out = D.Y.device.type, []
    for i in range(0, len(origins), batch):
        t = torch.as_tensor(origins[i:i + batch], device=D.Y.device)
        with torch.autocast(dev, enabled=dev == "cuda"):
            q = net(*D.batch(t), D.A, D.static).float()
        out.append((q.clamp_min(0) * D.scale[t][:, None, :, None]).permute(0, 2, 1, 3).cpu().numpy())
    return np.concatenate(out)


def selected(names: list[str]) -> list[tuple[str, pd.Timestamp]]:
    return [f for f in fold_starts() if f[0] in names]


def windows(start: pd.Timestamp) -> dict:
    return {"cal": (start - pd.Timedelta(weeks=CAL_WEEKS), start),
            "test": (start, start + pd.Timedelta(weeks=FOLD_WEEKS))}


def train(names: list[str], first_epochs: float, next_epochs: float, batch: int = 16) -> None:
    """Fit each fold and save raw predictions (float32: origins x zones x horizons x quantiles)."""
    torch.set_num_threads(4)
    torch.manual_seed(SETTINGS.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = pre_holdout_panel()
    D = Tensors(p, dev)
    net = STNet(p.Y.shape[1], D.ctx.shape[1], D.static.shape[1]).to(dev)
    log = {"device": dev, "parameters": sum(x.numel() for x in net.parameters()), "folds": []}
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS / "deep").mkdir(exist_ok=True)
    for k, (name, start) in enumerate(selected(names)):
        w = windows(start)
        cal = w["cal"][0]
        info = fit(net, D, p.idx(cal - pd.Timedelta(weeks=TRAIN_WEEKS)), p.idx(cal),
                   first_epochs if k == 0 else next_epochs, 2e-3 if k == 0 else 7e-4, batch, SETTINGS.seed + k)
        for part, (a, b) in w.items():
            np.save(PRED_DIR / f"deep_raw_{name}_{part}.npy", predict(net, D, eval_origins(p, a, b)))
        log["folds"].append({"fold": name, **info})
        print(json.dumps(log["folds"][-1]), flush=True)
    torch.save(net.state_dict(), MODELS / "deep" / "stnet.pt")
    (MODELS / "deep" / "training.json").write_text(json.dumps(log, indent=2))


def evaluate(names: list[str]) -> dict:
    """Calibrate and compare with LightGBM on identical rows."""
    p, bank, tests = pre_holdout_panel(), None, []
    for name, start in selected(names):
        frames = {}
        for part, (a, b) in windows(start).items():
            t, z, h = _grid(eval_origins(p, a, b), p)
            q = np.load(PRED_DIR / f"deep_raw_{name}_{part}.npy").reshape(-1, 3)
            # LightGBM's rows carry the actuals, slices and scales; only the predictions change.
            df = pd.read_parquet(raw_path(name, part))
            assert len(df) == len(q) and (df.origin.values == p.slots[t].values).all()
            assert (df.zone_id.values == p.zone_ids[z]).all() and (df.h.values == h).all()
            assert np.allclose(df.y.values, p.Y[t + h, z])
            frames[part] = df.assign(q10_raw=q[:, 0], q50=q[:, 1], q90_raw=q[:, 2], q10=q[:, 0], q90=q[:, 2])
        cqr = MondrianCQR(alpha=1 - SETTINGS.forecast.coverage_target).fit(frames["cal"], bank)
        test = cqr.apply(frames["test"])
        test.to_parquet(PRED_DIR / f"deep_{name}.parquet", index=False)
        sp = test[test.special == 1].assign(q10=lambda d: d.q10_raw, q90=lambda d: d.q90_raw)
        bank = sp if bank is None else pd.concat([bank, sp])
        tests.append(test)
    return compare(tests, names, json.loads((MODELS / "deep" / "training.json").read_text()))


def _grid(origins: np.ndarray, p: Panel):
    t, z, h = np.meshgrid(origins, np.arange(p.Y.shape[1]), np.arange(1, H + 1), indexing="ij")
    return t.ravel(), z.ravel(), h.ravel()


def compare(tests: list[pd.DataFrame], names: list[str], log: dict) -> dict:
    deep = pd.concat(tests, ignore_index=True)
    lgbm = pd.concat([pd.read_parquet(PRED_DIR / f"lgbm_{n}.parquet") for n in names], ignore_index=True)
    key = ["origin", "zone_id", "h"]
    assert len(deep) == len(lgbm) and (deep[key].values == lgbm[key].values).all()
    blend = deep.assign(**{c: (deep[c] + lgbm[c]) / 2 for c in ("q10", "q50", "q90")})
    models = {"seasonal_naive": deep.assign(q50=deep.naive)[["y", "q50", "mase_scale", "fold", "h", "size_bucket",
                                                              "special"]],
              "lgbm": lgbm, "deep": deep, "average_of_both": blend}
    overall = {k: summarize(v).iloc[0].to_dict() for k, v in models.items()}
    overall["deep_uncalibrated"] = summarize(deep.assign(q10=deep.q10_raw, q90=deep.q90_raw)).iloc[0].to_dict()
    by = {}
    for c in ("fold", "h", "size_bucket", "special"):
        t = None
        for k, v in models.items():
            s = summarize(v, [c])
            s = s[[c] + [x for x in ("wape", "coverage80") if x in s]].rename(
                columns={"wape": f"{k}_wape", "coverage80": f"{k}_coverage80"})
            t = s if t is None else t.merge(s, on=c)
        by[c] = t.to_dict("records")
    d, g = overall["deep"]["wape"], overall["lgbm"]["wape"]
    out = {"folds": names, "rows": len(deep), "device": log["device"],
           "parameters": log["parameters"], "training": log["folds"],
           "overall": overall, "deep_vs_lgbm_wape_pct": 100 * (d / g - 1),
           "winner": "deep" if d < g else "lgbm", "by": by,
           "note": "The average of both models is an untuned 50/50 mix. Its interval is the mean of two "
                   "calibrated intervals and is not itself calibrated."}
    (REPORTS / "deep.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=[f"roll{i}" for i in range(1, 7)])
    ap.add_argument("--first-epochs", type=float, default=4)
    ap.add_argument("--next-epochs", type=float, default=1)
    ap.add_argument("--stage", choices=["all", "train", "evaluate"], default="all")
    a = ap.parse_args()
    if a.stage != "evaluate":
        train(a.folds, a.first_epochs, a.next_epochs)
    if a.stage == "train":
        raise SystemExit
    r = evaluate(a.folds)
    print(json.dumps({"overall": r["overall"], "deep_vs_lgbm_wape_pct": r["deep_vs_lgbm_wape_pct"]}, indent=2,
                     default=float))
