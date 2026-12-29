"""Blueprint section 11 checks: timing, leakage, units, masks, graph direction."""
import numpy as np
import pytest
import torch

from common import built
from ra_stgnn import regimes
from ra_stgnn.datasets import prepare
from ra_stgnn.graphs import build_graph
from ra_stgnn.models import SPECS, build_model, edge_softmax
from ra_stgnn.ncio import NCFile
from ra_stgnn.preprocess import daily_means
from ra_stgnn.splits import split_masks
from ra_stgnn.train import make_batch, multitask_loss


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    cfg, proc = built(tmp_path_factory)
    prepared = prepare(proc, cfg)
    graph = build_graph(proc["lat"], proc["lon"], proc["elevation"],
                        prepared.rain[prepared.masks["train"]], 4, 150.0, 4)
    return cfg, proc, prepared, graph


def test_daily_window_ends_at_03utc():
    times = np.arange(np.datetime64("2000-06-01T00"), np.datetime64("2000-06-04T00"),
                      np.timedelta64(1, "h")).astype("datetime64[s]")
    values = np.arange(len(times), dtype=np.float32)[:, None]
    dates, means = daily_means(times, values, 3)
    # Day 2 June covers (1 June 03h, 2 June 03h], i.e. hours 4..27 after the start.
    assert dates[0] == np.datetime64("2000-06-02")
    assert means[0, 0] == pytest.approx(np.arange(4, 28).mean())
    assert np.datetime64("2000-06-01") not in dates and len(dates) == 2


def test_future_changes_do_not_reach_current_inputs(data):
    cfg, proc, prepared, graph = data
    issue = prepared.samples["val"][10]
    changed = dict(proc, rain=proc["rain"].copy(), atm=proc["atm"].copy())
    changed["rain"][issue + 1:] = changed["rain"][issue + 1:] * 5 + 100
    changed["atm"][issue + 1:] = changed["atm"][issue + 1:] * 3 - 7
    other = prepare(changed, cfg)
    for name in ("x", "context", "wind", "regime"):
        np.testing.assert_array_equal(getattr(other, name)[:issue + 1], getattr(prepared, name)[:issue + 1])
    graph2 = build_graph(proc["lat"], proc["lon"], proc["elevation"],
                         other.rain[other.masks["train"]], 4, 150.0, 4)
    np.testing.assert_array_equal(graph.src, graph2.src)
    np.testing.assert_array_equal(graph.attr, graph2.attr)

    torch.manual_seed(0)
    model = build_model("full", prepared, graph, proc["row"], proc["col"], cfg["model"]).eval()
    outputs = []
    for p in (prepared, other):
        batch = make_batch(p, np.array([issue]), "cpu")
        with torch.no_grad():
            outputs.append(model(batch["x"], batch["context"], batch["context_seq"], batch["wind"]))
    for a, b in zip(*outputs):
        torch.testing.assert_close(a, b)


def test_training_statistics_ignore_test_data(data):
    cfg, proc, prepared, _ = data
    test_days = split_masks(proc["dates"], cfg)["test"]
    changed = dict(proc, rain=proc["rain"].copy(), atm=proc["atm"].copy())
    changed["rain"][test_days] *= 10
    changed["atm"][test_days] += 1000
    other = prepare(changed, cfg)
    np.testing.assert_array_equal(other.thresholds, prepared.thresholds)
    np.testing.assert_array_equal(other.static, prepared.static)
    assert other.meta["atm_mean"] == prepared.meta["atm_mean"]
    assert other.meta["atm_std"] == prepared.meta["atm_std"]
    train = prepared.masks["train"]
    np.testing.assert_array_equal(other.clim_p[train], prepared.clim_p[train])


def test_inverse_scaling_restores_units(data):
    _, proc, prepared, _ = data
    valid = np.isfinite(proc["rain"])
    np.testing.assert_allclose(np.expm1(prepared.x[..., 0])[valid], proc["rain"][valid], rtol=1e-4, atol=1e-3)
    restored = prepared.x[..., prepared.atm_channels] * np.array(prepared.meta["atm_std"]) \
        + np.array(prepared.meta["atm_mean"])
    finite = np.isfinite(proc["atm"])
    error = np.abs(restored - proc["atm"]) / np.array(prepared.meta["atm_std"])
    assert error[finite].max() < 1e-3  # float32 round trip, in standard deviations


def test_fill_values_become_missing_nodes(data):
    _, proc, _, _ = data
    assert not np.any(proc["rain"] < 0)
    assert len(proc["lat"]) == 9 * 9  # the permanently missing corner lies outside this domain


def test_sample_windows_and_splits(data):
    cfg, _, prepared, _ = data
    targets = [set((prepared.dates[i + prepared.lead]).tolist()) for i in prepared.samples.values()]
    assert sum(len(t) for t in targets) == len(set().union(*targets))
    day_ok = np.isfinite(prepared.rain).any(axis=1)
    for issue in prepared.samples.values():
        for t in issue[:50]:
            assert day_ok[t - prepared.history + 1:t + 1].all()  # no season gap inside a window
    bad = dict(cfg, splits=dict(cfg["splits"], val={"years": [2001, 2002]}))
    with pytest.raises(ValueError, match="more than one split"):
        split_masks(prepared.dates, bad)


def test_missing_targets_do_not_affect_loss(data):
    cfg, _, prepared, _ = data
    batch = make_batch(prepared, prepared.samples["train"][:2], "cpu")
    batch["mask"][:, :5] = False
    rain_hat = torch.rand_like(batch["rain"])
    logit = torch.randn_like(batch["rain"])
    first = multitask_loss(rain_hat, logit, None, batch, SPECS["dynamic"], cfg["train"], 1.0)
    batch["rain"][:, :5] = 999
    batch["event"][:, :5] = 1
    second = multitask_loss(rain_hat, logit, None, batch, SPECS["dynamic"], cfg["train"], 1.0)
    assert first == second


def test_directed_wind_alignment():
    lat, lon = np.array([20.0, 20.0]), np.array([77.0, 77.25])  # node 0 is west of node 1
    graph = build_graph(lat, lon, np.zeros(2), np.random.default_rng(0).random((10, 2)), 1, 100.0, 0)
    eastward = np.array([[5.0, 0.0], [5.0, 0.0]])
    direction = eastward / np.linalg.norm(eastward, axis=1, keepdims=True)
    align = (direction[graph.src] * graph.unit).sum(axis=1)
    by_edge = {(int(s), int(d)): a for s, d, a in zip(graph.src, graph.dst, align)}
    assert by_edge[(0, 1)] == pytest.approx(1.0, abs=1e-3)   # wind blows from source to destination
    assert by_edge[(1, 0)] == pytest.approx(-1.0, abs=1e-3)
    assert by_edge[(0, 0)] == 0.0


def test_edge_softmax_sums_to_one():
    group = torch.tensor([0, 0, 0, 1, 1])
    weights = edge_softmax(torch.tensor([1.0, 50.0, -3.0, 0.0, 0.0]), group, 2)
    np.testing.assert_allclose(torch.zeros(2).index_add(0, group, weights), [1, 1], rtol=1e-6)
    assert weights[3] == pytest.approx(0.5)


def test_states_are_never_back_labelled():
    z = np.array([0.0, 2, 2, 2, 2, 0, -2, -2, -2])
    labels = regimes.trailing_states(z)
    assert labels.tolist() == [-1, -1, 0, regimes.WET, regimes.WET, 0, 0, 0, regimes.DRY]
    assert regimes.trailing_states(np.array([0.6, 0.6, 0.6, -0.6]), threshold=0.5, days=3).tolist() == [-1, -1, regimes.WET, 0]
    assert regimes.transition_flags(labels)[3] and not regimes.transition_flags(np.zeros(9, int)).any()


def test_empty_file_is_reported(tmp_path):
    path = tmp_path / "RF25_indselect_rfp25.nc"
    path.touch()
    with pytest.raises(ValueError, match="empty"):
        NCFile(path)


def _fit(model, batch, cfg, steps):
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(steps):
        optimiser.zero_grad()
        rain, logit, gate = model(batch["x"], batch["context"], batch["context_seq"], batch["wind"])
        loss = multitask_loss(rain, logit, gate, batch, SPECS["full"], cfg["train"], 1.0)
        loss.backward()
        optimiser.step()
        losses.append(float(loss.detach()))
    return losses


def test_one_batch_can_be_overfitted(data):
    cfg, proc, prepared, graph = data
    torch.manual_seed(0)
    model = build_model("full", prepared, graph, proc["row"], proc["col"], dict(cfg["model"], dropout=0.0))
    batch = make_batch(prepared, prepared.samples["train"][:4], "cpu")
    losses = _fit(model, batch, cfg, 150)
    assert losses[-1] < 0.3 * losses[0]


def test_shuffled_target_control_has_no_skill(data):
    from ra_stgnn.metrics import average_precision

    cfg, proc, prepared, graph = data
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    model = build_model("dynamic", prepared, graph, proc["row"], proc["col"], cfg["model"])
    train_issue = prepared.samples["train"]
    val = make_batch(prepared, prepared.samples["val"], "cpu")

    def skill(shuffle):
        torch.manual_seed(0)
        model_ = build_model("dynamic", prepared, graph, proc["row"], proc["col"], cfg["model"])
        optimiser = torch.optim.Adam(model_.parameters(), lr=0.01)
        for step in range(60):
            batch = make_batch(prepared, rng.choice(train_issue, 16), "cpu")
            if shuffle:
                order = rng.permutation(batch["rain"].numel())
                for key in ("rain", "event"):
                    batch[key] = batch[key].flatten()[order].reshape(batch[key].shape)
            optimiser.zero_grad()
            out = model_(batch["x"], batch["context"], batch["context_seq"], batch["wind"])
            multitask_loss(*out, batch, SPECS["dynamic"], cfg["train"], 1.0).backward()
            optimiser.step()
        model_.eval()
        with torch.no_grad():
            logit = model_(val["x"], val["context"], val["context_seq"], val["wind"])[1]
        return average_precision(logit.numpy().ravel(), val["event"].numpy().ravel())

    prevalence = float(val["event"].mean())
    real, shuffled = skill(False), skill(True)
    assert real > 2 * prevalence
    assert shuffled < 0.6 * real


def test_single_step_orography_file_is_used(tmp_path):
    import h5py

    from common import tiny_config
    from ra_stgnn.preprocess import build

    cfg = tiny_config(tmp_path)
    with h5py.File(tmp_path / "data" / "era5_orography.nc", "w") as f:
        t = f.create_dataset("valid_time", data=np.array([960000000]))
        t.attrs["units"] = "seconds since 1970-01-01"
        f.create_dataset("latitude", data=np.arange(22.5, 19.49, -0.25))
        f.create_dataset("longitude", data=np.arange(76.5, 79.51, 0.25))
        f.create_dataset("z", data=np.full((1, 13, 13), 4903.325, dtype=np.float32))
    np.testing.assert_allclose(build(cfg)["elevation"], 500.0, rtol=1e-5)


def test_derived_predictors_survive_a_missing_one(tmp_path):
    from common import tiny_config
    from ra_stgnn.preprocess import build

    cfg = tiny_config(tmp_path)
    cfg["data"].update(variables=["u850", "v850", "q850", "absent", "vort850", "mfc850"],
                       require_all_variables=False)
    proc = build(cfg)
    assert proc["variables"].tolist() == ["u850", "v850", "q850", "vort850", "mfc850"]
    assert np.nanstd(proc["atm"][..., 3]) > 0 and np.nanstd(proc["atm"][..., 4]) > 0


def test_extra_training_days_add_samples_only(data):
    cfg, proc, prepared, _ = data
    extra = dict(cfg, time=dict(cfg["time"], extra_train=[["2000-05-10", "2000-05-31"]]))
    more = prepare(proc, extra)
    assert len(more.samples["train"]) == len(prepared.samples["train"]) + 22
    np.testing.assert_array_equal(more.thresholds, prepared.thresholds)
    np.testing.assert_array_equal(more.x, prepared.x)
    bad = dict(cfg, time=dict(cfg["time"], extra_train=[["2002-06-01", "2002-06-02"]]))
    with pytest.raises(ValueError, match="overlaps"):
        prepare(proc, bad)


def test_upstream_predictors_come_from_the_offset_point(tmp_path):
    from common import tiny_config
    from ra_stgnn.preprocess import build

    cfg = tiny_config(tmp_path)
    cfg["data"].update(variables=["u850", "msl"], upstream=[-0.25, 0.5])
    proc = build(cfg)
    assert proc["variables"].tolist() == ["u850", "msl", "u850_up", "msl_up"]
    at = {(la, lo): i for i, (la, lo) in enumerate(zip(proc["lat"], proc["lon"]))}
    here, there = at[(21.0, 78.0)], at[(20.75, 78.5)]
    np.testing.assert_allclose(proc["atm"][:, here, 3], proc["atm"][:, there, 1])
