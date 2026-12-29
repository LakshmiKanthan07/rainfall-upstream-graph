"""Every model trains, evaluates and reports on synthetic data; the test lock holds."""
import numpy as np
import pytest
import yaml

import run
from common import TINY, tiny_config
from ra_stgnn.experiment import Experiment
from ra_stgnn.models import SPECS, count_parameters
from ra_stgnn.preprocess import build

ALL_MODELS = ["persistence", "xgboost", *SPECS]


def test_full_pipeline(tmp_path):
    cfg = tiny_config(tmp_path, models=ALL_MODELS)
    build(cfg)
    exp = Experiment(cfg)
    for name in ALL_MODELS:
        for seed in exp.seeds(name):
            exp.fit(name, seed)

    full = count_parameters(exp._model("full"))
    assert abs(count_parameters(exp._model("capacity_shared")) - full) < 0.1 * full

    with pytest.raises(PermissionError):
        exp.evaluate("test")
    summary = exp.evaluate("test", unlock_test=True)
    assert (exp.out / "test_access.log").exists()
    assert {row["model"] for row in summary} == {"no_event", "climatology", *ALL_MODELS}
    assert all(np.isfinite(row["brier"]) and np.isfinite(row["mae"]) for row in summary)

    from ra_stgnn.report import make_report
    folder = make_report(exp, "test")
    for name in ("summary.csv", "bootstrap.csv", "strata.csv", "event_inventory.csv",
                 "shift_diagnostics.csv", "case_studies.csv", "results.md",
                 "figures/pr_curves.png", "figures/reliability.png", "figures/gate_weights.png"):
        assert (folder / name).stat().st_size > 0, name


def test_command_line(tmp_path):
    cfg = tiny_config(tmp_path)
    user = {**TINY, "name": "cli", "output_dir": str(tmp_path / "cli"), "lock_test": False,
            "models": ["persistence", "full"],
            "data": {"era5_dir": cfg["data"]["era5_dir"], "imd_dir": cfg["data"]["imd_dir"]}}
    path = tmp_path / "cli.yaml"
    path.write_text(yaml.safe_dump(user), encoding="utf-8")
    run.main(["all", "--config", str(path)])
    assert (tmp_path / "cli" / "eval" / "test" / "results.md").exists()
