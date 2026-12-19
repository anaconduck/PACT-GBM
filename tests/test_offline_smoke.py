import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from pact_gbm.cli import main, parser


def test_import_and_all_cli_help_offline():
    with patch.object(socket.socket, "connect", side_effect=AssertionError("network forbidden")):
        import pact_gbm

        assert pact_gbm.__version__
        with pytest.raises(SystemExit) as result:
            parser().parse_args(["--help"])
        assert result.value.code == 0
        commands = [
            "audit",
            "prepare",
            "extract-features",
            "make-splits",
            "smoke",
            "train",
            "evaluate",
            "experiment",
            "report",
            "benchmark",
            "export-mri",
            "predict-mri",
            "explain",
        ]
        for command in commands:
            with pytest.raises(SystemExit) as result:
                parser().parse_args([command, "--help"])
            assert result.value.code == 0


def test_dry_run_writes_no_results(config, tmp_path):
    from pact_gbm.training.experiments import experiment

    before = set(tmp_path.rglob("*"))
    result = experiment(config, "anchors", dry_run=True)
    assert result["number_of_jobs"] == 5 * 2 * 2
    assert set(tmp_path.rglob("*")) == before


def test_cli_missing_weights_or_config_useful_error(tmp_path, caplog):
    assert main(["audit", "--config", str(tmp_path / "missing.yaml")]) == 2


@pytest.mark.skipif(
    os.environ.get("PACT_FULL_SMOKE") != "1",
    reason="Bounded full CLI smoke runs separately; set PACT_FULL_SMOKE=1 to include it",
)
def test_full_offline_cli_smoke(tmp_path):
    config = tmp_path / "smoke.yaml"
    config.write_text(
        f"project_root: {tmp_path}\nsynthetic: true\noutput: outputs/smoke\ntraining:\n  max_epochs: 2\n  patience: 2\nmodel:\n  device: cpu\n"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pact_gbm.cli import main; raise SystemExit(main())",
            "smoke",
            "--config",
            str(config),
            "--device",
            "cpu",
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["synthetic"] and report["network_calls"] == 0
    assert report["export"]["max_logit_difference"] <= 1e-6
    stored = Path(report["pact_run"]) / "run.json"
    assert json.loads(stored.read_text())["epochs_completed"] <= 2
