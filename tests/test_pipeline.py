import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finnews_sentiment import pipeline  # noqa: E402


def test_steps_order_and_cli_validation():
    assert pipeline.STEPS == ["data", "prep", "baseline", "improved", "errors", "demo"]
    with pytest.raises(SystemExit):
        pipeline.main(["--steps", "unknown"])


@pytest.mark.skipif(not (pipeline.config.MODELS_DIR / "best_model.joblib").exists(), reason="нет models/best_model.joblib")
def test_demo_step_runs(capsys):
    pipeline.main(["--steps", "demo"])
    out = capsys.readouterr().out
    assert "Совпало с ожиданием" in out
