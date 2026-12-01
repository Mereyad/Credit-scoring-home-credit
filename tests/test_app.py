from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
MODEL = Path(__file__).resolve().parents[1] / "models" / "lightgbm.txt"


@pytest.mark.skipif(not MODEL.exists(), reason="run python -m src.train first")
def test_app_scores_an_applicant():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Probability of default" in labels and "Decision" in labels
