"""Smoke tests: every Streamlit page runs end to end without raising."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app"
PAGES = ["Home.py", "pages/1_Explore_Data.py", "pages/2_Model_Comparison.py", "pages/3_Predict.py", "pages/4_Batch_Predictions.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_errors(trained, page):
    at = AppTest.from_file(str(APP / page), default_timeout=120).run()
    assert not at.exception, at.exception


def test_predict_form_produces_a_result(trained):
    at = AppTest.from_file(str(APP / "pages/3_Predict.py"), default_timeout=120).run()
    at.button[0].click().run()
    assert not at.exception
    assert any("Outlook" in m.value for m in at.markdown)
