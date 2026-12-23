from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.mark.parametrize("source,verdict", [("Demo: checkout test", "SHIP"), ("Demo: slower page", "DO NOT SHIP"),
                                            ("Demo: broken split", "INVALID"), ("Upload CSV", None)])
def test_each_demo(source, verdict):
    at = AppTest.from_file(APP, default_timeout=120).run()
    next(r for r in at.radio if r.label == "Data").set_value(source).run()
    assert not at.exception
    if verdict:
        assert any(f">{verdict}</b>" in m.value for m in at.markdown)
