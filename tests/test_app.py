from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_app_loads_without_errors():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("Sightline" in m.value for m in at.markdown)
    assert len(at.tabs) == 3 and len(at.slider) >= 2
