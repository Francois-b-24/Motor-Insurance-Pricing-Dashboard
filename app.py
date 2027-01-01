"""Compatibility entry point: the app now lives in ``app/streamlit_app.py``.

Kept so that deployments configured with ``app.py`` as main file keep working.
"""

import runpy
from pathlib import Path

runpy.run_path(
    str(Path(__file__).resolve().parent / "app" / "streamlit_app.py"), run_name="__main__"
)
