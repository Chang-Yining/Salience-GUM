"""Same as run_surprisal.py (same arguments), but never touches the network.

Models must already be in the HF cache; fetch them first with download_models.py.
"""
import os
import runpy
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"  # must be set before transformers is imported
runpy.run_path(str(Path(__file__).parent / "run_surprisal.py"), run_name="__main__")
