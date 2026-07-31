# lets pytest import make_spectrograms.py (repo root) from tests/ without
# needing to install this project as a package
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
