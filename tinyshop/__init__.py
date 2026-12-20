"""TinyShop on PyDES v0.5. Importing this package puts pydes_v05 on sys.path."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYDES_DIR = os.path.join(ROOT, "pydes_v05")
if PYDES_DIR not in sys.path:
    sys.path.insert(0, PYDES_DIR)

# Windows: torch must be loaded before PyQt5 (which DES.py imports through
# ConnectMQ), otherwise torch's c10.dll fails to initialise (WinError 1114).
import torch  # noqa: E402,F401
