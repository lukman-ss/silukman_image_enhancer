"""PyInstaller runtime hook — ensure app root is in sys.path."""
import sys
import os

# When running as a PyInstaller bundle, _MEIPASS is the temp extraction dir.
# Add it to sys.path so flat imports (from ui.xxx, from app.xxx) work.
if hasattr(sys, '_MEIPASS'):
    meipass = sys._MEIPASS
    if meipass not in sys.path:
        sys.path.insert(0, meipass)
