"""Start the CorrSurf desktop application.

    python corrsurf_gui.py                      # empty window
    python corrsurf_gui.py image1.tif image2.tif
    python corrsurf_gui.py settings.json
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from corrsurf.gui.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
