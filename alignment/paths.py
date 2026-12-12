"""Local inputs shared by the training commands and the Colab packer."""

import os
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
EXPERIMENTS = Path(os.environ.get("OLMICRO_EXPERIMENTS", DATA / "experiments")).expanduser()
CERTAINTY = Path(
    os.environ.get("OLMICRO_CERTAINTY", DATA / "certainty_calibration_items.csv")
).expanduser()
