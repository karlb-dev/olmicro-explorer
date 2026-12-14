"""Local inputs shared by the training commands and the Colab packer."""

import os
from pathlib import Path

# Keep local artifacts out of the package and preserve existing run paths.
PACKAGE = Path(__file__).resolve().parents[1]
_workspace = PACKAGE.parents[1] if PACKAGE.parent.name == "src" else Path.cwd()
WORKSPACE = Path(os.environ.get("OLMICRO_WORKSPACE", _workspace)).expanduser().resolve()
DATA = WORKSPACE / "alignment/data"
RUNS = WORKSPACE / "alignment/runs"
EXPERIMENTS = Path(os.environ.get("OLMICRO_EXPERIMENTS", DATA / "experiments")).expanduser()
CERTAINTY = Path(
    os.environ.get("OLMICRO_CERTAINTY", DATA / "certainty_calibration_items.csv")
).expanduser()
