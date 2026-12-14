"""Turn the released Methods lab data into one HTML file with only the standard library."""

import argparse
from pathlib import Path

from ...explorer.portable import write
from .release import load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="HTML file to write")
    p.add_argument(
        "--data",
        type=Path,
        default=Path("runsets/results/method_lab.json.gz"),
        help="Released Methods lab data (%(default)s)",
    )
    a = p.parse_args()
    write(load(a.data), a.out)
    print(a.out.resolve().as_uri())


if __name__ == "__main__":
    main()
