"""Build a self-contained offline Answer lab with standard-library Python."""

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
        default=Path("runsets/results/answer_lab.json.gz"),
        help="Released Answer lab data (%(default)s)",
    )
    a = p.parse_args()
    write(load(a.data), a.out, screen="answers")
    print(a.out.resolve().as_uri())


if __name__ == "__main__":
    main()
