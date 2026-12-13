"""Build a self-contained offline Answer lab with standard-library Python."""

import argparse
from pathlib import Path

from ..round4.portable import write
from .release import load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path, default=Path("runsets/results/round5.json.gz"))
    a = p.parse_args()
    write(load(a.data), a.out, screen="answers")
    print(a.out.resolve().as_uri())


if __name__ == "__main__":
    main()
