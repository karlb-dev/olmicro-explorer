"""Rebuild every available study page and the offline explorer for a saved run.

    python -m olmicro_explorer.reports alignment/runs/comparison-275m
"""

from .build import main

main()
