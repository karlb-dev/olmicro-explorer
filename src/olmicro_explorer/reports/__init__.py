"""Rebuild a run's offline HTML reports and stage the public 2.7B report."""

from pathlib import Path

# Every offline page inlines this stylesheet.
STYLESHEET = Path(__file__).with_name("report.css")
