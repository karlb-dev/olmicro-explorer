"""Olmicro Explorer app: one local-first explorer for many runs.

build      explorer data for one run, one error boundary per module
findings   claims stored with a run set, rechecked against the data
runs       run discovery, state and change fingerprints
workspace  run roots and saved run sets
server     live mode (`olexp serve`)
export     static sites with embedded data (`olexp export`, `olexp check`)
web/       the app itself: plain scripts, no build step, no network
"""
