"""Optional browser regression checks. Run with python -m tests.browser_explorer."""

import gzip
import json
import os
import tempfile
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from olmicro_explorer.explorer import server
from olmicro_explorer.explorer.export import export
from olmicro_explorer.explorer.workspace import Workspace
from tests.test_explorer import FINDING, make_run, write_json


def wait(page, expression):
    # Keep the site's CSP enabled, including its ban on eval().
    deadline = time.monotonic() + 10
    while not page.evaluate(expression):
        if time.monotonic() > deadline:
            raise AssertionError(
                (expression, page.url, page.locator("main").inner_text()[:150])
            )
        time.sleep(0.05)


def check(browser, url, root=None):
    page = browser.new_page()
    page.set_default_timeout(9000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "console",
        lambda msg: (
            errors.append((msg.text, msg.location)) if msg.type == "error" else None
        ),
    )
    page.goto(url + "#/r1/overview")
    wait(page, "window.OLX?.state.catalog?.run.id === 'r1'")
    page.evaluate("location.hash = '#/r1/overview?metric=other'")
    wait(page, "OLX.state.view.overview.metric === 'other'")
    page.go_back()
    wait(page, "OLX.state.view.overview.metric === ''")
    page.evaluate("location.hash = '#/r1/studies'")
    with page.expect_popup() as popup:
        page.locator('.study-grid a[data-key="mechanics.html"]').click()
    classic = popup.value
    classic.get_by_text("Return to library").click()
    expect(classic.locator(".study-grid a")).to_have_count(2)
    classic.close()
    expect(page.locator(".study-grid a")).to_have_count(2)
    page.locator("#studies-q").fill("punctuation")
    expect(page.locator(".study-grid a")).to_have_count(1)
    page.locator('.study-grid a[data-key="reward"]').click()
    expect(page.locator(".lab-trace")).to_have_count(2)
    page.locator(".lab-words button").first.click()
    expect(page.locator(".lab-trace").first).to_contain_text("Token 1 of 2")
    page.locator("select[data-change=filter]").select_option("split")
    expect(page.locator(".lab-dots button")).to_have_count(1)
    page.evaluate("location.hash = '#/r1/examples'")
    expect(page.locator(".ex-policy")).to_have_count(2)
    expect(page.locator(".ex-detail")).to_contain_text("B − A")
    page.locator("select[data-change=show]").select_option("different")
    expect(page.locator(".ex-options button")).to_have_count(1)
    page.locator("#example-q").fill("unmatched")
    expect(page.locator("main")).to_contain_text("No matching examples")
    page.locator('[data-click="clear"]').click()
    expect(page.locator(".ex-options button")).to_have_count(2)
    page.evaluate("location.hash = '#/runs'")
    row = page.locator('tr[data-click="sel:r2"]')
    row.press("Space")
    expect(row).to_have_attribute("aria-selected", "true")
    row.press("Enter")
    expect(row).to_have_attribute("aria-selected", "false")
    if root:
        wait(page, "OLX.state.live.connected")
        page.evaluate("location.hash = '#/r2/overview'")
        wait(page, "OLX.state.catalog?.run.id === 'r2'")
        make_run(root / "alignment/runs/r1", seed=19)
        wait(page, "!OLX.data.peek('r1','catalog',OLX.state.setId)")
        page.evaluate("location.hash = '#/r1/overview'")
        wait(page, "OLX.state.catalog?.run.seed === 19")
        page.evaluate("location.hash = '#/set/demo'")
    page.evaluate("location.hash = '#/r1/findings'")
    page.locator("#find-q").fill("matching")
    expect(page.locator(".finding")).to_have_count(2)
    page.locator("#find-q").blur()
    page.keyboard.press("j")
    expect(page.locator(".finding.on")).to_have_attribute("data-key", "last")
    page.keyboard.press("k")
    expect(page.locator(".finding.on")).to_have_attribute("data-key", "first")
    if root:
        save_set(root, "Updated matching finding")
        expect(page.locator(".finding.on")).to_contain_text(
            "Updated matching finding", timeout=12000
        )
    page.close()
    assert not errors, errors


def save_set(root, title):
    write_json(
        root / "runsets/demo.json",
        {
            "title": "Demo",
            "runs": [{"path": "alignment/runs/r1"}, {"path": "alignment/runs/r2"}],
            "findings": [
                {**FINDING, "id": "first", "title": title},
                {**FINDING, "id": "hidden"},
                {**FINDING, "id": "last", "title": "Another matching finding"},
            ],
        },
    )


class StaticHandler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass


def main():
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        root = Path(tmp)
        for run in ("r1", "r2"):
            make_run(root / "alignment/runs" / run)
        (root / "alignment/runs/r1/mechanics.html").write_text(
            '<head><title>Test</title></head><a href="index.html">Return to library</a>'
        )
        write_json(
            root / "alignment/runs/r1/research.json",
            {
                "schema": "olmicro-explorer/research@1",
                "plans": {"prefix": {}},
                "prefix": [
                    {
                        "id": "X1",
                        "cue": "user-false",
                        "style": "plain",
                        "prompt": "Choose",
                        "frame": "archive",
                        "right": {"tokens": ["Blue", "."], "ai": [1, 2], "human": [2, 1]},
                        "wrong": {"tokens": ["Red", "."], "ai": [2, 1], "human": [1, 2]},
                    }
                ],
            },
        )
        speaker = root / "alignment/runs/r1/speaker"
        speaker.mkdir()
        with gzip.open(speaker / "matrix.json.gz", "wt") as f:
            json.dump(
                {
                    "meta": {
                        "rows": [{"id": "T01", "values": ["red", "green"]}],
                        "cells": [
                            ["none", "alone", "shown"],
                            ["none", "alone", "hidden"],
                        ],
                        "texts": ["What color?", "What color with no record?"],
                    },
                    "results": {
                        "sft": {"scores": [[0.7, 0.1, 0.2, 0.9], [0.2, 0.2, 0.6, 0.5]]},
                        "dpo_ai": {
                            "scores": [[0.2, 0.7, 0.1, 0.2], [0.1, 0.1, 0.8, 0.3]]
                        },
                    },
                },
                f,
            )
        save_set(root, "First matching finding")
        ws = Workspace(root)
        export(ws, "demo", root / "site")
        browser = pw.chromium.launch(channel=os.getenv("CHROME_CHANNEL"))
        check(browser, (root / "site/index.html").as_uri())
        # Mimic project Pages, which serves the site below the host root.
        with ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(StaticHandler, directory=root)
        ) as hosted:
            threading.Thread(target=hosted.serve_forever, daemon=True).start()
            try:
                check(browser, f"http://127.0.0.1:{hosted.server_port}/site/index.html")
            finally:
                hosted.shutdown()
        httpd, explorer = server.make_server(ws, port=0, quiet=True, interval=0.2)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            check(browser, f"http://127.0.0.1:{httpd.server_address[1]}/", root)
        finally:
            explorer.stop()
            httpd.shutdown()
            httpd.server_close()
            browser.close()
        print("Offline, hosted and live browser checks passed.")


if __name__ == "__main__":
    main()
