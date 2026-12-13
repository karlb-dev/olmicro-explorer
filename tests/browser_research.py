"""Exercise released comparisons in both layouts without a model or API credentials."""

import json
import os
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def run(site):
    errors = []
    meta = json.loads((site / "explorer.json").read_bytes())
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.getenv("CHROME_CHANNEL"))
        page = browser.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console",
            lambda msg: errors.append(msg.text[:180]) if msg.type == "error" else None,
        )
        for width in (1340, 390):
            page.set_viewport_size({"width": width, "height": 920})
            for r in meta["runs"]:
                cat = json.loads(
                    (site / "data" / r["id"] / "catalog.json").read_bytes()
                )
                base = (site / "index.html").as_uri() + "#/" + r["id"] + "/"
                for tab in cat["experiments"]:
                    page.goto(base + "research?tab=" + tab)
                    expect(page.locator(".lab-study")).to_be_visible()
                    assert (
                        page.evaluate("document.documentElement.scrollWidth") <= width
                    ), tab
                    if tab == "reward":
                        if width == 390:
                            assert page.locator(".lab-source-table").first.evaluate(
                                "el=>el.scrollWidth<=el.clientWidth+1"
                            )
                        page.screenshot(
                            path=str(site.parent / f"reward-new-{width}.png")
                        )
                page.goto(base + "pressure?tab=bands")
                bands = page.locator(".pr-bands tbody tr")
                expect(bands).to_have_count(35)
                bands.first.click()
                expect(page.locator(".pr-norms").first).to_be_visible()
                assert page.evaluate("document.documentElement.scrollWidth") <= width
                page.goto(base + "pressure?tab=lens")
                expect(page.locator(".pr-events")).to_contain_text("Sustained from")
                page.locator(".pr-events summary").click()
                expect(page.locator(".pr-event-table tbody tr")).to_have_count(40)
                page.goto(base + "compare?tab=replication")
                expect(page.locator(".cmp-stack").first).to_be_visible()
                if r is meta["runs"][0]:
                    for tab in (
                        "replication",
                        "styles",
                        "pressure",
                        "signals",
                        "selection",
                        "dynamics",
                        "costs",
                        "transfer",
                        "controls",
                    ):
                        if (
                            tab == "controls"
                            and not json.loads(
                                (site / "data" / r["id"] / "compare.json").read_bytes()
                            )["control"]
                        ):
                            continue
                        page.goto(base + "compare?tab=" + tab)
                        expect(page.locator(".lab-study.cmp")).to_be_visible()
                        page.wait_for_timeout(100)
                        assert (
                            page.evaluate("document.documentElement.scrollWidth")
                            <= width
                        ), tab
                        page.screenshot(
                            path=str(site.parent / f"{tab}-new-{width}.png")
                        )
                        for select in page.locator(".lab-study.cmp select").all():
                            if select.locator("option").count() > 1:
                                select.select_option(index=1)
                                expect(page.locator(".lab-study.cmp")).to_be_visible()
                page.goto(base + "studies")
                expect(
                    page.locator(".study-grid a[target=_blank]").first
                ).to_contain_text("Classic report")
                page.goto(base + "findings")
                expect(page.locator(".page")).to_contain_text("Inspect in")
                evidence = page.locator('select[data-change="evidence"]')
                evidence.select_option(index=1)
                expect(page.locator(".page")).to_contain_text("How to challenge this finding")
                assert "evidence=" in page.url
                assert not errors, errors
        browser.close()
    print("Research tabs and comparisons passed on desktop and phone")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
