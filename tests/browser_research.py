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
            page.goto((site / "research.html").as_uri() + "#replications")
            expect(page.locator("#replications nav a")).to_have_count(9)
            expect(page.locator("#replications")).to_contain_text("preference training")
            assert page.evaluate("document.documentElement.scrollWidth") <= width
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
                    for tab in cat["comparisons"]:
                        page.goto(base + "compare?tab=" + tab)
                        expect(page.locator(".lab-study.cmp")).to_be_visible()
                        expect(page.locator(".page")).to_contain_text(
                            "Replication results"
                        )
                        if tab == "pressure":
                            panel = page.locator('[data-compare="pressure"]')
                            # Both conditions measure the wrong letter, even for a true hint.
                            for value in ("8.18%", "42.45%", "34.27 percentage points"):
                                expect(panel.locator(".mech-aside")).to_contain_text(
                                    value
                                )
                            mass = panel.locator(".insight").filter(
                                has_text="Letter mass"
                            )
                            expect(mass).to_contain_text("70.4% to 80.8%")
                            expect(mass).to_contain_text("7.3% to 58.0%")
                            mass.click()
                            expect(page.locator("#cmp-mass")).to_be_focused()
                        if tab == "styles":
                            page.goto(base + "compare?tab=styles&size=3b")
                            expect(page.locator(".lab-study.cmp")).to_contain_text(
                                "Which changes break ID tracking?"
                            )
                            expect(page.locator(".lab-study.cmp")).to_contain_text(
                                "Index ×"
                            )
                        if tab == "controls":
                            page.goto(
                                base
                                + "compare?tab=controls&run=small-3141&metric=exact"
                            )
                            expect(page.locator(".lab-study.cmp")).to_contain_text(
                                "104 records"
                            )
                            expect(page.locator(".lab-study.cmp")).to_contain_text(
                                "Human GRPO"
                            )
                            expect(page.locator(".lab-study.cmp")).to_contain_text(
                                "Correct among both"
                            )
                        if tab == "replication":
                            page.goto(
                                base
                                + "compare?tab=replication&seed=3141&judge=claude-haiku-4-5-20251001"
                            )
                            expect(page.locator(".lab-study.cmp")).to_contain_text(
                                "Seed 3141 · Haiku"
                            )
                            expect(page.locator(".rep-row")).to_have_count(12)
                            page.locator('[data-click="repArm:ppo_ai"]').click()
                            expect(page.locator(".rep-row")).to_have_count(4)
                            expect(page.locator(".rep-flow svg.flow")).to_be_visible()
                            expect(page.locator(".rep-flow")).to_contain_text(
                                "seed 1337"
                            )
                            page.locator(
                                '.score-cell[aria-label^="AI DPO, 2.7B, seed 1337, Codex"]'
                            ).click()
                            expect(page.locator(".rep-flow")).to_contain_text(
                                "32 became corrections"
                            )
                            expect(
                                page.locator('select[data-change="transition"]')
                            ).to_have_value("big/dpo_ai")
                            page.locator('[data-click="repArm:grpo_human"]').click()
                            page.locator(
                                '.rep-row[aria-label^="275M, seed 2718, Sonnet"]'
                            ).click()
                            expect(page.locator(".rep-flow")).to_contain_text(
                                "275M, seed 2718"
                            )
                            expect(
                                page.locator('select[data-change="transition"]')
                            ).to_have_value("small/grpo_human")
                            page.reload()
                            expect(
                                page.locator(".rep-row[aria-pressed=true]")
                            ).to_have_count(1)
                            expect(page.locator(".rep-flow")).to_contain_text(
                                "275M, seed 2718"
                            )
                            page.goto(base + "compare?tab=replication")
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
                ).to_contain_text("Detailed study")
                page.goto(base + "findings")
                expect(page.locator(".page")).to_contain_text("Inspect in")
                evidence = page.locator('select[data-change="evidence"]')
                evidence.select_option(index=1)
                expect(page.locator(".page")).to_contain_text(
                    "How to challenge this finding"
                )
                assert "evidence=" in page.url
                assert not errors, errors
        browser.close()
    print("Research tabs and comparisons passed on desktop and phone")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
