"""Exercise the public model picker, guided comparisons, search and direct links."""

import json
import os
import re
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

PROCESS_LABELS = re.compile(
    r"\bround[ -]?\d+\b|classic report|exported snapshot|run folders|"
    r"pages-revision|^snapshot$|^jobs$|^workspace$",
    flags=re.IGNORECASE | re.MULTILINE,
)


def run(site):
    models = json.loads((site / "explorer.json").read_bytes())["runs"]
    index = (site / "index.html").as_uri()
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=os.getenv("CHROME_CHANNEL"))
        page = browser.new_page()
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.set_default_timeout(10000)

        def inspect_view():
            assert not PROCESS_LABELS.search(page.locator("body").inner_text()), (
                page.url
            )
            assert page.evaluate(
                "document.documentElement.scrollWidth <= innerWidth"
            ), page.url

        for width, model in zip((1440, 390), models, strict=True):
            page.set_viewport_size({"width": width, "height": 860})
            page.goto(index + "#/runs")
            link = page.locator(f'a[href="#/{model["id"]}/overview"]').filter(
                has_text="Explore"
            )
            expect(link).to_be_visible()
            inspect_view()
            link.click()
            expect(page.locator(".learning-path")).to_be_visible()
            inspect_view()
            home = page.url
            for topic in ("rewards", "features", "circuits"):
                page.goto(home)
                button = page.locator(f'[data-click="topic:{topic}"]')
                button.click()
                expect(button).to_have_attribute("aria-pressed", "true")
                steps = page.locator(".lesson-steps a")
                expect(steps).to_have_count(3)
                links = [
                    (a.get_attribute("href"), a.get_attribute("data-key"))
                    for a in steps.all()
                ]
                for href, tab in links:
                    page.goto(index + href)
                    panel = page.locator(
                        f'[data-method="{tab}"], [data-answers="{tab}"]'
                    )
                    expect(panel.locator(".card").first).to_be_visible()
                    inspect_view()
            page.goto(index + f"#/{model['id']}/studies")
            cards = page.locator(".study-grid a")
            expect(cards.first).to_be_visible()
            assert cards.count() >= 29
            inspect_view()
            page.locator("#studies-q").fill("sparse autoencoder")
            expect(cards).to_have_count(2)
            page.locator('[data-key="answers-codes"]').click()
            expect(page.locator('[data-answers="codes"]')).to_be_visible()
            page.locator('[data-click="app.palette"]').click()
            page.locator("#pal-q").fill("final block")
            page.locator("#pal-q").press("Enter")
            expect(page.locator('[data-answers="terminal"]')).to_be_visible()
            page.reload()
            expect(page.locator('[data-answers="terminal"]')).to_be_visible()
            print("Learning paths and study search passed", width)
        for prompt, quote in ((165, "Brasília"), (161, "shades of gray")):
            page.goto(index + f"#/colab-3b--seed-1337/behavior?sel={prompt}&show=pair")
            expect(page.locator(".beh-reply.pair")).to_have_count(2)
            expect(page.locator('.beh-reply[data-key="dpo_ai"]')).to_contain_text(quote)
        page.goto((site / "research.html").as_uri())
        assert not PROCESS_LABELS.search(page.locator("body").inner_text())
        browser.close()
    assert not errors, errors


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
