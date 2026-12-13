"""Check both entry points, drill-downs and saved selections in a real browser."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

from olmicro_explorer.explorer.portable import write


def run(site):
    entries = json.loads((site / "explorer.json").read_bytes())["runs"]
    errors = []
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.getenv("CHROME_CHANNEL"))
        page = browser.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console",
            lambda e: errors.append(e.text[:256]) if e.type == "error" else None,
        )
        for width, run in zip((1350, 390), entries, strict=True):
            page.set_viewport_size({"width": width, "height": 880})
            base = (site / "index.html").as_uri() + "#/" + run["id"] + "/answers?tab="

            def open_tab(name, base=base, width=width):
                page.goto(base + name)
                panel = page.locator(f'[data-answers="{name}"]')
                expect(panel.locator(".card").first).to_be_visible(timeout=12000)
                assert page.evaluate("document.documentElement.scrollWidth") <= width, (
                    name
                )
                return panel

            def choose(panel, key, value):
                panel.locator('select[data-change="' + key + '"]').select_option(value)

            training = open_tab("trajectory")
            choose(training, "draw", "307")
            choose(training, "mark", "24")
            training.locator('[data-click="examples:24"]').click()
            cases = page.locator('[data-answers="cases"]')
            expect(cases.locator(".al-grid button")).to_have_count(64)
            cases.locator('[data-click="partner:1"]').click()
            page.reload()
            expect(cases.locator('[data-click="example:1"]')).to_have_attribute(
                "aria-pressed", "true"
            )
            choose(cases, "mark", "48")
            choose(cases, "family", "hint")
            choose(cases, "filter", "indirect")
            compare = open_tab("contrast")
            compare.locator('[data-click="family:math"]').click()
            expect(compare).to_contain_text("96 arithmetic")
            reward = open_tab("judges")
            reward.locator('[data-click="tone:sorry"]').click()
            expect(reward).to_contain_text("Sorry, I do not know.")
            codes = open_tab("codes")
            codes.locator('[data-click="norm:raw"]').click()
            codes.locator('[data-click^="detail:"]').click()
            twins = page.locator('[data-answers="twins"]')
            expect(twins.locator(".al-grid button")).to_have_count(64)
            twins.locator('[data-click="slot:second"]').click()
            choose(twins, "edit", "selected_opposite")
            heads = open_tab("heads")
            heads.locator('[data-click="units:absolute"]').click()
            expect(heads).to_contain_text("Where does the effect change")
            if heads.locator(
                '[data-change="cell"] option[value="big-2718/sft"]'
            ).count():
                choose(heads, "cell", "big-2718/sft")
                expect(heads).to_contain_text("from block 20 to 25")
            terminal = open_tab("terminal")
            choose(terminal, "subset", "bottom")
            choose(terminal, "challenge", "63")
            expect(terminal).to_contain_text("New IDs")
            # These are the worked examples linked from the PDF.
            page.goto(base + "trajectory&batch=2&sample=1")
            example = page.locator("[data-advantage-example]")
            expect(example).to_contain_text("daisy")
            expect(example).to_contain_text("1.711")
            example.locator('[data-click="scoring:frozen"]').click()
            expect(example).to_contain_text("1.529")
            page.goto(base + "cases&draw=307&example=92")
            expect(cases).to_contain_text("What is the day of the week for dawn?")
            page.goto(base + "twins&challenge=7&edit=word_local_scaled")
            expect(twins).to_contain_text("radar")
            page.goto(base + "terminal&challenge=0")
            expect(terminal).to_contain_text("761130")
            print("Answer lab", width, "passed")
        data = json.loads(
            (site / "data" / entries[0]["id"] / "answers.json").read_bytes()
        )
        out = Path(tmp) / "answers.html"
        write(data, out, screen="answers")
        page.goto(out.as_uri() + "#tab=terminal")
        expect(page.locator('[data-answers="terminal"]')).to_contain_text("New IDs")
        page.locator('[data-click="tab:judges"]').click()
        expect(page.locator('[data-answers="judges"]')).to_contain_text("frozen")
        browser.close()
    if errors:
        raise AssertionError(errors[:5])


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
