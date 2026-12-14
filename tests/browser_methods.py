"""Exercise the methods lab from the local file mirror and a portable HTML export."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright

from olmicro_explorer.explorer.portable import write


def run(site):
    errors = []
    runs = json.loads((site / "explorer.json").read_bytes())["runs"]
    with TemporaryDirectory() as temp, sync_playwright() as pw:
        browser = pw.chromium.launch(channel=os.getenv("CHROME_CHANNEL"))
        page = browser.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "console",
            lambda msg: errors.append(msg.text[:150]) if msg.type == "error" else None,
        )
        for width, run in zip([1320, 390], runs, strict=True):
            page.set_viewport_size({"width": width, "height": 880})
            base = (site / "index.html").as_uri() + "#/" + run["id"] + "/methods?tab="
            for tab in [
                "map",
                "decode",
                "inspect",
                "sparse",
                "swap",
                "circuit",
                "training",
                "language",
                "editing",
                "prices",
                "reward",
            ]:
                page.goto(base + tab + "&group=small-2718&size=small")
                region = page.locator(f'[data-method="{tab}"]')
                expect(region.locator(".card").first).to_be_visible()
                if tab == "map":
                    region.locator('[data-click="hint:true"]').click()
                    expect(region).to_contain_text("a true hint")
                    region.locator('rect[data-click="block:3"]').click()
                    expect(region.locator(".dm-insp-head h2")).to_have_text("Block 3")
                    finding = region.locator(".insight[data-click=focus]").first
                    block = json.loads(finding.get_attribute("data-arg"))["block"]
                    finding.click()
                    expect(region.locator(".dm-insp-head h2")).to_have_text(
                        "Block " + block
                    )
                if tab == "decode":
                    region.locator('select[data-change="block"]').select_option("3")
                    expect(region).to_contain_text("Block 3 · shuffled")
                if tab == "inspect":
                    region.locator(".ml-tokens button").last.click()
                    expect(region.locator(".ml-tokens button").last).to_have_attribute(
                        "aria-pressed", "true"
                    )
                    page.reload()
                    expect(region.locator(".ml-tokens button").last).to_have_attribute(
                        "aria-pressed", "true"
                    )
                if tab == "sparse":
                    region.locator('[data-click^="open:"]').first.click()
                    expect(page.locator('[data-method="inspect"]')).to_contain_text(
                        "How did the final state change?"
                    )
                    page.locator('[data-click^="code:"]').first.click()
                    expect(region).to_contain_text("What activates")
                if tab == "swap":
                    region.locator('[data-click="hint:true"]').click()
                    expect(region).to_contain_text("from a true hint")
                    region.locator(".lab-more > summary").click()
                    region.locator('select[data-change="windowStart"]').select_option(
                        "3"
                    )
                if tab == "training":
                    region.locator('select[data-change="track"]').select_option(
                        "reuse_20"
                    )
                    expect(region).to_contain_text("Within-group SD")
                    region.locator('select[data-change="probeStep"]').select_option(
                        "48"
                    )
                    region.locator('select[data-change="caseId"]').select_option("95")
                    expect(region).to_contain_text(
                        "One question across schedules · step 48"
                    )
                    expect(region).to_contain_text("/ 96 identical")
                    region.locator('select[data-change="metric"]').select_option(
                        "Entropy"
                    )
                if tab == "language":
                    region.locator('[data-click="wording:keyword"]').click()
                    expect(region).to_contain_text("Reply with only the keyword")
                if tab == "prices":
                    region.locator('[data-click="mask:masked"]').click()
                    expect(region).to_contain_text("Vs simple rule")
                if tab == "reward":
                    region.locator('[data-click="size:big"]').click()
                    expect(region).to_contain_text("E → Q → H")
                assert page.evaluate("document.documentElement.scrollWidth") <= width, (
                    tab,
                    width,
                )
            # A true-hint recipient reverses the sign. A large negative effect
            # must not be labelled as absence of an effect.
            page.goto(base + "circuit&hint=true&group=big-2718&arm=dpo_ai")
            circuit = page.locator('[data-method="circuit"]')
            expect(circuit.locator(".insights")).to_contain_text("−18.8 points")
            expect(circuit.locator(".ladder")).to_contain_text("Same minus other donor")
            circuit.locator('[data-click="attnTo:final"]').click()
            expect(circuit.locator(".insights")).to_contain_text("the final token")
            circuit.locator(".lab-more > summary").click()
            circuit.locator('[data-click="head:3"]').first.click()
            expect(circuit.locator(".lab-more[open]")).to_be_visible()
            expect(circuit.locator(".hb-detail")).to_contain_text("H3 · effect")
            page.goto(base + "map&group=small-2718&arm=lookup&block=0&tour=hint")
            depth = page.locator('[data-method="map"]')
            expect(depth.locator(".dm-rows")).to_contain_text("No centered window")
            depth.locator('rect[data-click="block:4"]').press("Enter")
            expect(depth.locator(".dm-rows")).to_contain_text("Restoring base weights")
            page.locator(".tour-nav a.primary").click()
            expect(circuit).to_be_visible()
            expect(circuit.locator('select[data-change="arm"]')).to_have_value("lookup")
            page.locator(".tour-x").click()
            expect(page.locator(".tour")).to_have_count(0)
            expect(circuit.locator('select[data-change="arm"]')).to_have_value("lookup")
            print("Methods", width, "passed")
        data = json.loads((site / "data" / runs[0]["id"] / "methods.json").read_bytes())
        out = Path(temp) / "offline.html"
        write(data, out)
        page.goto(out.as_uri())
        expect(page.locator('[data-method="map"] svg.dm')).to_be_visible()
        page.locator('[data-click="tab:training"]').click()
        expect(page.locator('[data-method="training"]')).to_contain_text(
            "When did the policy move?"
        )
        page.locator('[data-click="tab:inspect"]').click()
        expect(page.locator(".ml-tokens button").first).to_be_visible()
        browser.close()
    if errors:
        raise AssertionError(errors[:5])


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
