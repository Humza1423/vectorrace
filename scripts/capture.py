"""Chrome QA over the real loopback service started with the CPython 3.12.4 corpus."""

import json
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def journey(browser, video):
    size = dict(width=1440, height=900)
    ctx = browser.new_context(
        viewport=size,
        **({"record_video_dir": "artifacts", "record_video_size": size} if video else {}),
    )
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)

    def wait(ms):
        if video:
            page.wait_for_timeout(ms)

    page.goto("http://127.0.0.1:8823")
    expect(page.locator("#recall")).to_have_text("50%")
    page.screenshot(path="artifacts/hero.png")
    wait(2800)
    page.select_option("#radius", "2")
    expect(page.locator("#recall")).to_have_text("90%")
    wait(2600)
    page.focus("#bits")
    for _ in range(3):
        page.keyboard.press("ArrowLeft")
        wait(450)
    expect(page.locator("#recall")).to_have_text("100%")
    page.locator("#bits").blur()
    page.screenshot(path="artifacts/detail-01.png")
    wait(2500)
    page.click("#reset")
    expect(page.locator("#recall")).to_have_text("50%")
    wait(1600)
    page.locator("#query").select_text()
    page.locator("#query").press_sequentially("thread lock", delay=100 if video else 0)
    page.click("#run")
    expect(page.locator("#recall")).to_have_text("40%")
    wait(2600)
    page.locator("#exact button").first.click()
    expect(page.locator("#detail")).to_be_visible()
    wait(2700)
    if video:
        clip = page.video
        ctx.close()
        clip.save_as("artifacts/demo.webm")
    else:
        with page.expect_download() as download:
            page.click("#export")
        obj = json.loads(download.value.path().read_text())
        assert obj["recall"] == 0.4 and sum(t["added"] for t in obj["tables"]) == len(
            obj["candidates"]
        )
        page.set_viewport_size(dict(width=390, height=844))
        page.reload()
        expect(page.locator("#recall")).to_have_text("50%")
        assert page.evaluate("document.body.scrollWidth") <= 390
        page.screenshot(path="artifacts/mobile.png")
        page.select_option("#radius", "0")
        expect(page.locator("#recall")).to_have_text("0%")
        page.click("#reset")
        expect(page.locator("#recall")).to_have_text("50%")
        assert not errors, errors
        page.fill("#query", "qqqqqqzzzzz")
        page.click("#run")
        expect(page.locator("#alert")).to_be_visible()
        expect(page.locator("#export")).to_be_disabled()
        ctx.close()
    print("Browser journey passed")


if __name__ == "__main__":
    Path("artifacts").mkdir(exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        print(b.version)
        journey(b, "--video" in sys.argv)
        b.close()
