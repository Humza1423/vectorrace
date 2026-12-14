"""Browser assertions and optional real-time recording for the checked-in CPython run."""

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def exercise(browser, source, video):
    errors = []
    captures = Path("docs") if source.name == "race.html" else Path("artifacts")
    size = {"width": 1440, "height": 940}
    record = {"record_video_dir": "artifacts", "record_video_size": size} if video else {}
    ctx = browser.new_context(viewport=size, offline=True, has_touch=True, **record)
    page = ctx.new_page()
    page.set_default_timeout(15000)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("request", lambda req: errors.append(req.url) if req.url.startswith("http") else None)

    def pause(ms):
        if video:
            page.wait_for_timeout(ms)

    def screenshot(name):
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        if video:
            return
        page.screenshot(
            animations="disabled", path=captures / ("race-" + name + ".png"), full_page=True
        )

    page.goto(source.resolve().as_uri())
    assert not errors, errors
    assert "40%" in page.inner_text(".stats")
    assert "statistics." in page.inner_text(".reason")
    screenshot("hero")
    if not video:
        # The three misses are in two different lists, not just the selected one.
        assert page.locator(".column.missed").count() == 2
        assert page.locator(".column.missed.selected").get_attribute("data-list") == "8"
        selected = page.locator(".column.missed.selected")
        selected.hover()
        assert "73 vectors" in page.inner_text(".readout")
        assert page.locator(".rank.related").count() == 1
        selected.focus()
        selected.press("ArrowRight")
        assert "2 exact hits" in page.inner_text(".readout")
        assert page.locator(".rank.related").count() == 2
        page.keyboard.press("Enter")
        page.mouse.move(0, 0)
        assert "List 1 " in page.inner_text(".readout")
        assert "40%" in page.inner_text(".stats")
        page.keyboard.press("Escape")
        assert page.locator(".readout").is_hidden()
    pause(2500)
    page.click(".recover")
    assert "60%" in page.inner_text(".stats")
    pause(1800)
    page.locator(".ranking").first.locator(".rank").nth(2).click()
    pause(1800)
    page.click(".recover")
    assert "100%" in page.inner_text(".stats")
    pause(2100)
    page.locator(".query").nth(2).click()
    pause(2000)
    page.click('[data-page="Visits"]')
    assert page.locator(".table").first.locator("tbody tr").count() == 80
    pause(2500)
    page.click('[data-page="Sweep"]')
    assert "Test gate" in page.inner_text("main")
    screenshot("sweep")
    pause(2800)
    page.locator(".pick").nth(3).click()
    pause(2200)
    page.click("#reset")
    pause(1600)
    assert not errors, errors
    if video:
        clip = page.video
        ctx.close()
        clip.save_as("artifacts/race.webm")
        clip.delete()
        return
    page.fill("#search", " socket ")
    assert page.locator(".query").count() == 1
    page.press("#search", "Enter")
    assert page.inner_text("#title") == "socket timeout"
    page.click("#splits button:first-child")
    assert page.inner_text("#title") == "socket timeout"
    page.click("#splits button:last-child")
    assert page.locator(".query").count() == 15
    with page.expect_download() as info:
        page.click("#download")
    assert info.value.suggested_filename.endswith(".json")
    page.click("#reset")
    page.set_viewport_size({"width": 390, "height": 844})
    screenshot("mobile")
    page.locator(".column").nth(2).tap()
    assert page.locator(".column.tracking").get_attribute("aria-pressed") == "true"
    assert page.locator(".rank.related").count() == 2
    assert "40%" in page.inner_text(".stats")
    page.select_option("#mobile", index=2)
    assert "temporary" in page.inner_text("#title")
    page.click(".recover")
    page.click('[data-page="Visits"]')
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    page.click('[data-page="Sweep"]')
    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    assert not errors, errors
    ctx.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, nargs="?", default=Path("docs/race.html"))
    parser.add_argument("--video", action="store_true")
    opts = parser.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome")
        exercise(browser, opts.source, opts.video)
        browser.close()
    print("VectorRace offline inspector passed")
