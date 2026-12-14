"""Optional browser checks against a running local server. No paid API requests."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import expect, sync_playwright


def smoke(port):
    base = f"http://127.0.0.1:{port}"
    with sync_playwright() as driver, TemporaryDirectory() as folder:
        browser = driver.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 880})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.set_default_timeout(10000)
        # Exercise the UI's fallback and citation links, never contacting a provider.
        response = {"status": "offline"}
        prompts = []

        def simulate(route):
            prompts.append(route.request.post_data_json)
            route.fulfill(json=response)

        page.route("**/api/insight*", simulate)
        page.goto(base, wait_until="networkidle")
        loc = page.locator
        expect(loc("#title")).to_have_text("Chandrayaan-3")
        expect(loc("#stats")).to_contain_text("940,655")
        expect(loc("#evidence")).to_contain_text("landing")
        held = []
        page.route("**/api/evidence?**", lambda route: held.append(route))
        page.click("#previous")
        page.click("#ask")
        expect(loc("#waiting-reports")).to_be_visible()
        assert not prompts
        page.keyboard.press("Escape")
        held.pop().abort()
        expect(loc("#retry")).to_be_visible()
        page.click("#ask")
        expect(loc("#dialog")).to_contain_text("Reports couldn’t be loaded")
        page.keyboard.press("Escape")
        page.click("#next")
        page.click("#ask")
        expect(loc("#waiting-reports")).to_be_visible()
        page.unroute("**/api/evidence?**")
        held.pop().continue_()
        expect(loc("#reply")).to_contain_text("Archive summary")
        expect(loc("#dialog")).not_to_contain_text("AI can make mistakes")
        assert len(prompts) == 1
        page.keyboard.press("Escape")
        response.update(status="ok", answer="A related report appeared the day before.", citations=[1,2],
                        quotes=["marking India's first landing on the Moon", "launches Chandrayaan-3 on a mission to the Moon"])
        page.click("#ask")
        expect(loc("#reply")).to_contain_text("A related report appeared")
        assert prompts[-1]["profile"] == "balanced"
        expect(loc(".answer-sources article").first).to_be_hidden()
        page.click(".answer-sources summary")
        expect(loc(".answer-sources article").last).to_contain_text(response["quotes"][1])
        response.update(status="insufficient")
        loc("#question input").fill("What is the exact traffic?")
        loc("#question input").press("Enter")
        expect(loc("#reply")).to_contain_text("940,655")
        expect(loc("#reply")).to_contain_text("Archive summary")
        assert prompts[-1]["previous_question"] == prompts[0]["question"]
        page.click("#full-evidence")
        with page.expect_download() as event:
            page.click("#case-notes")
        notes = Path(folder)/"notes.md"
        event.value.save_as(notes)
        assert "940,655" in notes.read_text() and "2023-07-14" in notes.read_text()
        page.keyboard.press("Escape")
        expect(loc("#method")).to_have_value("context_boost")
        page.click("#compare-pages")
        loc("#peer-search").fill("Chandrayaan programme")
        loc("#peer-search").press("Enter")
        expect(loc("#compared-title")).to_have_text("Chandrayaan programme")
        expect(loc(".peer-line").first).to_be_visible()
        loc("#chart").hover()
        expect(loc("#tooltip")).to_contain_text("Chandrayaan programme")
        for profile in ("focused","broad","balanced"):
            loc("#profile").select_option(profile)
            expect(loc("#main")).not_to_have_attribute("aria-busy","true")
            assert "profile="+profile in page.url
            expect(loc("#compared-title")).to_be_visible()
        page.reload(wait_until="networkidle")
        expect(loc("#compared-title")).to_have_text("Chandrayaan programme")
        with page.expect_download() as event:
            page.click("#export")
        daily = Path(folder)/"comparison.csv"
        event.value.save_as(daily)
        with daily.open(encoding="utf-8") as stream:
            row = next(r for r in csv.DictReader(stream) if r["date"]=="2023-08-24")
            assert row["other_article"] == "Chandrayaan programme" and float(row["other_views"]) > 0
        page.click("#remove-peer")
        expect(loc("#compare-row")).to_be_hidden()
        assert "compare=" not in page.url

        loc("[data-peak='0']").focus()
        page.keyboard.press("Enter")
        expect(loc("#center")).to_have_text("July 14, 2023")
        page.click("[data-days='30']")
        loc("#log").check(force=True)
        page.click("#save")
        expect(loc("#saved-count")).to_have_text("1")
        page.reload(wait_until="networkidle")
        expect(loc("#center")).to_have_text("July 14, 2023")
        expect(loc("#log")).to_be_checked()
        expect(loc("[data-days='30']")).to_have_attribute("aria-pressed","true")
        with page.expect_download() as event:
            page.click("#export")
        path = Path(folder)/"views.csv"
        event.value.save_as(path)
        with path.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 1096 and sum(r["is_peak"] == "true" for r in rows) == 2
        page.click("#window")
        page.click("[data-year='2025']")
        expect(loc("#return-peak")).to_be_visible()
        page.click("#return-peak")
        expect(loc("#return-peak")).to_be_hidden()

        page.click("header [data-view=saved]")
        page.click("#bookmarks [data-row='0']")
        expect(loc("#center")).to_have_text("July 14, 2023")
        page.click("#save")
        page.click("header [data-view=discover]")
        expect(loc("#catalog .list-item")).to_have_count(12)
        loc("#filter-split").select_option("test")
        loc("#filter-q").fill("DeepSeek")
        expect(loc("#catalog .list-title").first).to_contain_text("DeepSeek")
        loc("#catalog .list-item").first.click()
        expect(loc("#title")).to_have_text("DeepSeek")
        expect(loc("#evidence")).to_contain_text("DeepSeek")
        page.go_back()
        expect(loc("#filter-q")).to_have_value("DeepSeek")
        page.click("[data-mode=articles]")
        page.click("#reset")
        loc("#filter-q").fill("Government")
        loc(".catalog-item").filter(has=page.get_by_text("Government", exact=True)).first.click()
        expect(loc("#stats")).to_contain_text("No spikes detected")
        page.keyboard.press("/")
        loc("#search").fill("Chandrayaan-3")
        page.keyboard.press("Enter")
        expect(loc("#title")).to_have_text("Chandrayaan-3")
        page.click("header [data-view=models]")
        expect(loc("#models")).to_contain_text("0.3789")
        expect(loc("#models")).to_contain_text("0.3921")
        page.click("#inspect-unmatched")
        expect(loc("#matches")).to_contain_text("4,307")
        page.click("header [data-view=models]")
        page.click("#inspect-missed")
        expect(loc("#miss-count")).to_contain_text("5,509")
        loc("#reason").select_option("broad")
        expect(loc("#miss-count")).to_contain_text("803")
        loc(".miss-item summary").first.click()
        expect(loc(".miss-item").first.locator(".miss-traffic div")).to_have_count(5)
        with page.expect_download() as event:
            page.click("#miss-export")
        misses = Path(folder)/"misses.csv"
        event.value.save_as(misses)
        with misses.open(encoding="utf-8") as stream:
            assert len(list(csv.DictReader(stream))) == 803
        loc(".miss-item [data-recovery]").first.click()
        expect(loc("#profile")).to_have_value("broad")
        expect(loc("#center")).to_be_visible()
        page.goto(base+"?view=models", wait_until="networkidle")
        page.click("[data-profile=focused]")
        expect(loc("#profile")).to_have_value("focused")
        page.click("header [data-view=models]")
        page.click("[data-try=local_boost]")
        expect(loc("#method")).to_have_value("local_boost")
        for method in loc("#method option").evaluate_all("items => items.map(item => item.value)"):
            if method == "local_boost":
                continue
            with page.expect_response(lambda r: "/api/detect?" in r.url and f"method={method}" in r.url) as result:
                loc("#method").select_option(method)
            assert result.value.ok, method
            expect(loc("#main")).not_to_have_attribute("aria-busy","true")
            expect(loc("#notice")).to_be_hidden()
        page.goto(base, wait_until="networkidle")
        expect(loc("#agreement")).to_contain_text("of 13 detected", timeout=30000)
        expect(loc(".agreement-row > div > *")).to_have_count(13)
        expect(loc(".agreement-row.miss")).to_contain_text("Not detected")
        expect(loc(".agreement-row.near")).to_contain_text("Neural forecast")
        assert "Unavailable" not in loc("#agreement").inner_text()
        loc(".agreement-row.same button").first.click()
        expect(loc("#method")).not_to_have_value("context_boost")
        for width in (1280,1024,820,768,390,360,320):
            page.set_viewport_size({"width":width,"height":800})
            for view in ("explore","discover","models","saved"):
                page.click("header [data-view="+view+"]")
                if view == "discover":
                    page.wait_for_selector("#catalog button")
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (width,view)
        assert not errors, errors
        browser.close()
        print("Browser checks passed. AI responses were simulated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8765, type=int)
    smoke(parser.parse_args().port)
