"""Optional independent offline check of the interactive comparison file."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screenshots", action="store_true")
    opt = parser.parse_args()
    local = ROOT / "reports/review.html"
    a = json.loads((ROOT / "reports/audit-a.json").read_text())
    b = json.loads((ROOT / "reports/audit-b.json").read_text())
    c = json.loads((ROOT / "reports/audit-c.json").read_text())
    errors = []
    with sync_playwright() as tool:
        browser = tool.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1320, "height": 1020}, offline=True)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(local.as_uri())
            page.wait_for_load_state("networkidle")
            page.locator("#records tr").first.wait_for()
            if opt.screenshots:
                page.screenshot(path=ROOT / "results/review-desktop.png")
            for tab, report in [("C", c["new"]), ("B", b["new"]), ("A", a["fresh"])]:
                page.locator("#" + tab).click()
                for model, values in report["subsets"]["all"]["metrics"].items():
                    if model == "qwen4":
                        continue
                    n = values["total"]
                    page.locator("#engine").select_option(model)
                    page.locator("#clear").click()
                    assert page.locator("#count").inner_text() == f"{n} 条"
                    top, f1, top3, _ = page.locator("#scores .kpi b").all_inner_texts()
                    assert top == f"{values['hits']['1'] / n:.2%}"
                    assert f1 == f"{values['macro_f1']:.2%}"
                    assert top3 == f"{values['hits']['3'] / n:.2%}"
                    page.locator("#result").select_option("err")
                    assert page.locator("#count").inner_text() == f"{n - values['hits']['1']} 条"
                    page.locator("#next").click()
                    assert page.locator("#range").inner_text().startswith("16")
                    page.locator("#prev").click()
                    page.locator("#records summary").first.click()
                    assert page.locator("details[open] li").count() > 0
                    page.locator("#clear").click()
                    page.locator("#part").select_option("counterfactual")
                    assert (
                        page.locator("#count").inner_text()
                        == f"{report['subsets']['counterfactual']['n']} 条"
                    )
                    page.locator("#search").fill("no-match-000111")
                    assert page.locator("#count").inner_text() == "0 条"
                    page.locator("#clear").click()
                    print(tab, model, top, f1, top3)
            page.locator("#C").click()
            page.locator("#result").select_option("err")
            page.set_viewport_size({"width": 390, "height": 850})
            if opt.screenshots:
                page.screenshot(path=ROOT / "results/review-narrow.png")
            assert not page.evaluate("document.documentElement.scrollWidth > innerWidth")
            assert not errors, errors
        finally:
            browser.close()


if __name__ == "__main__":
    main()
