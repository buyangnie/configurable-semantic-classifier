"""Optional Playwright test with local simulated OpenRouter responses. No real key needed."""

import json
from threading import Thread

from dubss_llm import DEFAULT_MODELS
from playground.backend.server import make_server
from playground.backend.service import Playground
from playwright.sync_api import expect, sync_playwright


def test_interactive_playground(model_server, monkeypatch):
    url, replies, requests = model_server
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    models = json.loads(DEFAULT_MODELS.read_text())
    for provider in ("openrouter", "openrouter-qwen35", "openrouter-qwen36-none"):
        models[provider]["base_url"] = url + "/api/v1"
    app = Playground(models=models)
    ranking = ["SI_00077", "SI_00005", "SI_00078", "BOT_REFUSAL", "SI_00096"]
    names = [app.rules[k]["name"] for k in ranking]

    def reply(labels, tokens):
        return {
            "model": "qwen/qwen3.6-27b",
            "provider": "Local test",
            "usage": {"prompt_tokens": tokens, "completion_tokens": 42},
            "choices": [{"message": {"content": json.dumps({"labels": labels})}}],
        }

    replies.extend([reply(names[:1], 3601), reply(names, 3710)])
    with make_server(app, port=0) as httpd, sync_playwright() as pw:
        thread = Thread(target=httpd.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        browser = pw.chromium.launch(headless=True)
        try:
            context = browser.new_context(
                viewport={"width": 1280, "height": 720},
                permissions=["clipboard-read", "clipboard-write"],
            )
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{httpd.server_port}/", wait_until="networkidle")
            expect(page.locator("#run")).to_be_disabled()
            page.locator("#examples").click()
            page.locator("#case-search").fill("S51")
            page.locator("#cases .case").first.click()
            expect(page.locator("#query")).to_have_value("How much data do I have left?")
            assert requests == []
            page.locator("#run").click()
            expect(page.locator(".rank")).to_have_count(5)
            expect(page.locator("#match")).to_have_text("首选命中")
            expect(page.locator("#input-tokens")).to_have_text("3,710 tokens")
            for idx, code in enumerate(ranking):
                page.locator(".rank").nth(idx).click()
                expect(page.locator("#rule .code-label")).to_have_text(code)
                expect(page.locator("#request-body mark")).to_contain_text(names[idx])
                expect(page.locator("#response-body mark")).to_contain_text(names[idx])
                page.locator("#show-rule").click()
                assert json.loads(page.locator("#full").text_content()) == app.rules[code]
                page.keyboard.press("Escape")
            page.locator("[data-tab=request]").click()
            assert json.loads(page.locator("#request-body pre").text_content()) == requests[1][1]
            page.locator("[data-tab=response]").click()
            assert json.loads(page.locator("#response-body pre").text_content()) == reply(
                names, 3710
            )
            page.locator("#attempt").select_option("0")
            expect(page.locator("#call-error")).to_be_visible()
            expect(page.locator("#input-tokens")).to_have_text("3,601 tokens")
            assert json.loads(page.locator("#response-body pre").text_content()) == reply(
                names[:1], 3601
            )
            page.locator("#attempt").select_option("1")
            page.locator("#request-pane [data-action=copy]").click()
            expect(page.locator("#toast")).to_be_visible()
            assert json.loads(page.evaluate("navigator.clipboard.readText()")) == requests[1][1]
            page.locator("#locate").click()
            page.locator("#request-pane [data-action=expand]").click()
            page.locator("#find").fill("data")
            page.locator("#next").click()
            assert page.locator("#count").text_content().startswith("2 /")
            page.keyboard.press("Escape")
            page.locator("#metrics").click()
            expect(page.locator("#full")).to_contain_text("7,311 tokens")
            page.keyboard.press("Escape")
            for width, height in [
                (1440, 900),
                (1280, 720),
                (1050, 760),
                (900, 960),
                (390, 844),
                (320, 700),
            ]:
                page.set_viewport_size({"width": width, "height": height})
                assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
                page.locator(".rank").nth(3).click()
                expect(page.locator("#rule")).to_contain_text("排除条件")
            assert len(requests) == 2
            page.locator("#query").fill("<img src=x onerror=alert(1)>")
            expect(page.locator(".rank")).to_have_count(0)
            expect(page.locator("#match")).to_be_hidden()
            replies.extend([(429, {"error": {"message": "test"}})] * 2)
            page.locator("#query").press("Enter")
            expect(page.locator("#result-status")).to_contain_text("分类未完成")
            expect(page.locator(".rank")).to_have_count(0)
            page.locator("[data-tab=response]").click()
            expect(page.locator("#response-body")).to_contain_text("test")
            assert page.locator("#request-body img").count() == 0
            assert not errors
        finally:
            browser.close()
            httpd.shutdown()
            thread.join()
