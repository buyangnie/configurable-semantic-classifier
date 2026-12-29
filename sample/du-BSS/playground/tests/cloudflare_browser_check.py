"""Verify the public demo through its one same-origin endpoint, with no credentials."""

import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from playground.backend.service import Playground
from playground.cloudflare.build import build
from playwright.sync_api import expect, sync_playwright


def test_public_playground(tmp_path):
    build(tmp_path)
    handler = partial(SimpleHTTPRequestHandler, directory=tmp_path / "public")
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            check_public_demo(f"http://127.0.0.1:{server.server_port}/")
        finally:
            server.shutdown()
            thread.join()


def check_public_demo(url):
    app = Playground()
    ranking = ["SI_00005", "SI_00077", "SI_00076", "SI_00093", "SI_00078"]
    rules = {code: app.rules[code] for code in ranking}
    text = "What's my balance?"
    model_request = app.engine.request(text)
    labels = [rule["name"] for rule in rules.values()]
    model_response = {
        "model": "qwen/qwen3.6-27b",
        "choices": [{"message": {"content": json.dumps({"labels": labels})}}],
        "usage": {"prompt_tokens": 3700, "completion_tokens": 32},
    }
    call = {
        "ok": True,
        "request": model_request,
        "response": model_response,
        "input_tokens": 3700,
        "output_tokens": 32,
        "ms": 123,
        "status": 200,
    }
    requests = []
    errors = []

    def intercept(route):
        req = route.request
        assert req.url.startswith(url)
        assert "authorization" not in req.headers
        if req.method == "GET":
            return route.continue_()
        assert req.url == url + "api/classify" and req.method == "POST"
        requests.append(req.post_data_json)
        if len(requests) > 1:
            return route.fulfill(status=502, json={"error": "演示服务的模型额度已用尽。"})
        return route.fulfill(json={"calls": [call], "ranking": ranking, "rules": rules})

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 760})
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.route("**/*", intercept)
            page.goto(url, wait_until="networkidle")
            expect(page.locator("#run-text")).to_have_text("运行分类")
            expect(page.locator("#run")).to_be_enabled()
            expect(page.locator("#endpoint span")).to_have_text("免登录")
            expect(page.locator("#query")).to_have_value(text)
            expect(page.locator("#rule .code-label")).to_have_text(ranking[0])
            expect(page.locator(".rank[data-code]")).to_have_count(0)
            page.locator("#examples").click()
            expect(page.locator("#cases .case")).to_have_count(24)
            page.keyboard.press("Escape")
            page.locator("[data-tab=request]").click()
            assert json.loads(page.locator("#request-body pre").text_content()) == model_request
            assert requests == []
            page.locator("#run").click()
            expect(page.locator(".rank[data-code]")).to_have_count(5)
            expect(page.locator("#input-tokens")).to_have_text("3,700 tokens")
            expect(page.locator("#output-tokens")).to_have_text("32 tokens")
            expect(page.locator("#match")).to_have_text("首选命中")
            for i, code in enumerate(ranking):
                page.locator(".rank").nth(i).click()
                expect(page.locator("#rule .code-label")).to_have_text(code)
                expect(page.locator("#request-body mark")).to_contain_text(labels[i])
                expect(page.locator("#response-body mark")).to_contain_text(labels[i])
                page.locator("#show-rule").click()
                assert json.loads(page.locator("#full").text_content()) == rules[code]
                page.keyboard.press("Escape")
            page.locator("[data-tab=response]").click()
            assert json.loads(page.locator("#response-body pre").text_content()) == model_response
            for width in (1440, 1024, 390, 320):
                page.set_viewport_size({"width": width, "height": 800})
                assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
            first = {"text": text, "model": "qwen/qwen3.6-27b"}
            assert requests == [first]
            page.locator("#model").select_option("qwen/qwen3.5-9b")
            expect(page.locator("#query")).to_have_value(text)
            expect(page.locator(".rank[data-code]")).to_have_count(0)
            expect(page.locator("#output-tokens")).to_have_text("")
            page.locator("[data-tab=request]").click()
            assert (
                json.loads(page.locator("#request-body pre").text_content())["model"]
                == "qwen/qwen3.5-9b"
            )
            assert requests == [first]
            page.locator("#query").fill("A visitor message")
            page.locator("#query").press("Enter")
            expect(page.locator("#result-status")).to_contain_text("额度已用尽")
            expect(page.locator(".rank[data-code]")).to_have_count(0)
            assert requests == [first, {"text": "A visitor message", "model": "qwen/qwen3.5-9b"}]
            assert page.evaluate("sessionStorage.length + localStorage.length") == 0
            assert not errors
        finally:
            browser.close()
