"""Check Pages in a clean Chromium profile. All OpenRouter traffic is intercepted."""

import base64
import hashlib
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import parse_qs, urlencode, urlparse

from playground.backend.service import Playground
from playground.pages.build import build
from playwright.sync_api import expect, sync_playwright


def test_static_playground(tmp_path):
    build(tmp_path / "project")
    handler = partial(SimpleHTTPRequestHandler, directory=tmp_path)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            check_pages(f"http://127.0.0.1:{server.server_port}/project/")
        finally:
            server.shutdown()
            thread.join()


def check_pages(url):
    app = Playground()
    ranking = ["SI_00005", "SI_00077", "SI_00076", "SI_00093", "SI_00078"]
    names = [app.rules[code]["name"] for code in ranking]
    key = "test-only-visitor-credential"
    requests = []
    exchanges = []
    auth = []
    errors = []
    cors = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Headers": "content-type,authorization",
        "Access-Control-Allow-Methods": "POST, OPTIONS",
    }

    def reply(labels, tokens):
        return {
            "model": "qwen/qwen3.6-27b",
            "provider": "Test provider",
            "usage": {"prompt_tokens": tokens, "completion_tokens": 32, "cost": 0.003},
            "choices": [
                {"finish_reason": "stop", "message": {"content": json.dumps({"labels": labels})}}
            ],
        }

    def intercept(route):
        request = route.request
        location = urlparse(request.url)
        if request.method == "OPTIONS":
            return route.fulfill(status=204, headers=cors)
        if location.path == "/auth":
            params = parse_qs(location.query, strict_parsing=True)
            auth.append(params)
            assert params["callback_url"] == [url]
            assert params["code_challenge_method"] == ["S256"]
            assert params["limit"] == ["1"] and params["expiration"] == ["1-hour"]
            assert "code_verifier" not in params and "draft" not in params
            return route.fulfill(content_type="text/html", body="<title>Consent</title>")
        if location.path == "/api/v1/auth/keys":
            params = request.post_data_json
            exchanges.append(params)
            assert request.method == "POST" and "authorization" not in request.headers
            assert params["code"] == "test-code" and params["code_challenge_method"] == "S256"
            digest = hashlib.sha256(params["code_verifier"].encode()).digest()
            assert (
                base64.urlsafe_b64encode(digest).decode().rstrip("=")
                == auth[-1]["code_challenge"][0]
            )
            return route.fulfill(json={"key": key}, headers=cors)
        assert location.path == "/api/v1/chat/completions"
        assert request.method == "POST" and request.headers["authorization"] == "Bearer " + key
        assert key not in request.post_data
        requests.append(request.post_data_json)
        if len(requests) == 3:
            return route.fulfill(
                status=401, json={"error": {"message": key, "code": 401}}, headers=cors
            )
        data = reply(names[:1], 3600) if len(requests) == 1 else reply(names, 3700)
        return route.fulfill(json=data, headers=cors)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            context = browser.new_context(viewport={"width": 1280, "height": 760})
            context.route("https://openrouter.ai/**", intercept)
            page = context.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url, wait_until="networkidle")

            def authorize(valid=True):
                page.locator("#run").click()
                expect(page.locator("#authorize")).to_be_visible()
                page.locator("#continue").click()
                page.wait_for_url("https://openrouter.ai/auth?**")
                state = auth[-1]["state"][0] if valid else "invalid"
                callback = urlencode({"code": "test-code", "state": state})
                page.goto(url + "?" + callback, wait_until="networkidle")
                assert page.url == url
                assert page.evaluate("sessionStorage.length + localStorage.length") == 0
                assert key not in page.content()

            expect(page.locator("#run-text")).to_have_text("连接 OpenRouter")
            expect(page.locator("#rule .code-label")).to_have_text(ranking[0])
            expect(page.locator(".rank[data-code]")).to_have_count(0)
            page.locator("#examples").click()
            expect(page.locator("#cases .case")).to_have_count(24)
            page.keyboard.press("Escape")
            page.locator("[data-tab=request]").click()
            text = page.locator("#query").input_value()
            payload = app.engine.request(text)
            assert json.loads(page.locator("#request-body pre").text_content()) == payload
            assert not auth and not requests and not exchanges
            authorize(valid=False)
            expect(page.locator("#result-status")).to_contain_text("不匹配")
            assert not requests and not exchanges
            authorize()
            expect(page.locator("#run-text")).to_have_text("运行分类")
            assert len(exchanges) == 1 and not requests
            page.locator("#run").click()
            expect(page.locator(".rank[data-code]")).to_have_count(5)
            assert requests == [payload, app.engine.retry_request(payload)]
            expect(page.locator("#input-tokens")).to_have_text("3,700 tokens")
            expect(page.locator("#output-tokens")).to_have_text("32 tokens")
            expect(page.locator("#match")).to_have_text("首选命中")
            for i, code in enumerate(ranking):
                page.locator(".rank").nth(i).click()
                expect(page.locator("#rule .code-label")).to_have_text(code)
                expect(page.locator("#request-body mark")).to_contain_text(names[i])
                expect(page.locator("#response-body mark")).to_contain_text(names[i])
                page.locator("#show-rule").click()
                assert json.loads(page.locator("#full").text_content()) == app.rules[code]
                page.keyboard.press("Escape")
            page.locator("[data-tab=response]").click()
            assert json.loads(page.locator("#response-body pre").text_content()) == reply(
                names, 3700
            )
            page.locator("#attempt").select_option("0")
            expect(page.locator("#call-error")).to_be_visible()
            page.locator("#metrics").click()
            expect(page.locator("#full")).to_contain_text("7,300 tokens")
            page.keyboard.press("Escape")
            for width in (1440, 1024, 390, 320):
                page.set_viewport_size({"width": width, "height": 800})
                assert page.evaluate("document.body.scrollWidth <= window.innerWidth")
            assert key not in page.content()
            page.locator("#query").fill("A visitor message")
            page.locator("#query").press("Enter")
            expect(page.locator("#result-status")).to_contain_text("401")
            page.locator("[data-tab=response]").click()
            expect(page.locator("#response-body")).to_contain_text("[redacted]")
            assert len(requests) == 3 and key not in page.content()
            authorize()
            expect(page.locator("#query")).to_have_value("A visitor message")
            page.locator("#disconnect").click()
            expect(page.locator("#run-text")).to_have_text("连接 OpenRouter")
            assert not page.evaluate("window.duBssPages.connected()")
            authorize()
            expect(page.locator("#disconnect")).to_be_visible()
            page.reload(wait_until="networkidle")
            expect(page.locator("#run-text")).to_have_text("连接 OpenRouter")
            assert len(requests) == 3 and len(exchanges) == 3
            assert len({a["state"][0] for a in auth}) == len(auth)
            assert not errors
        finally:
            browser.close()
