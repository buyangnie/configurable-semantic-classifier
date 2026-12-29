'use strict';

// Only included by the GitHub Pages build. Credentials never enter the UI or the trace.
window.duBssPages = (() => {
  const api = 'https://openrouter.ai/api/v1';
  const authSlot = 'du-bss:pkce:' + location.pathname;
  let credential = '';
  let catalog;
  let pending = false;
  const params = new URLSearchParams(location.search);
  if (params.has('code') || params.has('state') || params.has('error')) {
    history.replaceState(null, '', location.pathname);
  }

  function base64url(bytes) {
    return btoa(String.fromCharCode(...bytes))
      .replaceAll('+', '-')
      .replaceAll('/', '_')
      .replace(/=+$/, '');
  }
  const nonce = () => base64url(crypto.getRandomValues(new Uint8Array(32)));

  async function connect(caseId, draft) {
    if (pending) return;
    pending = true;
    try {
      const verifier = nonce();
      const state = nonce();
      const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(verifier));
      const url = new URL('https://openrouter.ai/auth');
      url.search = new URLSearchParams({
        callback_url: location.origin + location.pathname,
        code_challenge_method: 'S256',
        code_challenge: base64url(new Uint8Array(digest)),
        state,
        key_label: 'du-BSS Playground',
        limit: '1',
        expiration: '1-hour',
      });
      sessionStorage.setItem(authSlot, JSON.stringify({ state, verifier, caseId, draft, time: Date.now() }));
      location.assign(url);
    } catch {
      pending = false;
      throw new Error('无法开始授权。请允许浏览器使用当前标签页的会话存储。');
    }
  }

  async function exchange() {
    const code = params.get('code');
    const state = params.get('state');
    if (!code && !state && !params.has('error')) {
      try {
        sessionStorage.removeItem(authSlot);
      } catch {
        /* Preview also works without storage. */
      }
      return {};
    }
    const saved = sessionStorage.getItem(authSlot);
    sessionStorage.removeItem(authSlot);
    if (!code) return { notice: '授权未完成，未发起模型调用。' };
    const request = JSON.parse(saved);
    if (!request || !state || state !== request.state || Date.now() - request.time > 600000) {
      return { notice: '授权已过期或与当前页面不匹配，请重新连接。' };
    }
    const res = await fetch(api + '/auth/keys', {
      method: 'POST',
      credentials: 'omit',
      cache: 'no-store',
      redirect: 'error',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ code, code_verifier: request.verifier, code_challenge_method: 'S256' }),
    });
    const data = await res.json();
    if (!res.ok || typeof data.key !== 'string' || !data.key.trim())
      return { notice: 'OpenRouter 未能完成授权，请重新连接。' };
    credential = data.key.trim();
    return { caseId: request.caseId, draft: request.draft };
  }

  async function load() {
    if (window.top !== window.self) throw new Error('请在独立窗口中打开本页面。');
    if (!window.isSecureContext) throw new Error('请使用 HTTPS 访问。');
    const res = await fetch('./catalog.json', { cache: 'no-store' });
    if (!res.ok) throw new Error('无法加载分类判据。');
    catalog = await res.json();
    let auth;
    try {
      auth = await exchange();
    } catch {
      auth = { notice: '未能完成授权，请检查网络并重新连接。' };
    }
    return {
      model: catalog.request.model,
      intents: catalog.intents,
      examples: catalog.examples,
      ready: !!credential,
      ...auth,
    };
  }

  function payload(text, retry = false) {
    const request = structuredClone(catalog.request);
    request.messages[1].content = text;
    if (retry) request.messages[0].content += catalog.retrySuffix;
    return request;
  }

  function classifyOutput(body) {
    const choice = body?.choices?.[0];
    if (
      !choice ||
      (choice.finish_reason && choice.finish_reason !== 'stop') ||
      choice.message?.refusal ||
      typeof choice.message?.content !== 'string'
    )
      return null;
    let parsed;
    try {
      parsed = JSON.parse(choice.message.content);
    } catch {
      return null;
    }
    if (!Array.isArray(parsed?.labels) || Object.keys(parsed).length !== 1) return null;
    const labels = parsed.labels;
    if (labels.length !== 5 || new Set(labels).size !== 5) return null;
    const codes = new Map(Object.values(catalog.rules).map((r) => [r.name, r.id]));
    return labels.every((label) => codes.has(label)) ? labels.map((label) => codes.get(label)) : null;
  }

  async function attempt(request) {
    const key = credential;
    const start = performance.now();
    const call = { request, response: null, status: null, ok: false };
    try {
      const res = await fetch(api + '/chat/completions', {
        method: 'POST',
        credentials: 'omit',
        cache: 'no-store',
        redirect: 'error',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + key },
        body: JSON.stringify(request),
        signal: AbortSignal.timeout(300000),
      });
      call.status = res.status;
      const raw = (await res.text()).replaceAll(key, '[redacted]');
      try {
        call.response = JSON.parse(raw);
      } catch {
        call.response = raw;
      }
      const data = call.response;
      const usage = data?.usage || {};
      Object.assign(call, {
        model: data?.model,
        provider: data?.provider,
        input_tokens: usage.prompt_tokens,
        output_tokens: usage.completion_tokens,
        reasoning_tokens: usage.completion_tokens_details?.reasoning_tokens,
        cost: usage.cost,
      });
      if (!res.ok || data?.error) {
        const status = data?.error?.code || res.status;
        const hints = {
          401: '授权无效或已过期，请重新连接。',
          402: '请检查你的 OpenRouter 余额和密钥额度。',
          403: '请检查 OpenRouter 模型访问策略。',
          404: '请确认你的账户允许访问 Qwen3.6-27B。',
          429: 'OpenRouter 暂时限流，请稍后重试。',
        };
        call.error = 'OpenRouter ' + status + ' · ' + (hints[status] || '请查看响应 JSON。');
        if (Number(status) === 401) credential = '';
      }
    } catch {
      call.error = '连接 OpenRouter 失败或请求超时，请稍后再试。';
    }
    call.ms = performance.now() - start;
    return call;
  }

  async function classify(text) {
    if (!credential) return { error: '请先连接 OpenRouter。' };
    if (!text.trim() || text.split(/[\r\n\u2028\u2029]/).length > 1) return { error: '请输入一条消息。' };
    if (text.includes(credential)) return { error: '请勿在消息里输入访问密钥。' };
    const calls = [];
    let ranking = [];
    for (let i = 0; i < 2; i++) {
      const call = await attempt(payload(text, i > 0));
      calls.push(call);
      if (call.error) break;
      const codes = classifyOutput(call.response);
      if (codes) {
        call.ok = true;
        ranking = codes;
        break;
      }
      call.error = '模型未返回五个不同的有效候选。';
    }
    return {
      calls,
      ranking,
      model_call_ms: calls.reduce((sum, c) => sum + c.ms, 0),
      rules: Object.fromEntries(ranking.map((code) => [code, catalog.rules[code]])),
    };
  }

  return Object.freeze({
    load,
    connect,
    classify,
    payload,
    rule: (code) => catalog.rules[code],
    connected: () => !!credential,
    disconnect: () => {
      credential = '';
    },
  });
})();
