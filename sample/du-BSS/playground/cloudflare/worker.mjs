import catalog from './public/catalog.json' with { type: 'json' };

const endpoint = 'https://openrouter.ai/api/v1/chat/completions';
const codes = new Map(Object.values(catalog.rules).map((rule) => [rule.name, rule.id]));
const maxBody = 64 * 1024;

function json(value, status = 200) {
  return Response.json(value, {
    status,
    headers: {
      'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff',
      'Cross-Origin-Resource-Policy': 'same-origin',
    },
  });
}

function error(status, message) {
  return json({ error: message }, status);
}

// Limit the body while reading, including requests with no Content-Length.
async function readInput(request) {
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let size = 0;
  let raw = '';
  for await (const bytes of request.body) {
    size += bytes.byteLength;
    if (size > maxBody) return null;
    raw += decoder.decode(bytes, { stream: true });
  }
  const data = JSON.parse(raw + decoder.decode());
  const text = data?.text;
  if (typeof text !== 'string' || !text.trim()) return null;
  if (Object.keys(data).some((k) => k !== 'text' && k !== 'model')) return null;
  const model = Object.hasOwn(data, 'model') ? data.model : catalog.request.model;
  if (!catalog.models.includes(model)) return null;
  if (/[\r\n\v\f\u001c-\u001e\u0085\u2028\u2029]/u.test(text)) return null;
  return { text, model };
}

function modelRequest({ text, model }, retry) {
  const request = structuredClone(catalog.request);
  request.model = model;
  request.messages[1].content = text;
  if (retry) request.messages[0].content += catalog.retrySuffix;
  return request;
}

function rankingFrom(data) {
  const choice = data?.choices?.[0];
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
  const labels = parsed?.labels;
  if (!Array.isArray(labels) || Object.keys(parsed).length !== 1) return null;
  if (labels.length !== 5 || new Set(labels).size !== 5 || !labels.every((label) => codes.has(label)))
    return null;
  return labels.map((label) => codes.get(label));
}

function providerError(status) {
  if (status === 402) return '演示服务的模型额度已用尽。';
  if (status === 429) return 'OpenRouter 暂时限流，请稍后重试。';
  return 'OpenRouter 暂时不可用，请稍后重试。';
}

async function attempt(request, key) {
  const start = performance.now();
  const call = { request, response: null, status: null, ok: false };
  try {
    const res = await fetch(endpoint, {
      method: 'POST',
      redirect: 'manual',
      headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + key },
      body: JSON.stringify(request),
      signal: AbortSignal.timeout(50000),
    });
    call.status = res.status;
    // Provider errors can carry account or routing information. Keep only a public message.
    if (!res.ok) {
      call.error = providerError(res.status);
      return call;
    }
    const data = await res.json();
    const failure = data?.error || data?.choices?.[0]?.error;
    if (failure) {
      call.error = providerError(failure.code);
      return call;
    }
    const usage = data?.usage;
    Object.assign(call, {
      response: data,
      model: data?.model,
      provider: data?.provider,
      input_tokens: usage?.prompt_tokens,
      output_tokens: usage?.completion_tokens,
      reasoning_tokens: usage?.completion_tokens_details?.reasoning_tokens,
      cost: usage?.cost,
    });
  } catch {
    call.error = '未能获取模型响应，请稍后重试。';
  } finally {
    call.ms = performance.now() - start;
  }
  return call;
}

async function classify(input, key) {
  const calls = [];
  let ranking = [];
  for (let i = 0; i < 2; i++) {
    const call = await attempt(modelRequest(input, i > 0), key);
    calls.push(call);
    if (call.error) break;
    const codes = rankingFrom(call.response);
    if (codes) {
      call.ok = true;
      ranking = codes;
      break;
    }
    call.error = '模型未返回五个不同的有效候选。';
  }
  const result = {
    calls,
    ranking,
    model_call_ms: calls.reduce((sum, c) => sum + c.ms, 0),
    rules: Object.fromEntries(ranking.map((code) => [code, catalog.rules[code]])),
  };
  // Even an unexpected echoed credential must never enter the browser or trace.
  if (JSON.stringify(result).includes(key)) return error(502, '模型响应异常，请稍后重试。');
  return json(result, ranking.length ? 200 : 502);
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname !== '/api/classify' || url.search) return error(404, '未找到资源。');
    if (request.method !== 'POST') return error(405, '请使用 POST。');
    if (
      request.headers.get('Origin') !== url.origin ||
      ![null, 'same-origin'].includes(request.headers.get('Sec-Fetch-Site'))
    ) {
      return error(403, '仅接受演示页的同源请求。');
    }
    if (request.headers.get('Content-Type')?.split(';')[0].trim().toLowerCase() !== 'application/json') {
      return error(415, '仅支持 JSON。');
    }
    if (!request.body || Number(request.headers.get('Content-Length')) > maxBody) {
      return error(413, '请输入一条简短的消息。');
    }
    let input;
    try {
      input = await readInput(request);
    } catch {
      return error(400, '请输入有效的 JSON。');
    }
    if (!input) return error(400, '请提交单条文本并选择支持的分类模型。');
    if (/sk-or-v1-[\w-]{16,}/i.test(input.text)) return error(400, '请勿提交访问密钥。');
    const key = env.OPENROUTER_API_KEY?.trim();
    if (!key) return error(503, '演示服务尚未就绪。');
    return classify(input, key);
  },
};
