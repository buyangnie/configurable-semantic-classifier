// Run against the actual generated bundle, with the OpenRouter fetch replaced in memory.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { test } from 'node:test';
import { pathToFileURL } from 'node:url';

const root = resolve(process.argv[2]);
const { default: worker } = await import(pathToFileURL(resolve(root, 'worker.mjs')));
const catalog = JSON.parse(await readFile(resolve(root, 'public/catalog.json'), 'utf8'));
const origin = 'https://playground.example';
const input = { text: "What's my balance?" };
const env = { OPENROUTER_API_KEY: 'server-only-fixture-value' };
const ranking = ['SI_00005', 'SI_00077', 'SI_00076', 'SI_00093', 'SI_00078'];
const names = ranking.map((code) => catalog.rules[code].name);

function submit(data, headers = {}, bindings = env) {
  return worker.fetch(
    new Request(origin + '/api/classify', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Origin: origin, ...headers },
      body: JSON.stringify(data),
    }),
    bindings,
  );
}

function reply(labels) {
  return {
    model: 'qwen/qwen3.6-27b',
    usage: { prompt_tokens: 3700, completion_tokens: 42 },
    choices: [{ finish_reason: 'stop', message: { content: JSON.stringify({ labels }) } }],
  };
}

test('Only one single-line text field is accepted from this origin', async (t) => {
  const outbound = t.mock.method(globalThis, 'fetch', () => {
    throw Error('unexpected');
  });
  for (const data of [
    null,
    [],
    {},
    { text: ' ' },
    { text: 'a\nb' },
    { text: 1 },
    { ...input, model: 'something-else' },
    { ...input, model: '__proto__' },
    { ...input, model: null },
    { ...input, model: ['qwen/qwen3.5-9b'] },
    { ...input, model: 'qwen/qwen3.5-9b', reasoning: { effort: 'high' } },
    { ...input, messages: [] },
  ]) {
    assert.equal((await submit(data)).status, 400);
  }
  assert.equal((await submit({ text: 'a'.repeat(65537) })).status, 400);
  assert.equal((await submit(input, { Origin: 'https://foreign.example' })).status, 403);
  assert.equal((await submit(input, { 'Content-Type': 'text/plain' })).status, 415);
  assert.equal((await submit(input, {}, {})).status, 503);
  assert.equal(outbound.mock.callCount(), 0);
});

test('A short answer retries with the same fixed model and stricter instructions', async (t) => {
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    calls.push([url, init]);
    return Response.json(reply(calls.length === 1 ? names.slice(0, 1) : names));
  });
  const res = await submit(input, { Authorization: 'Bearer ignored' });
  assert.equal(res.status, 200);
  assert.equal(res.headers.get('Cache-Control'), 'no-store');
  const body = await res.json();
  assert.equal(calls.length, 2);
  assert.deepEqual(body.ranking, ranking);
  assert.deepEqual(body.calls[1].response, reply(names));
  assert.equal(body.calls[1].input_tokens, 3700);
  assert.equal(body.calls[1].output_tokens, 42);
  assert.ok(!JSON.stringify(body).includes(env.OPENROUTER_API_KEY));
  for (const [i, [url, init]] of calls.entries()) {
    assert.equal(url, 'https://openrouter.ai/api/v1/chat/completions');
    assert.equal(init.headers.Authorization, 'Bearer ' + env.OPENROUTER_API_KEY);
    assert.equal(init.redirect, 'manual');
    const expected = structuredClone(catalog.request);
    expected.messages[1].content = input.text;
    if (i) expected.messages[0].content += catalog.retrySuffix;
    assert.deepEqual(JSON.parse(init.body), expected);
    assert.deepEqual(body.calls[i].request, expected);
  }
});

test('No made-up candidates after two invalid answers', async (t) => {
  const outbound = t.mock.method(globalThis, 'fetch', async () =>
    Response.json(reply(Array(5).fill(names[0]))),
  );
  const res = await submit(input);
  assert.equal(res.status, 502);
  assert.deepEqual((await res.json()).ranking, []);
  assert.equal(outbound.mock.callCount(), 2);
});

test('Provider errors do not expose metadata or trigger a second call', async (t) => {
  const outbound = t.mock.method(globalThis, 'fetch', async () =>
    Response.json(
      {
        error: { code: 402, message: env.OPENROUTER_API_KEY, metadata: 'private-details' },
      },
      { status: 402 },
    ),
  );
  const res = await submit(input);
  const body = await res.text();
  assert.equal(res.status, 502);
  assert.match(body, /额度/);
  assert.ok(!body.includes(env.OPENROUTER_API_KEY) && !body.includes('private-details'));
  assert.equal(outbound.mock.callCount(), 1);
});

test('Never return a key even if a provider echoes it in an otherwise valid answer', async (t) => {
  t.mock.method(globalThis, 'fetch', async () =>
    Response.json({ ...reply(names), provider: env.OPENROUTER_API_KEY }),
  );
  const res = await submit(input);
  assert.equal(res.status, 502);
  assert.ok(!(await res.text()).includes(env.OPENROUTER_API_KEY));
});

test('Only the selected public model changes on both attempts', async (t) => {
  assert.deepEqual(catalog.models, ['qwen/qwen3.6-27b', 'qwen/qwen3.5-9b']);
  const calls = [];
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    const body = JSON.parse(init.body);
    calls.push(body);
    const labels = calls.length % 2 ? names.slice(0, 1) : names;
    return Response.json({ ...reply(labels), model: body.model });
  });
  for (const model of catalog.models) {
    const res = await submit({ ...input, model });
    assert.equal(res.status, 200);
    const body = await res.json();
    assert.deepEqual(body.ranking, ranking);
    assert.equal(body.calls.length, 2);
    for (const call of body.calls) {
      assert.equal(call.request.model, model);
      assert.equal(call.response.model, model);
      assert.equal(call.request.max_tokens, 8192);
      assert.deepEqual(call.request.reasoning, { effort: 'none' });
    }
  }
  assert.equal(calls.length, 4);
  for (let i = 0; i < 2; i++) {
    assert.deepEqual(calls[i + 2], { ...calls[i], model: catalog.models[1] });
  }
});
