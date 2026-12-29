'use strict';

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const paths = {
  cube: 'M12 3 3.7 7.8v9L12 21.5l8.3-4.7v-9L12 3ZM4 8l8 4.5L20 8M12 12.5v9M8.1 5.6l8 4.5',
  message:
    'M7 18.5H5a2 2 0 0 1-2-2V5.8a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v10.7a2 2 0 0 1-2 2h-7L7 22v-3.5ZM7.5 9h9M7.5 13h6',
  book: 'M12 6v15M3 4.5c3.6-.9 6.5-.6 9 1.5 2.5-2.1 5.4-2.4 9-1.5v14c-3.5-1-6.5-.6-9 1.5-2.5-2.1-5.5-2.5-9-1.5Z',
  down: 'm6 9 6 6 6-6',
  up: 'm6 15 6-6 6 6',
  right: 'm9 6 6 6-6 6',
  play: 'M6 4a1.3 1.3 0 0 1 2-.9l12 7.8a1.3 1.3 0 0 1 0 2.2L8 20.9a1.3 1.3 0 0 1-2-.9Z',
  trash: 'M4 6h16M9 6V3h6v3M6 6l1 13a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-13M10 10v7m4-7v7',
  list: 'M8.5 5H21M8.5 12H21M8.5 19H21M3 5h.8M3 12h.8M3 19h.8',
  file: 'M13.5 2.8H6a2 2 0 0 0-2 2v14.4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9l-6.5-6.2ZM13 3v6.5h6M8 13h8M8 17h6',
  code: 'm7 7-5 5 5 5m10-10 5 5-5 5m-3-14-4 18',
  locate:
    'M20 12a8 8 0 1 1-16 0 8 8 0 0 1 16 0ZM12 2v4m0 12v4M2 12h4m12 0h4m-9 0a1 1 0 1 1-2 0 1 1 0 1 1 2 0',
  activity: 'M2 12h5l3-9 4 18 3-9h5',
  chart: 'M5 20V10m7 10V4m7 16v-7',
  copy: 'M9 9a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2h-8a2 2 0 0 1-2-2Zm6-2V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v10a2 2 0 0 0 2 2h4',
  expand: 'M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5',
  search: 'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0ZM16 16l5 5',
  x: 'M6 6l12 12M18 6 6 18',
  check: 'm4.5 12.5 5 5 10-11',
  clock: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0ZM12 6.5V12l3.7 2.2',
  user: 'M16 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0ZM4.5 20a7.5 5 0 1 1 15 0Z',
  system:
    'M3 6h3m4 0h11M3 12h11m4 0h3M3 18h3m4 0h11M10 6a2 2 0 1 1-4 0 2 2 0 0 1 4 0ZM18 12a2 2 0 1 1-4 0 2 2 0 0 1 4 0ZM10 18a2 2 0 1 1-4 0 2 2 0 0 1 4 0Z',
  loading: 'M21 12a9 9 0 1 1-9-9',
  alert: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 7v6m0 4v-.4',
};
function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}
function icon(name) {
  const span = el('span');
  span.dataset.icon = name;
  span.setAttribute('aria-hidden', 'true');
  // Only the local icon path table is used as markup.
  span.innerHTML =
    '<svg viewBox="0 0 24 24" fill="' +
    (name === 'play' ? 'currentColor' : 'none') +
    '" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="' +
    paths[name] +
    '"/></svg>';
  return span;
}
$$('[data-icon]').forEach((node) => node.replaceWith(icon(node.dataset.icon)));

const pages = window.duBssPages;
const query = $('#query');
const library = $('#library');
const detail = $('#detail');
const titles = { prompt: '提示词', request: '请求 JSON', output: '模型输出', response: '响应 JSON' };
const tabs = { request: 'prompt', response: 'output' };
let info,
  example,
  result,
  selection,
  callIndex = 0,
  busy = false;
let statusMessage = '',
  toastTimer;
let detailText = '',
  matches = [],
  matchIndex = 0;
const number = (value) => (value == null ? '—' : value.toLocaleString('en-US'));
const seconds = (ms) => (ms == null ? '—' : (ms / 1000).toFixed(2) + ' s');
const tokenize = (n) => (n == null ? '用量未返回' : number(n) + ' tokens');
const pretty = (value) => JSON.stringify(value, null, 2);
const call = () => result?.calls[callIndex];
const preview = () => pages && !!info && !result && !busy;
const rule = () => result?.rules[selection] || (preview() && example && pages.rule(example.expected));
const currentRequest = () => call()?.request ?? (preview() && pages.payload(query.value));
const choiceText = (code) => info.intents[code].label;

function empty(target, symbol, title, body) {
  const wrap = el('div', 'placeholder');
  wrap.append(icon(symbol), el('strong', '', title));
  if (body) wrap.append(el('span', '', body));
  target.replaceChildren(wrap);
}

function fields(pairs, cls = '') {
  const list = el('dl', cls);
  for (const [title, value] of pairs) {
    if (value == null || value.length === 0) continue;
    const dd = el('dd');
    if (Array.isArray(value)) {
      const ul = el('ul');
      for (const line of value) ul.append(el('li', '', line));
      dd.append(ul);
    } else dd.textContent = value;
    list.append(el('dt', '', title), dd);
  }
  return list;
}

function updateControls() {
  const needAuth = pages && info && !info.ready;
  $('#run').disabled = busy || !info || (!needAuth && (!info.ready || !query.value.trim()));
  if (pages) {
    $('#disconnect').hidden = !info?.ready;
    $('#disconnect').disabled = busy;
    $('#endpoint').classList.toggle('ready', !!info?.ready);
    $('#endpoint').title = info?.ready ? '使用你的 OpenRouter 额度' : '未连接 OpenRouter';
    $('#endpoint span').textContent = info?.ready ? '已连接' : '未连接';
    $('#shortcut').hidden = !!needAuth;
  }
  $('#examples').disabled = busy || !info;
  query.readOnly = busy;
  $('#clear').hidden = !query.value;
  $('#clear').disabled = busy;
  $('#case-tag').hidden = !example;
  if (example) {
    const sample = result && result === info.demo?.result;
    $('#case-tag').textContent = (sample ? '示例 · ' : '') + example.source.toUpperCase() + ' ' + example.id;
  }
  const note = $('#input-note');
  note.classList.toggle('error', !!info && !info.ready && !pages);
  note.textContent = !info
    ? '正在读取配置…'
    : !info.ready
      ? pages
        ? '预览免费 · 运行时使用你的 OpenRouter 额度'
        : '需在服务端设置 OPENROUTER_API_KEY'
      : example
        ? '预期意图：' + choiceText(example.expected) + ' · ' + example.expected
        : '单轮输入 · 提交后发往 OpenRouter';
  note.title = note.textContent;
  $('#run-text').textContent = busy ? '分类中…' : needAuth ? '连接 OpenRouter' : '运行分类';
  const glyph = icon(busy ? 'loading' : 'play');
  glyph.classList.toggle('spinning', busy);
  $('#run [data-icon]').replaceWith(glyph);
  $('#input-panel').setAttribute('aria-busy', String(busy));
}

function resetOutput() {
  result = null;
  selection = null;
  callIndex = 0;
  statusMessage = '';
  tabs.request = 'prompt';
  tabs.response = 'output';
}

function applyExample(item) {
  resetOutput();
  example = item;
  query.value = example?.text || '';
  render();
  query.focus();
}

function renderRanks() {
  const ranks = $('#ranks'),
    status = $('#result-status'),
    match = $('#match');
  ranks.replaceChildren();
  match.hidden = true;
  if (pages) {
    const browsing = preview() && !statusMessage;
    $('#result-name').textContent = browsing ? '快速示例' : '分类结果';
    $('#results-title .chip').hidden = browsing;
    if (browsing) {
      ranks.hidden = false;
      status.hidden = true;
      for (const item of info.examples.slice(0, 5)) {
        const button = el('button', 'rank');
        button.setAttribute('aria-pressed', String(item === example));
        const about = el('span', 'rank-info');
        about.append(el('span', 'rank-name', item.text), el('span', 'rank-code', choiceText(item.expected)));
        button.append(about, icon('right'));
        button.addEventListener('click', () => applyExample(item));
        ranks.append(button);
      }
      return;
    }
  }
  const valid = !!result?.ranking.length;
  ranks.hidden = !valid;
  status.hidden = valid;
  if (!valid) {
    status.classList.toggle('error', !!statusMessage);
    const sym = icon(statusMessage ? 'alert' : busy ? 'loading' : 'list');
    sym.classList.toggle('spinning', busy);
    status.replaceChildren(
      sym,
      el('strong', '', statusMessage ? '分类未完成' : busy ? '正在等待模型返回' : '等待分类'),
    );
    status.append(
      el(
        'span',
        '',
        statusMessage || (busy ? 'Qwen3.6-27B · OpenRouter' : '运行后会在这里显示 5 个候选意图'),
      ),
    );
    return;
  }
  if (example) {
    const pos = result.ranking.indexOf(example.expected);
    match.hidden = false;
    match.className = 'chip ' + (pos === 0 ? 'hit' : 'miss');
    match.replaceChildren(
      icon(pos === 0 ? 'check' : pos > 0 ? 'list' : 'x'),
      document.createTextNode(pos === 0 ? '首选命中' : pos > 0 ? '第 ' + (pos + 1) + ' 位命中' : '未命中'),
    );
  }
  result.ranking.forEach((code, i) => {
    const row = el('button', 'rank');
    row.dataset.code = code;
    row.setAttribute('aria-pressed', String(code === selection));
    const item = el('span', 'rank-info');
    const meta = el('span', 'rank-meta');
    const name = result.rules[code].name;
    meta.append(el('span', 'rank-code', code));
    if (name !== choiceText(code)) meta.append(el('span', 'rank-description', name));
    item.append(el('span', 'rank-name', choiceText(code)), meta);
    row.title = choiceText(code) + ' · ' + name;
    row.append(el('span', 'rank-number', i + 1), item);
    if (i !== 0 && example?.expected === code) row.append(el('span', 'expected', '预期'));
    row.append(icon('right'));
    row.addEventListener('click', () => {
      selection = code;
      for (const b of $$('.rank')) b.setAttribute('aria-pressed', String(b === row));
      renderRule();
      if (tabs.response === 'output') renderPane('response');
      if (tabs.request === 'prompt') renderPane('request', true);
      if (window.matchMedia('(max-width: 790px)').matches)
        $('#rule-panel').scrollIntoView({ block: 'nearest' });
    });
    ranks.append(row);
  });
}

function renderRule() {
  $('#rule-name').textContent = preview() && example ? '用例预期规则' : '分类规则';
  const panel = $('#rule'),
    data = rule();
  $('#locate').disabled = $('#show-rule').disabled = !data;
  if (!data) return empty(panel, 'file', '分类规则', '选择候选意图，查看对应判据');
  const header = el('div', 'rule-caption');
  header.append(
    el('h3', '', choiceText(data.id)),
    el('span', 'code-label', data.id),
    el('span', 'chip category', info.intents[data.id].category),
  );
  panel.replaceChildren(
    header,
    fields(
      [
        ['名称', data.name],
        ['定义', data.definition],
        ['纳入条件', data.include],
        ['排除条件', data.exclude],
        ['示例', data.samples],
      ],
      'rule-fields',
    ),
  );
  panel.scrollTop = 0;
}

function renderJSON(raw, activeName) {
  const pre = el('pre');
  const re = /"(?:\\.|[^"\\])*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\b(?:true|false|null)\b/g;
  let cursor = 0;
  for (const m of raw.matchAll(re)) {
    pre.append(raw.slice(cursor, m.index));
    const text = m[0];
    cursor = m.index + text.length;
    const key = raw[cursor] === ':';
    const cls = key ? 'json-key' : text[0] === '"' ? 'json-string' : 'json-constant';
    const selected = !!activeName && text === JSON.stringify(activeName);
    pre.append(el(selected ? 'mark' : 'span', selected ? 'selected-name' : cls, text));
  }
  pre.append(raw.slice(cursor));
  return pre;
}

function content(tab) {
  const data = call();
  if (tab === 'request') return pretty(currentRequest());
  if (tab === 'response') {
    if (data.response == null) return data.error || '';
    return typeof data.response === 'string' ? data.response : pretty(data.response);
  }
  if (tab === 'prompt')
    return currentRequest()
      .messages.map((m) => m.role.toUpperCase() + '\n' + m.content)
      .join('\n\n');
  const text = data.response?.choices?.[0]?.message?.content;
  return typeof text === 'string' ? text : data.error || '';
}

function scrollToMark(parent, mark) {
  if (!mark) return;
  parent.scrollTop += mark.getBoundingClientRect().top - parent.getBoundingClientRect().top - 32;
}

function promptView(target, locate) {
  target.replaceChildren();
  // Keep the full system and user content; show the short user input above the long rules.
  for (const message of [...currentRequest().messages].reverse()) {
    const role = el('div', 'role');
    role.append(
      icon(message.role === 'user' ? 'user' : 'system'),
      message.role === 'user' ? 'User' : 'System',
    );
    const body = el('div', 'message-text');
    body.dir = 'auto';
    const text = message.content;
    const start =
      locate && message.role === 'system' && rule()
        ? text.indexOf('{"name": ' + JSON.stringify(rule().name) + ',')
        : -1;
    if (start < 0) body.textContent = text;
    else {
      const next = text.indexOf(', {"name": ', start + 1);
      const end = next < 0 ? text.indexOf('}]\n', start) + 1 : next;
      if (end <= start) body.textContent = text;
      else body.append(text.slice(0, start), el('mark', '', text.slice(start, end)), text.slice(end));
    }
    target.append(role, body);
  }
  target.scrollTop = 0;
  if (locate) scrollToMark(target, target.querySelector('mark'));
}

function renderPane(side, locate = false) {
  const target = $('#' + side + '-body');
  const tab = tabs[side],
    data = call();
  for (const b of $$('#' + side + '-pane [data-tab]'))
    b.setAttribute('aria-pressed', String(b.dataset.tab === tab));
  const showingPreview = side === 'request' && preview() && !!info;
  for (const b of $$('#' + side + '-pane [data-action]')) b.disabled = !data && !showingPreview;
  const tokenLabel = side === 'request' ? $('#input-tokens') : $('#output-tokens');
  tokenLabel.textContent = data ? tokenize(side === 'request' ? data.input_tokens : data.output_tokens) : '';
  if (showingPreview) tokenLabel.textContent = '预览';
  if (!data && !showingPreview) {
    if (pages && side === 'response' && !info?.ready && !busy) {
      return empty(
        target,
        'cube',
        '使用自己的 OpenRouter 账户',
        '授权后点“运行分类”获取真实的 Top 5 及 token 用量。',
      );
    }
    const isRequest = side === 'request';
    return empty(
      target,
      isRequest ? 'code' : 'message',
      isRequest ? '完整提示词' : '模型返回',
      isRequest ? '提交后显示输入 token 数' : '提交后显示输出和原始响应',
    );
  }
  if (tab === 'prompt') return promptView(target, locate);
  const text = content(tab);
  if (tab === 'output') {
    const header = el('div', 'role');
    header.append(icon('cube'), 'Assistant');
    target.replaceChildren(header);
    try {
      target.append(renderJSON(pretty(JSON.parse(text)), rule()?.name));
    } catch {
      target.append(el('pre', '', text || '本次响应没有可用的输出内容。'));
    }
  } else {
    target.replaceChildren(renderJSON(text));
  }
  target.scrollTop = 0;
}

function renderCall() {
  $('#inspector-name').textContent = preview() ? '请求预览' : '模型调用';
  const data = call();
  $('#call-summary').hidden = !data;
  $('#call-error').hidden = !data || data.ok;
  if (data) {
    $('#provider').textContent = data.provider || 'OpenRouter';
    $('#duration').replaceChildren(icon('clock'), seconds(data.ms));
    if (!data.ok) $('#call-error').textContent = data.error;
  }
  const selector = $('#attempt');
  selector.hidden = !result || result.calls.length < 2;
  selector.replaceChildren();
  if (result)
    result.calls.forEach((step, i) => {
      const opt = el('option', '', '第 ' + (i + 1) + ' 次 · ' + (step.ok ? '成功' : '失败'));
      opt.value = i;
      selector.add(opt);
    });
  selector.value = callIndex;
  renderPane('request');
  renderPane('response');
}

function render() {
  updateControls();
  renderRanks();
  renderRule();
  renderCall();
}

async function classify(event) {
  event.preventDefault();
  if (busy || !info) return;
  if (pages && !info.ready) {
    $('#authorize').showModal();
    return;
  }
  if (!info.ready || !query.value.trim()) return;
  resetOutput();
  busy = true;
  render();
  try {
    let data;
    if (pages) {
      data = await pages.classify(query.value);
      info.ready = pages.connected();
    } else {
      const response = await fetch('/api/classify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: query.value }),
      });
      data = await response.json();
    }
    if (data.calls?.length) {
      result = data;
      callIndex = data.calls.length - 1;
      selection = data.ranking[0];
      if (!selection) statusMessage = call()?.error || '未获得 5 个有效候选，请检查调用详情。';
    } else statusMessage = data.error || '服务未返回有效结果。';
  } catch {
    statusMessage = pages
      ? 'OpenRouter 调用未完成，请重试。'
      : '无法连接到本地服务，请确认 Playground 正在运行。';
  } finally {
    busy = false;
    render();
  }
}

$('#input-panel').addEventListener('submit', classify);
$('#clear').addEventListener('click', () => applyExample(null));
query.addEventListener('input', () => {
  if (busy) return;
  query.value = query.value.replace(/[\r\n\u2028\u2029]+/g, ' ');
  example = null;
  if (pages || result || statusMessage) {
    resetOutput();
    render();
  } else updateControls();
});
query.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.isComposing) {
    e.preventDefault();
    $('#input-panel').requestSubmit();
  }
});
if (!/Mac|iPhone|iPad/.test(navigator.platform)) $('#shortcut').textContent = 'Ctrl ↵';
$('#attempt').addEventListener('change', (e) => {
  callIndex = Number(e.target.value);
  renderCall();
});
$('#locate').addEventListener('click', () => {
  tabs.request = 'prompt';
  renderPane('request', true);
  $('#request-body').focus({ preventScroll: true });
  $('#request-body').scrollIntoView({ block: 'nearest' });
});

function showToast(text) {
  const toast = $('#toast');
  toast.textContent = text;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (toast.hidden = true), 1900);
}

async function copy(text, button) {
  try {
    await navigator.clipboard.writeText(text);
    button.replaceChildren(icon('check'));
    setTimeout(() => button.replaceChildren(icon('copy')), 1600);
    if (!detail.open) showToast('已复制');
  } catch {
    if (!detail.open) openText('复制内容', text);
    const range = document.createRange();
    range.selectNodeContents($('#full'));
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
  }
}

function showDetail(title, compact = false) {
  $('#detail-title').textContent = title;
  $('#detail-tokens').textContent = '';
  $('#detail-copy').hidden = $('#text-finder').hidden = compact;
  detail.className = compact ? 'compact' : 'large';
  const area = $('#full');
  area.replaceChildren();
  detail.showModal();
  return area;
}

function selectMatch(step) {
  if (!matches.length) return;
  matches[matchIndex].classList.remove('active');
  matchIndex = (matchIndex + step + matches.length) % matches.length;
  matches[matchIndex].classList.add('active');
  $('#count').textContent = matchIndex + 1 + ' / ' + matches.length;
  scrollToMark($('#full'), matches[matchIndex]);
}

function searchDetail() {
  const word = $('#find').value;
  const area = $('#full');
  matches = [];
  matchIndex = 0;
  area.scrollTop = 0;
  const pre = el('pre');
  if (!word) {
    if (detailText.startsWith('{')) area.replaceChildren(renderJSON(detailText));
    else {
      pre.textContent = detailText;
      area.replaceChildren(pre);
    }
  } else {
    const source = detailText.toLowerCase();
    const term = word.toLowerCase();
    let offset = 0,
      pos = source.indexOf(term);
    while (pos !== -1) {
      const mark = el('mark', '', detailText.slice(pos, pos + word.length));
      pre.append(detailText.slice(offset, pos), mark);
      matches.push(mark);
      offset = pos + word.length;
      pos = source.indexOf(term, offset);
    }
    pre.append(detailText.slice(offset));
    area.replaceChildren(pre);
  }
  $('#count').textContent = word ? '0 / 0' : '';
  $('#prev').disabled = $('#next').disabled = matches.length === 0;
  selectMatch(0);
}

function openText(title, text, tokens = '') {
  detailText = text;
  showDetail(title);
  $('#detail-tokens').textContent = tokens;
  $('#find').value = '';
  searchDetail();
  $('#find').focus();
}

$('#find').addEventListener('input', searchDetail);
$('#find').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.isComposing) {
    e.preventDefault();
    selectMatch(e.shiftKey ? -1 : 1);
  }
});
$('#next').addEventListener('click', () => selectMatch(1));
$('#prev').addEventListener('click', () => selectMatch(-1));
$('#show-rule').addEventListener('click', () => openText('分类规则 · ' + rule().id, pretty(rule())));
$('#detail-copy').addEventListener('click', (e) => copy(detailText, e.currentTarget));
$('#metrics').addEventListener('click', () => {
  const data = call();
  const area = showDetail('调用详情', true);
  const sum = (key) =>
    result.calls.every((c) => c[key] != null) ? result.calls.reduce((total, c) => total + c[key], 0) : null;
  const totalCost = sum('cost');
  const totals =
    result.calls.length > 1
      ? [
          ['累计输入', tokenize(sum('input_tokens'))],
          ['累计输出', tokenize(sum('output_tokens'))],
          ['累计费用', totalCost == null ? '—' : totalCost.toFixed(6) + ' credits'],
          ['累计耗时', seconds(result.model_call_ms)],
        ]
      : [];
  area.append(
    fields([
      ['模型', data.model || info.model],
      ['服务商', data.provider || '—'],
      ['接口', 'OpenRouter · Chat Completions'],
      ['当前请求', '第 ' + (callIndex + 1) + ' 次，共 ' + result.calls.length + ' 次'],
      ['输入', tokenize(data.input_tokens)],
      ['输出', tokenize(data.output_tokens)],
      ['其中推理', tokenize(data.reasoning_tokens)],
      ['结束原因', data.response?.choices?.[0]?.finish_reason || '—'],
      ['HTTP 状态', data.status ?? '—'],
      ['本次耗时', seconds(data.ms)],
      ['本次费用', data.cost == null ? '—' : data.cost.toFixed(6) + ' credits'],
      ...totals,
    ]),
  );
});
for (const pane of $$('.pane')) {
  const side = pane.id.split('-')[0];
  for (const btn of pane.querySelectorAll('[data-tab]')) {
    btn.addEventListener('click', () => {
      tabs[side] = btn.dataset.tab;
      renderPane(side);
    });
  }
  const copyBtn = pane.querySelector('[data-action=copy]');
  copyBtn.addEventListener('click', () => copy(content(tabs[side]), copyBtn));
  pane.querySelector('[data-action=expand]').addEventListener('click', () => {
    const tab = tabs[side];
    const text = tab === 'output' ? $('#response-body pre').textContent : content(tab);
    const located = tab === 'prompt' && $('#request-body mark') && rule();
    openText(titles[tab], text, pane.querySelector('.tokens').textContent);
    if (located) {
      $('#find').value = located.name;
      searchDetail();
      $('#find').select();
    }
  });
}

function renderCases() {
  const filter = $('#source').value,
    q = $('#case-search').value.trim().toLowerCase();
  const cases = info.examples.filter(
    (item) =>
      (!filter || filter === item.source) &&
      [item.id, item.text, item.expected, choiceText(item.expected)].some((t) => t.toLowerCase().includes(q)),
  );
  const container = $('#cases');
  container.replaceChildren();
  const fragment = document.createDocumentFragment();
  for (const item of cases) {
    const btn = el('button', 'case');
    const header = el('span', 'case-info');
    header.append(el('span', 'chip', item.source.toUpperCase() + ' · ' + item.id), choiceText(item.expected));
    btn.append(header, el('span', '', item.text));
    btn.addEventListener('click', () => {
      library.close();
      applyExample(item);
    });
    fragment.append(btn);
  }
  if (cases.length) container.append(fragment);
  else empty(container, 'search', '没有匹配的用例', '换一个搜索词试试');
  container.scrollTop = 0;
  $('#case-count').textContent = cases.length + ' 条单轮用例 · 选择后填入输入框，点击运行分类后提交';
}

$('#examples').addEventListener('click', () => {
  $('#case-search').value = '';
  $('#source').value = '';
  renderCases();
  library.showModal();
  $('#case-search').focus();
});
$('#case-search').addEventListener('input', renderCases);
$('#source').addEventListener('change', renderCases);
for (const dialog of [detail, library, $('#authorize')]) {
  dialog.querySelector('.close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', (e) => {
    if (e.target === dialog) {
      const r = dialog.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom)
        dialog.close();
    }
  });
}
detail.addEventListener('close', () => {
  detailText = '';
  matches = [];
  $('#full').replaceChildren();
  $('#find').value = '';
});

async function init() {
  try {
    if (document.documentElement.hasAttribute('data-pages') && !pages)
      throw new Error('公开版脚本未能加载，请刷新页面。');
    if (pages) {
      info = await pages.load();
      example = info.examples.find((x) => x.id === info.caseId) || info.examples[0];
      if (info.draft != null) {
        query.value = info.draft;
        example = null;
        delete info.draft;
      } else query.value = example.text;
      if (info.notice) statusMessage = info.notice;
      if (info.ready) showToast('OpenRouter 已连接，可运行分类');
      return;
    }
    const resp = await fetch('/api/info');
    if (!resp.ok) throw new Error('config unavailable');
    info = await resp.json();
    $('#endpoint').classList.toggle('ready', info.ready);
    $('#endpoint').title = info.ready ? '已配置 OpenRouter 访问凭据' : '服务端未配置密钥';
    if (info.demo?.result) {
      example = info.examples.find((e) => e.id === info.demo.id);
      query.value = example.text;
      result = info.demo.result;
      callIndex = result.calls.length - 1;
      selection = result.ranking[0];
    }
  } catch (err) {
    statusMessage = document.documentElement.hasAttribute('data-pages')
      ? '无法加载公开版，请确认使用 HTTPS 并在独立窗口打开，或刷新重试。'
      : '无法加载配置，请检查本地服务后刷新。';
  } finally {
    render();
  }
}
if (pages) {
  $('#continue').addEventListener('click', async () => {
    try {
      $('#continue').disabled = true;
      await pages.connect(example?.id, example ? null : query.value);
    } catch (err) {
      $('#auth-notice').textContent = err.message;
      $('#auth-notice').hidden = false;
      $('#continue').disabled = false;
    }
  });
  $('#disconnect').addEventListener('click', () => {
    pages.disconnect();
    info.ready = false;
    applyExample(info.examples[0]);
    showToast('已断开，当前页面的密钥已清除');
  });
  window.addEventListener('pagehide', () => pages.disconnect());
  window.addEventListener('pageshow', (e) => {
    if (e.persisted) location.reload();
  });
}
init();
