const form = document.getElementById('search-form');
const queryInput = document.getElementById('query');
const queryText = document.getElementById('query-text');
const searchButton = document.getElementById('search-button');
const section = document.getElementById('results-section');
const status = document.getElementById('status');
const results = document.getElementById('results');
const count = document.getElementById('result-count');
const preview = document.getElementById('image-preview');
const previewContent = document.getElementById('preview-content');
document.getElementById('close-preview').addEventListener('click', () => preview.close());
preview.addEventListener('click', event => {
  if (event.target === preview) preview.close();
});
preview.addEventListener('close', () => previewContent.replaceChildren());
let activeRequest;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function showStatus(title, message, isError = false) {
  status.replaceChildren(
    element('span', 'status-mark', isError ? '!' : '⌕'),
    element('p', 'status-title', title),
    element('p', '', message)
  );
  status.classList.toggle('error', isError);
  status.hidden = false;
}

async function loadQueries() {
  try {
    const response = await fetch('/api/queries');
    if (!response.ok) throw new Error('Không thể tải danh sách Q1–Q10.');
    const data = await response.json();
    if (!Array.isArray(data.queries) || data.queries.length !== 10) throw new Error('Danh sách query không hợp lệ.');
    const options = data.queries.map(item => {
      if (!/^Q(?:0[1-9]|10)$/.test(item.query_id) || typeof item.query !== 'string' || !item.query.trim()) {
        throw new Error('Danh sách query không hợp lệ.');
      }
      const option = element('option', '', `Q${Number(item.query_id.slice(1))}`);
      option.value = item.query_id;
      option.dataset.query = item.query;
      return option;
    });
    queryInput.replaceChildren(...options);
    queryInput.disabled = false;
    searchButton.disabled = false;
    queryText.textContent = queryInput.selectedOptions[0].dataset.query;
  } catch (error) {
    queryInput.replaceChildren(element('option', '', 'Queries unavailable'));
    showStatus('Không thể tải truy vấn', error.message, true);
  }
}

queryInput.addEventListener('change', () => {
  if (activeRequest) activeRequest.abort();
  activeRequest = null;
  section.setAttribute('aria-busy', 'false');
  results.replaceChildren();
  count.textContent = '';
  showStatus('Chọn phương pháp', 'Bấm Search để tìm kiếm với truy vấn đã chọn.');
  queryText.textContent = queryInput.selectedOptions[0]?.dataset.query || '';
});
loadQueries();

function safeUrl(value) {
  if (typeof value !== 'string' || !value.trim()) return null;
  try {
    const url = new URL(value, window.location.origin);
    if (!['http:', 'https:'].includes(url.protocol)) return null;
    return url.href;
  } catch {
    return null;
  }
}

function mediaUrl(value) {
  const url = safeUrl(value);
  const mediaBase = safeUrl(document.querySelector('meta[name="media-base-url"]')?.content || '/');
  if (!url || !mediaBase) return null;
  const source = new URL(url);
  return new URL(source.pathname + source.search, mediaBase).href;
}

function score(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(4) : 'Không có';
}

function rank(value) {
  return Number.isInteger(value) && value > 0 ? `#${value}` : 'Không có';
}

function renderResult(item, index, method) {
  const card = element('button', `candidate${index < 5 ? ` rank-${index + 1}` : ''}`);
  card.type = 'button';
  const imageUrl = mediaUrl(item.image_url);
  const pose = String(item.pose_name || item.image_id || 'Khung hình');
  if (imageUrl) {
    const image = document.createElement('img');
    image.src = imageUrl;
    image.alt = pose;
    image.loading = 'lazy';
    image.addEventListener('error', () => image.replaceWith(element('span', '', 'Không thể tải hình ảnh')));
    card.append(image);
  } else {
    card.append(element('span', '', 'Không có đường dẫn hình ảnh hợp lệ'));
  }

  card.setAttribute('aria-label', `Result ${index + 1}: ${pose}`);
  card.append(element('span', 'rank-badge', `#${index + 1}`));
  const details = element('div', 'preview-details');
  const heading = element('h3', '', `#${index + 1} · ${pose}`);
  const metadata = element('p', 'card-meta');
  const channel = item.channel ? String(item.channel) : 'Không rõ kênh';
  const timestamp = item.timestamp !== null && item.timestamp !== undefined && item.timestamp !== '' ? String(item.timestamp) : 'Không rõ thời điểm';
  metadata.append(document.createTextNode(`${channel} · ${timestamp}`));
  const videoUrl = safeUrl(item.video_url);
  if (videoUrl) {
    metadata.append(document.createElement('br'));
    const link = element('a', '', 'Xem video nguồn ↗');
    link.href = videoUrl;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    metadata.append(link);
  }
  const caption = typeof item.caption === 'string' && item.caption.trim()
    ? element('p', 'card-caption', item.caption)
    : null;
  const scores = element('div', 'scores');
  const labels = method === 'fusion'
    ? [['BGE-M3 dense', item.semantic_score], ['BM25', item.bm25_score], ['RRF', item.rrf_score]]
    : method === 'bm25' ? [['BM25', item.bm25_score]]
    : [[method === 'bge-m3' ? 'BGE-M3 dense' : method === 'pe-core' ? 'PE-Core' : 'SigLIP 2 Giant', item.semantic_score]];
  for (const [label, value] of labels) {
    if (typeof value !== 'number' || !Number.isFinite(value)) continue;
    const entry = element('span');
    entry.append(document.createTextNode(`${label} `), element('strong', '', score(value)));
    scores.append(entry);
  }
  details.append(heading, metadata);
  if (caption) details.append(caption);
  if (scores.childElementCount) details.append(scores);
  if (method === 'fusion') {
    const ranks = [];
    if (Number.isInteger(item.semantic_rank) && item.semantic_rank > 0) ranks.push(`Hạng BGE-M3: ${rank(item.semantic_rank)}`);
    if (Number.isInteger(item.bm25_rank) && item.bm25_rank > 0) ranks.push(`Hạng BM25: ${rank(item.bm25_rank)}`);
    if (ranks.length) details.append(element('p', 'score-note', ranks.join(' · ')));
  }
  card.addEventListener('click', () => {
    previewContent.replaceChildren();
    if (imageUrl) {
      const image = element('img', 'preview-image');
      image.src = imageUrl;
      image.alt = pose;
      previewContent.append(image);
    }
    previewContent.append(details);
    preview.showModal();
  });
  return card;
}

function errorDetail(data, fallback) {
  if (typeof data?.detail === 'string') return data.detail;
  if (Array.isArray(data?.detail)) return data.detail.map(item => item.msg || String(item)).join('; ');
  return fallback;
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  const queryId = queryInput.value;
  const methods = Array.from(form.querySelectorAll('input[name="method"]:checked'));
  if (!queryId) {
    queryInput.focus();
    showStatus('Hãy chọn query', 'Chọn một truy vấn từ Q1 đến Q10.', true);
    return;
  }
  if (!methods.length) {
    showStatus('Hãy chọn phương pháp', 'Chọn ít nhất một phương pháp để tìm kiếm.', true);
    return;
  }
  if (activeRequest) activeRequest.abort();
  const controller = new AbortController();
  activeRequest = controller;
  section.setAttribute('aria-busy', 'true');
  status.hidden = true;
  count.textContent = `${queryInput.selectedOptions[0].textContent} · Mỗi hàng là thứ hạng riêng; điểm giữa các phương pháp không cùng thang đo.`;
  results.replaceChildren();
  const rows = methods.map(input => {
    const row = element('section', 'method-result');
    const heading = element('h3', '', input.parentElement.textContent.trim());
    const message = element('p', 'method-status', 'Đang chờ');
    message.setAttribute('role', 'status');
    const grid = element('div', 'candidate-grid');
    row.append(heading, message, grid);
    results.append(row);
    return { method: input.value, message, grid };
  });

  for (const row of rows) {
    if (controller.signal.aborted) break;
    row.message.textContent = 'Đang tìm kiếm (có thể chờ máy chủ tải mô hình)…';
    const started = performance.now();
    try {
      const response = await fetch('/api/search/indexed', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query_id: queryId, limit: 10, method: row.method }),
        signal: controller.signal
      });
      const data = await response.json().catch(() => null);
      if (activeRequest !== controller) return;
      if (!response.ok) throw new Error(errorDetail(data, `Máy chủ trả về lỗi ${response.status}.`));
      if (!data || !Array.isArray(data.results)) throw new Error('Phản hồi từ máy chủ không đúng định dạng.');
      const elapsed = ((performance.now() - started) / 1000).toFixed(2);
      row.message.textContent = `${data.results.length ? `${data.results.length} kết quả` : 'Không tìm thấy kết quả.'} · ${elapsed} giây (bao gồm kết nối mạng)`;
      data.results.slice(0, 10).forEach((item, index) => row.grid.append(renderResult(item, index, row.method)));
    } catch (error) {
      if (controller.signal.aborted || activeRequest !== controller) return;
      row.message.classList.add('error');
      const elapsed = ((performance.now() - started) / 1000).toFixed(2);
      const message = error.message === 'Failed to fetch'
        ? 'Không thể kết nối tới máy chủ. Vui lòng kiểm tra kết nối và thử lại.'
        : error.message;
      row.message.textContent = `${message} · ${elapsed} giây (bao gồm kết nối mạng)`;
    }
  }
  if (activeRequest === controller) {
    activeRequest = null;
    section.setAttribute('aria-busy', 'false');
  }
});
