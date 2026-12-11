const form = document.getElementById('search-form');
const queryInput = document.getElementById('query');
const button = document.getElementById('search-button');
const section = document.getElementById('results-section');
const status = document.getElementById('status');
const results = document.getElementById('results');
const count = document.getElementById('result-count');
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

function safeUrl(value, sameOrigin = false) {
  if (typeof value !== 'string' || !value.trim()) return null;
  try {
    const url = new URL(value, window.location.origin);
    if (!['http:', 'https:'].includes(url.protocol)) return null;
    if (sameOrigin && url.origin !== window.location.origin) return null;
    return url.href;
  } catch {
    return null;
  }
}

function score(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(4) : 'Không có';
}

function rank(value) {
  return Number.isInteger(value) && value > 0 ? `#${value}` : 'Không có';
}

function renderResult(item, index) {
  const card = element('article', 'result-card');
  const imageWrap = element('div', 'image-wrap');
  const imageUrl = safeUrl(item.image_url, true);
  const pose = String(item.pose_name || item.image_id || 'Khung hình');
  if (imageUrl) {
    const image = document.createElement('img');
    image.src = imageUrl;
    image.alt = pose;
    image.loading = 'lazy';
    image.addEventListener('error', () => imageWrap.replaceChildren(element('span', '', 'Không thể tải hình ảnh')));
    imageWrap.append(image);
  } else {
    imageWrap.append(element('span', '', 'Không có đường dẫn hình ảnh hợp lệ'));
  }

  const heading = element('div', 'card-top');
  heading.append(element('h3', '', pose), element('span', 'rank', `#${index + 1} · RRF`));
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
  const scores = element('div', 'scores');
  for (const [label, value] of [['Semantic', item.semantic_score], ['BM25', item.bm25_score], ['RRF', item.rrf_score]]) {
    const entry = element('span');
    entry.append(document.createTextNode(`${label} `), element('strong', '', score(value)));
    scores.append(entry);
  }
  const ranks = element('p', 'score-note', `Hạng semantic: ${rank(item.semantic_rank)} · Hạng BM25: ${rank(item.bm25_rank)}`);
  card.append(imageWrap, heading, metadata, scores, ranks);
  return card;
}

function errorDetail(data, fallback) {
  if (typeof data?.detail === 'string') return data.detail;
  if (Array.isArray(data?.detail)) return data.detail.map(item => item.msg || String(item)).join('; ');
  return fallback;
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  const query = queryInput.value.trim();
  if (!query) {
    queryInput.focus();
    showStatus('Hãy nhập nội dung tìm kiếm', 'Bạn có thể dùng tiếng Việt hoặc tiếng Anh.', true);
    return;
  }
  if (activeRequest) activeRequest.abort();
  const controller = new AbortController();
  activeRequest = controller;
  button.disabled = true;
  button.textContent = 'Đang tìm...';
  section.setAttribute('aria-busy', 'true');
  results.replaceChildren();
  count.textContent = '';
  showStatus('Đang tìm kiếm', 'Đang đối chiếu mô tả với bộ dữ liệu.');

  try {
    const response = await fetch('/api/search', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, limit: 50 }),
      signal: controller.signal
    });
    const data = await response.json().catch(() => null);
    if (!response.ok) throw new Error(errorDetail(data, `Máy chủ trả về lỗi ${response.status}.`));
    if (!data || !Array.isArray(data.results)) throw new Error('Phản hồi từ máy chủ không đúng định dạng.');
    count.textContent = `${data.results.length} kết quả`;
    if (!data.results.length) {
      showStatus('Không tìm thấy kết quả', 'Hãy thử mô tả khác hoặc sử dụng từ khóa khác.');
    } else {
      status.hidden = true;
      const fragment = document.createDocumentFragment();
      data.results.forEach((item, index) => fragment.append(renderResult(item, index)));
      results.replaceChildren(fragment);
    }
  } catch (error) {
    if (error.name !== 'AbortError') {
      showStatus('Không thể tìm kiếm', error.message === 'Failed to fetch' ? 'Không thể kết nối tới máy chủ. Vui lòng kiểm tra kết nối và thử lại.' : error.message, true);
    }
  } finally {
    if (activeRequest === controller) {
      activeRequest = null;
      button.disabled = false;
      button.textContent = 'Tìm kiếm ↗';
      section.setAttribute('aria-busy', 'false');
    }
  }
});
