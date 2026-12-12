const searchView = document.getElementById('search-view');
const datasetView = document.getElementById('dataset-view');
const galleryStatus = document.getElementById('gallery-status');
const galleryRows = document.getElementById('gallery-rows');
const gallerySplit = document.getElementById('gallery-split');
let datasetItems = null;
let datasetLoading = false;

function renderGallery() {
  const filtered = datasetItems.filter(item => gallerySplit.value === 'all' || item.split === gallerySplit.value);
  galleryRows.replaceChildren();
  galleryStatus.hidden = filtered.length > 0;
  galleryStatus.classList.remove('error');
  galleryStatus.textContent = 'No images found for this split.';
  const groups = new Map();
  for (const item of filtered) {
    const key = JSON.stringify([item.pose_id, item.pose_name]);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(item);
  }
  document.getElementById('gallery-summary').textContent = `${filtered.length} images · ${groups.size} categories`;
  for (const items of groups.values()) {
    const row = element('section', 'gallery-row');
    const category = element('div', 'gallery-category');
    category.append(element('h2', '', items[0].pose_name), element('p', '', `${items.length} ${items.length === 1 ? 'image' : 'images'}`));
    const cards = element('div', 'gallery-cards');
    for (const item of items) {
      const label = item.split === 'db' ? 'Database' : 'Query';
      const card = element('button', 'gallery-card');
      card.type = 'button';
      card.setAttribute('aria-label', `${item.image_id} · ${label} · ${item.pose_name}`);
      const imageUrl = mediaUrl(item.image_url);
      if (imageUrl) {
        const image = element('img');
        image.src = imageUrl;
        image.alt = `${item.pose_name} · ${item.image_id}`;
        image.loading = 'lazy';
        image.addEventListener('error', () => image.replaceWith(element('span', 'gallery-placeholder', 'Image unavailable')));
        card.append(image);
      } else {
        card.append(element('span', 'gallery-placeholder', 'Image unavailable'));
      }
      card.append(element('span', 'gallery-card-id', item.image_id), element('span', 'gallery-card-split', label));
      card.addEventListener('click', () => {
        previewContent.replaceChildren();
        if (imageUrl) {
          const image = element('img', 'preview-image');
          image.src = imageUrl;
          image.alt = `${item.pose_name} · ${item.image_id}`;
          previewContent.append(image);
        }
        const details = element('div', 'preview-details');
        details.append(element('h3', '', item.image_id), element('p', 'card-meta', `${label} · ${item.pose_id} · ${item.pose_name}`));
        previewContent.append(details);
        preview.showModal();
      });
      cards.append(card);
    }
    row.append(category, cards);
    galleryRows.append(row);
  }
}

async function loadDataset() {
  if (datasetLoading || datasetItems !== null) return;
  datasetLoading = true;
  galleryStatus.hidden = false;
  galleryStatus.classList.remove('error');
  galleryStatus.textContent = 'Loading dataset…';
  try {
    const response = await fetch('/api/dataset');
    if (!response.ok) throw new Error('Unable to load the dataset.');
    const data = await response.json();
    if (!Array.isArray(data.items)) throw new Error('Invalid dataset response.');
    datasetItems = data.items;
    renderGallery();
  } catch (error) {
    galleryStatus.classList.add('error');
    galleryStatus.textContent = `${error.message} Return to Search and reopen the gallery to retry.`;
  } finally {
    datasetLoading = false;
  }
}

function navigate() {
  const isDataset = location.hash === '#dataset';
  searchView.hidden = isDataset;
  datasetView.hidden = !isDataset;
  for (const link of document.querySelectorAll('.site-nav a')) {
    if ((link.dataset.view === 'dataset') === isDataset) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  }
  if (isDataset) loadDataset();
}

gallerySplit.addEventListener('change', () => {
  if (datasetItems !== null) renderGallery();
});
window.addEventListener('hashchange', navigate);
navigate();
