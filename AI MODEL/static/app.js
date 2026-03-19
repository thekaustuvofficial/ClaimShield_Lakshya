const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const results = document.getElementById('results');

function createCard(file) {
  const card = document.createElement('article');
  card.className = 'card';

  const img = document.createElement('img');
  img.alt = file.name;
  img.src = URL.createObjectURL(file);

  const body = document.createElement('div');
  body.className = 'card-body';

  const fileName = document.createElement('div');
  fileName.className = 'file-name';
  fileName.textContent = file.name;

  const status = document.createElement('div');
  status.className = 'status loading';
  status.textContent = 'Analyzing...';

  const conf = document.createElement('div');
  conf.className = 'conf';

  body.append(fileName, status, conf);
  card.append(img, body);
  results.prepend(card);

  return { status, conf };
}

async function uploadFile(file) {
  const ui = createCard(file);
  const formData = new FormData();
  formData.append('image', file);

  try {
    const res = await fetch('/predict', { method: 'POST', body: formData });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || 'Request failed');
    }

    const label = data.classification;
    const normalized = String(label || '').toLowerCase();
    const confidencePct = (Number(data.confidence) * 100).toFixed(2);

    ui.status.className = `status ${normalized === 'fake' ? 'fake' : 'real'}`;
    ui.status.textContent = `Result: ${String(label || '').toUpperCase()}`;
    ui.conf.textContent = `Confidence: ${confidencePct}%`;
  } catch (err) {
    ui.status.className = 'status error';
    ui.status.textContent = 'Error';
    ui.conf.textContent = err.message;
  }
}

function handleFiles(fileList) {
  Array.from(fileList || [])
    .filter((f) => f.type.startsWith('image/'))
    .forEach(uploadFile);
}

['dragenter', 'dragover'].forEach((eventName) => {
  dropzone.addEventListener(eventName, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.add('active');
  });
});

['dragleave', 'drop'].forEach((eventName) => {
  dropzone.addEventListener(eventName, (e) => {
    e.preventDefault();
    e.stopPropagation();
    dropzone.classList.remove('active');
  });
});

dropzone.addEventListener('drop', (e) => handleFiles(e.dataTransfer.files));
dropzone.addEventListener('click', () => fileInput.click());

dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener('change', (e) => {
  handleFiles(e.target.files);
  fileInput.value = '';
});
