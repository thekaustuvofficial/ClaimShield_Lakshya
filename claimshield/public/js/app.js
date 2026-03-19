// ══════════════════════════════════════════════════════════
//  ClaimShield ML — Application Logic
// ══════════════════════════════════════════════════════════

const App = (() => {

  // ── State ────────────────────────────────────────────────
  let activeClaim = null;
  let activeFilter = 'ALL';
  let searchQ = '';
  let radarChart = null;
  let shapRadar = null;
  let analyticsBuilt = false;
  let imageB64 = null;
  let imageMime = 'image/jpeg';
  let ncImageB64 = null;
  let ncImageMime = 'image/jpeg';
  let configLMURL = '';
  let configLMModel = 'ministral-3-3b-instruct-2512';

  // ── Report Renderer ──────────────────────────────────────
  function renderReport(text) {
    const sectionColors = ['#e63946', '#f4a261', '#4cc9f0', '#06d6a0', '#a855f7'];
    let sectionIdx = -1;
    const lines = text.split('\n');

    function bold(s) {
      return s.replace(/\*\*(.+?)\*\*/g, '<strong style="color:var(--text)">$1</strong>');
    }

    let html = `<div style="font-size:10px;color:var(--t3);text-transform:uppercase;letter-spacing:.06em;margin-bottom:12px;display:flex;align-items:center;gap:8px"><span style="width:6px;height:6px;border-radius:50%;background:#a855f7;display:inline-block"></span>📝 LLM Investigation Report</div>`;

    for (let i = 0; i < lines.length; i++) {
      const raw = lines[i];
      const line = raw.trim();

      if (!line || line === '---' || line === '—' || line === '___') {
        html += `<div style="border-top:1px solid var(--border);margin:10px 0"></div>`;
        continue;
      }

      // ## Section headers
      if (line.startsWith('### ') || line.startsWith('## ') || line.startsWith('# ')) {
        sectionIdx = (sectionIdx + 1) % sectionColors.length;
        const col  = sectionColors[sectionIdx];
        const title = bold(line.replace(/^#+\s*/, '').replace(/\*\*/g, ''));
        html += `<div style="display:flex;align-items:center;gap:8px;margin:14px 0 6px"><span style="width:3px;height:18px;border-radius:2px;background:${col};flex-shrink:0"></span><span style="font-size:11px;font-weight:700;color:${col};text-transform:uppercase;letter-spacing:.05em">${title}</span></div>`;
        continue;
      }

      // Numbered section headers like "1. CASE SUMMARY" or "**1. CASE SUMMARY**"
      if (/^\*?\*?(\d+)\.\s+([A-Z\s]+)\*?\*?$/.test(line)) {
        sectionIdx = (sectionIdx + 1) % sectionColors.length;
        const col   = sectionColors[sectionIdx];
        const title = line.replace(/\*\*/g, '').replace(/^\d+\.\s+/, '');
        html += `<div style="display:flex;align-items:center;gap:8px;margin:14px 0 6px"><span style="width:3px;height:18px;border-radius:2px;background:${col};flex-shrink:0"></span><span style="font-size:11px;font-weight:700;color:${col};text-transform:uppercase;letter-spacing:.05em">${bold(title)}</span></div>`;
        continue;
      }

      // Bullet points — - or * 
      if (/^\s*[-*•]\s+/.test(raw)) {
        const content = line.replace(/^[-*•]\s+/, '');
        html += `<div style="display:flex;gap:8px;padding:3px 0;font-size:12px;color:var(--t2);line-height:1.5"><span style="color:var(--t3);flex-shrink:0;margin-top:2px">▸</span><span>${bold(content)}</span></div>`;
        continue;
      }

      // KEY: value metadata lines
      if (/^\*\*[^*]+\*\*:/.test(line) || /^[A-Z][A-Z ]+:/.test(line)) {
        const colonIdx = line.indexOf(':');
        const key  = line.slice(0, colonIdx).replace(/\*\*/g, '');
        const val  = line.slice(colonIdx + 1).trim();
        html += `<div style="display:flex;gap:8px;padding:3px 0;font-size:12px"><span style="color:var(--t3);min-width:120px;flex-shrink:0;font-family:var(--mono);font-size:10px;text-transform:uppercase;padding-top:1px">${key}</span><span style="color:var(--text)">${bold(val)}</span></div>`;
        continue;
      }

      // Regular paragraph
      if (line.length > 0) {
        html += `<p style="font-size:12px;color:var(--t2);line-height:1.6;margin:4px 0">${bold(line)}</p>`;
      }
    }

    return html;
  }

  // ── Helpers ──────────────────────────────────────────────
  const $ = id => document.getElementById(id);
  const riskColor = r => ({ CRITICAL:'#ff4757', HIGH:'#e63946', MEDIUM:'#f4a261', LOW:'#06d6a0' }[r] || '#7480a8');

  function toast(msg, type = 'ok') {
    const t = $('toast');
    if (!t) return;
    t.textContent = (type === 'err' ? '⚠ ' : '✓ ') + msg;
    t.className = 'toast show' + (type === 'err' ? ' err' : '');
    clearTimeout(t._timer);
    t._timer = setTimeout(() => t.classList.remove('show'), 3200);
  }

  function updateConfig() {
    configLMURL = ($('cfg-lm-url')?.value || '').trim();
    configLMModel = ($('cfg-lm-model')?.value || '').trim();
    localStorage.setItem('csm_lm_url', configLMURL);
    localStorage.setItem('csm_lm_model', configLMModel);
    toast('LM Studio settings updated');
  }

  function loadConfig() {
    const savedUrl = localStorage.getItem('csm_lm_url');
    if (savedUrl) {
      configLMURL = savedUrl;
      const el = $('cfg-lm-url');
      if (el) el.value = savedUrl;
    }
    const savedModel = localStorage.getItem('csm_lm_model');
    if (savedModel) {
      configLMModel = savedModel;
      const el = $('cfg-lm-model');
      if (el) el.value = savedModel;
    }
  }

  // ── Navigation ───────────────────────────────────────────
  function nav(viewId) {
    document.querySelectorAll('.view').forEach(v => v.classList.remove('active'));
    document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
    const view = $('view-' + viewId);
    if (view) view.classList.add('active');
    const navItem = document.querySelector(`[data-view="${viewId}"]`);
    if (navItem) navItem.classList.add('active');

    const titles = { dashboard: 'Claims Dashboard', 'new-claim': 'Submit New Claim', analytics: 'Analytics' };
    $('topbar-title').innerHTML = (titles[viewId] || viewId) + `<span id="topbar-sub"></span>`;

    if (viewId === 'analytics' && !analyticsBuilt) {
      analyticsBuilt = true;
      setTimeout(buildAnalytics, 80);
    }
    if (viewId === 'dashboard') updateTopbarSub();
  }

  function updateTopbarSub() {
    const sub = $('topbar-sub');
    if (sub) sub.textContent = ` — ${CLAIMS.length} claims loaded`;
  }

  // ── Claims List ──────────────────────────────────────────
  function renderList() {
    const filtered = CLAIMS.filter(c => {
      if (activeFilter !== 'ALL' && c.risk !== activeFilter) return false;
      if (searchQ) {
        const q = searchQ.toLowerCase();
        return c.claimant_name.toLowerCase().includes(q)
          || String(c.policy_number).includes(q)
          || c.incident_city.toLowerCase().includes(q)
          || c.incident_type.toLowerCase().includes(q);
      }
      return true;
    });

    $('list-count').textContent = `${filtered.length} claims`;

    if (!filtered.length) {
      $('claims-list').innerHTML = '<div style="padding:24px;color:var(--t3);text-align:center;font-size:13px">No claims match filter</div>';
      return;
    }

    $('claims-list').innerHTML = filtered.map(c => {
      const col = riskColor(c.risk);
      const sel = activeClaim?.policy_number === c.policy_number ? ' selected' : '';
      return `
        <div class="claim-item${sel}" id="ci-${c.policy_number}" onclick="App.openClaim(${c.policy_number})">
          <div>
            <div class="ci-name">${c.claimant_name}</div>
            <div class="ci-meta">${c.incident_type} · ${c.incident_city}</div>
            <div class="ci-meta" style="margin-top:2px;color:var(--t3);font-family:var(--mono);font-size:10px">₹${c.total_claim_amount.toLocaleString()}</div>
          </div>
          <div class="ci-right">
            <div class="ci-score" style="color:${col}">${c.ensemble}%</div>
            <div class="ci-risk" style="color:${col}">${c.risk}</div>
          </div>
        </div>`;
    }).join('');
  }

  function setFilter(f) {
    activeFilter = f;
    document.querySelectorAll('.pill').forEach(p => p.classList.toggle('on', p.dataset.f === f));
    renderList();
  }

  // ── Open Claim ───────────────────────────────────────────
  function openClaim(policyNum) {
    const c = CLAIMS.find(x => x.policy_number === policyNum);
    if (!c) return;
    activeClaim = c;

    // Highlight list item
    document.querySelectorAll('.claim-item').forEach(el => el.classList.remove('selected'));
    const li = $(`ci-${policyNum}`);
    if (li) li.classList.add('selected');

    // Show detail
    $('empty-state').style.display = 'none';
    $('claim-detail').classList.add('visible');

    // Header
    $('dh-name').textContent = c.claimant_name;
    $('dh-meta').textContent = `${c.claim_id} · ${c.incident_type} · ${c.incident_city}`;
    $('dh-score').textContent = `${c.ensemble}%`;
    $('dh-score').style.color = riskColor(c.risk);
    $('dh-badge').innerHTML = `<span class="badge badge-${c.risk.toLowerCase()}">${c.risk}</span>`;

    // Reset to overview tab
    switchTab('overview');
    buildOverview(c);
  }

  // ── Tabs ─────────────────────────────────────────────────
  function switchTab(name) {
    document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === name));
    document.querySelectorAll('.tab-pane').forEach(p => p.classList.toggle('active', p.id === `pane-${name}`));

    if (name === 'shap' && activeClaim) setTimeout(() => buildShapRadar(activeClaim), 60);
    if (name === 'behavior' && activeClaim) setTimeout(() => buildBehaviorRadar(activeClaim), 60);
    if (name === 'transactions' && activeClaim) buildTransactions(activeClaim);
    if (name === 'image' && activeClaim) prefillStory(activeClaim);
    if (name === 'report' && activeClaim) resetReport();
  }

  // ── Overview ─────────────────────────────────────────────
  function buildOverview(c) {
    // Gauge
    const arc = Math.PI * 75;
    const fill = (c.ensemble / 100) * arc;
    const ga = $('gauge-arc');
    if (ga) {
      ga.setAttribute('stroke-dasharray', `${fill} ${arc}`);
      ga.style.stroke = riskColor(c.risk);
      $('gauge-val').textContent = `${c.ensemble}%`;
      $('gauge-val').style.fill = riskColor(c.risk);
    }

    // Model bars
    const setBar = (id, score, color) => {
      $(`bar-${id}`).style.width = score + '%';
      $(`val-${id}`).textContent = score + '%';
    };
    setBar('xgb', c.xgb_score);
    setBar('nn', c.nn_score);
    setBar('rf', c.rf_score);

    // Extra cards
    const trust = $('ec-trust');
    trust.textContent = `${c.trust_score}/100`;
    trust.style.color = c.trust_score > 60 ? 'var(--green)' : c.trust_score > 35 ? 'var(--amber)' : 'var(--red)';

    const img = $('ec-img');
    img.textContent = `${c.img_match}%`;
    img.style.color = c.img_match < 40 ? 'var(--red)' : c.img_match < 70 ? 'var(--amber)' : 'var(--green)';

    // Detail rows
    const rows = [
      ['Vehicle', `${c.auto_year} ${c.auto_make} ${c.auto_model}`],
      ['Claim Amount', `₹${c.total_claim_amount.toLocaleString()}`],
      ['Incident Hour', `${c.incident_hour_of_the_day}:00 hrs ${c.is_late_night ? '🌙' : ''}`],
      ['Police Report', c.police_report_available],
      ['Bodily Injuries', c.bodily_injuries],
      ['Customer For', `${c.months_as_customer} months`],
      ['Severity', c.incident_severity],
    ];
    $('ov-details').innerHTML = rows.map(([l, v]) =>
      `<div class="detail-row"><span class="dr-label">${l}</span><span class="dr-val">${v}</span></div>`
    ).join('');

    // Story — use the claim's own unique story field
    $('ov-story').textContent = c.story || 'Incident occurred as described in the claim form.';
  }

  // ── SHAP ─────────────────────────────────────────────────
  function buildShapRows(c) {
    $('shap-rows').innerHTML = c.top3.map((r, i) => {
      const pct = Math.min(100, Math.abs(r.shap) * 22);
      const isPositive = r.shap > 0;
      return `
        <div class="shap-row">
          <div class="shap-num">${i + 1}</div>
          <div class="shap-body">
            <div class="shap-label">${r.label}</div>
            <div class="shap-impact" style="color:${isPositive ? 'var(--red)' : 'var(--green)'}">
              SHAP: ${r.shap > 0 ? '+' : ''}${r.shap} · ${isPositive ? '↑ increases fraud probability' : '↓ reduces fraud probability'}
            </div>
          </div>
          <div class="shap-bar">
            <div class="shap-bar-track">
              <div class="shap-bar-fill" style="width:${pct}%;background:${isPositive ? 'var(--red)' : 'var(--green)'}"></div>
            </div>
          </div>
        </div>`;
    }).join('');
  }

  function buildShapRadar(c) {
    const cv = $('shap-radar');
    if (!cv) return;
    if (shapRadar) { shapRadar.destroy(); shapRadar = null; }
    const pr = c.ensemble;
    const cp = Math.min(100, c.claim_to_premium * 4);
    const dayR = Math.min(100, Math.max(0, 100 - (c.days_to_claim / 3650) * 80));
    const sevS = c.incident_severity === 'Total Loss' ? 90 : c.incident_severity === 'Major Damage' ? 65 : 35;
    const polS = c.police_report_available === 'NO' ? 80 : 10;
    const injS = Math.min(100, c.bodily_injuries * 40);
    shapRadar = new Chart(cv, {
      type: 'radar',
      data: {
        labels: ['Fraud Score', 'Claim Ratio', 'Early Claim', 'Severity', 'No Police', 'Injuries'],
        datasets: [{ data: [pr, cp, dayR, sevS, polS, injS], backgroundColor: 'rgba(230,57,70,0.12)', borderColor: '#e63946', borderWidth: 2, pointBackgroundColor: '#e63946', pointRadius: 3 }]
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { r: { grid: { color: '#1a1d2e' }, ticks: { display: false }, pointLabels: { color: '#7480a8', font: { size: 10, family: 'JetBrains Mono' } }, min: 0, max: 100 } }, plugins: { legend: { display: false } } }
    });
    buildShapRows(c);
  }

  // ── Behavior ─────────────────────────────────────────────
  function buildBehaviorRadar(c) {
    const cv = $('behavior-radar');
    if (!cv) return;
    if (radarChart) { radarChart.destroy(); radarChart = null; }

    const freq = Math.min(100, c.months_as_customer < 6 ? 90 : c.months_as_customer < 24 ? 50 : 20);
    const amount = Math.min(100, c.claim_to_premium * 4);
    const network = Math.min(100, c.ensemble * 0.9);
    const temporal = c.is_late_night ? 80 : 25;
    const history = Math.min(100, c.ensemble * 0.7);
    const image = Math.min(100, 100 - c.img_match);

    radarChart = new Chart(cv, {
      type: 'radar',
      data: {
        labels: ['Frequency', 'Amount', 'Network', 'Temporal', 'History', 'Image'],
        datasets: [{ data: [freq, amount, network, temporal, history, image], backgroundColor: 'rgba(230,57,70,0.12)', borderColor: '#e63946', borderWidth: 2, pointBackgroundColor: '#e63946', pointRadius: 3 }]
      },
      options: { responsive: true, maintainAspectRatio: false, scales: { r: { grid: { color: '#1a1d2e' }, ticks: { display: false }, pointLabels: { color: '#7480a8', font: { size: 10, family: 'JetBrains Mono' } }, min: 0, max: 100 } }, plugins: { legend: { display: false } } }
    });

    const trust = $('trust-big');
    trust.textContent = `${c.trust_score}/100`;
    trust.style.color = c.trust_score > 60 ? 'var(--green)' : c.trust_score > 35 ? 'var(--amber)' : 'var(--red)';

    const txs = TRANSACTIONS.filter(t => t.policy_number === c.policy_number);
    const stats = [
      ['TRANSACTIONS', txs.length],
      ['FLAGGED TXN', txs.filter(t => t.suspicious).length],
      ['CLAIM RATIO', `${c.claim_to_premium}x`],
      ['IMG MATCH', `${c.img_match}%`],
      ['CUSTOMER AGE', `${c.months_as_customer}m`],
      ['LATE NIGHT', c.is_late_night ? 'YES 🌙' : 'NO'],
    ];
    $('behav-stats').innerHTML = stats.map(([l, v]) =>
      `<div class="bs-card"><div class="bs-label">${l}</div><div class="bs-val">${v}</div></div>`
    ).join('');
  }

  // ── Transactions ─────────────────────────────────────────
  function buildTransactions(c) {
    const txs = TRANSACTIONS.filter(t => t.policy_number === c.policy_number);
    if (!txs.length) {
      $('txn-list').innerHTML = '<div style="color:var(--t3);font-size:13px;padding:16px 0">No transactions found for this policy.</div>';
      $('txn-stats').innerHTML = '';
      return;
    }
    const total = txs.reduce((s, t) => s + t.amount, 0);
    const suspicious = txs.filter(t => t.suspicious).length;
    const channels = new Set(txs.map(t => t.channel)).size;

    $('txn-stats').innerHTML = [
      ['Total', txs.length, 'var(--blue)'],
      ['Flagged', suspicious, 'var(--red)'],
      ['Value', `₹${Math.round(total / 1000)}K`, 'var(--amber)'],
      ['Channels', channels, 'var(--green)'],
    ].map(([l, v, col]) => `
      <div class="txn-stat-card">
        <div class="txn-stat-val" style="color:${col}">${v}</div>
        <div class="txn-stat-label">${l}</div>
      </div>`).join('');

    const icons = { 'Premium Payment': '💳', 'Claim Filing': '📋', 'Policy Renewal': '🔄', 'Amendment': '✏️', 'Inquiry': '🔍' };
    $('txn-list').innerHTML = txs.sort((a, b) => a.days_ago - b.days_ago).map(t => `
      <div class="txn-item${t.suspicious ? ' suspicious' : ''}">
        <div class="txn-icon">${icons[t.type] || '📄'}</div>
        <div class="txn-info">
          <div class="txn-type">${t.type}</div>
          <div class="txn-meta">${t.days_ago}d ago · ${t.channel}${t.suspicious ? ' · <span style="color:var(--red)">FLAGGED</span>' : ''}</div>
        </div>
        <div class="txn-amount" style="color:${t.suspicious ? 'var(--red)' : 'var(--text)'}">₹${t.amount.toLocaleString()}</div>
      </div>`).join('');
  }

  // ── Image Verify ─────────────────────────────────────────
  function prefillStory(c) {
    const el = $('story-input');
    if (el && !el.value) {
      el.value = c.story || '';
    }
  }

  function handleImage(input) {
    const file = input.files[0];
    if (!file) return;
    imageMime = file.type || 'image/jpeg';
    const reader = new FileReader();
    reader.onload = e => {
      imageB64 = e.target.result.split(',')[1];
      const prev = $('img-preview');
      prev.src = e.target.result;
      prev.style.display = 'block';
      toast('Image loaded. Ready to analyze.');
    };
    reader.readAsDataURL(file);
  }

  async function verifyImage() {
    if (!activeClaim) { toast('Select a claim first', 'err'); return; }
    const story = $('story-input').value.trim();
    if (!story) { toast('Please enter the claimant\'s story', 'err'); return; }

    const loading    = $('img-loading');
    const resultCard = $('img-result-card');
    loading.style.display   = 'flex';
    resultCard.style.display = 'none';

    try {
      const body = { story, claim: activeClaim };
      // Include image if uploaded — otherwise LM Studio does text-only analysis
      if (imageB64) { body.imageBase64 = imageB64; body.mimeType = imageMime; }

      const res = await fetch('/api/gemini/verify-image', {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify({ ...body, lm_studio_url: configLMURL, lm_model_id: configLMModel })
      });

      const data = await res.json();
      if (!res.ok || data.error) throw new Error(data.error || `Server error ${res.status}`);
      renderImageResult(data);
      toast('Verification Complete ✓');
    } catch (err) {
      toast('Verification failed: ' + err.message, 'err');
      console.error('[verifyImage] error:', err);
    } finally {
      loading.style.display = 'none';
    }
  }

  function renderImageResult(data) {
    const matchScore = data.match_score ?? 0;
    const col = matchScore < 40 ? 'var(--red)' : matchScore < 70 ? 'var(--amber)' : 'var(--green)';
    
    $('match-fill').style.width = matchScore + '%';
    $('match-fill').style.background = col;
    $('match-val').textContent = matchScore + '%';
    $('match-val').style.color = col;

    const flagColors = { HIGH: 'var(--red)', MEDIUM: 'var(--amber)', LOW: 'var(--green)', CRITICAL: 'var(--red)' };
    $('img-flags').innerHTML = (data.flags || []).map(f => `
      <div class="flag-item">
        <div class="flag-dot" style="background:${flagColors[f.severity] || 'var(--t2)'}"></div>
        <div><strong style="color:var(--text)">${f.type}</strong> — ${f.detail}</div>
      </div>`).join('');

    $('img-verdict').textContent = data.verdict || '';
    $('img-verdict').style.color = 'var(--text)';
    $('img-result-card').style.display = 'block';
  }

  // ── Report ───────────────────────────────────────────────
  function resetReport() {
    $('report-box').innerHTML = '<span class="report-placeholder">Click Generate Report to produce the AI investigation summary.</span>';
    $('report-box').classList.add('report-placeholder');
  }

  async function generateReport() {
    const c = activeClaim;
    if (!c) { toast('Select a claim first', 'err'); return; }

    $('report-box').classList.remove('report-placeholder');
    $('report-box').innerHTML = '<span id="report-text"></span><span class="typing-cursor"></span>';

    try {
      const res = await fetch('/api/gemini/report', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ claim: c, lm_studio_url: configLMURL, lm_model_id: configLMModel })
      });
      const data = await res.json();
      if (data.error) throw new Error(data.error);
      // Render beautifully if report is a string with markdown
      $('report-box').classList.remove('report-placeholder');
      $('report-box').innerHTML = renderReport(data.report);
      toast('Investigation report generated ✓');
    } catch (err) {
      toast('Report failed: ' + err.message, 'err');
    }
  }

  function typeText(el, text) {
    // Instant beautiful render
    el.innerHTML = renderReport(text);
  }

  function copyReport() {
    const text = $('report-box').innerText;
    navigator.clipboard.writeText(text).then(() => toast('Report copied to clipboard'));
  }

  function printReport() {
    window.print();
  }

  // ── New Claim ────────────────────────────────────────────
  function handleNewClaimImage(input) {
    const file = input.files[0];
    if (!file) return;
    ncImageMime = file.type || 'image/jpeg';
    const reader = new FileReader();
    reader.onload = e => {
      ncImageB64 = e.target.result.split(',')[1];
      const prev = $('nc-img-preview');
      prev.src = e.target.result;
      prev.style.display = 'block';
      // Make upload zone compact when image is loaded
      const zone = $('nc-upload-zone');
      if (zone) zone.style.paddingBottom = '10px';
      toast('Image loaded — will be analyzed on submit.');
    };
    reader.readAsDataURL(file);
  }

  async function submitClaim() {
    const name       = $('nc-name').value.trim();
    const policy     = $('nc-policy').value.trim();
    const amountStr  = $('nc-amount').value;
    const hourStr    = $('nc-hour').value;
    const priorStr   = $('nc-prior').value;
    const monthsStr  = $('nc-months').value;
    const police     = $('nc-police').value;
    const severity   = $('nc-severity').value;
    const incident   = $('nc-incident').value;
    const injuriesStr = $('nc-injuries').value;
    const story      = $('nc-story').value.trim();

    if (!name || !policy || !amountStr || !hourStr || !priorStr || !monthsStr || !police || !severity || !incident || !injuriesStr || !story || !ncImageB64) {
      toast('Please fill in all fields (including description and photo) to analyze claim.', 'err');
      return;
    }

    const amount   = parseFloat(amountStr) || 0;
    const hour     = parseInt(hourStr) || 12;
    const prior    = parseInt(priorStr) || 0;
    const months   = parseInt(monthsStr) || 12;
    const injuries = parseInt(injuriesStr) || 0;

    $('nc-loading').style.display = 'flex';
    $('nc-result').style.display  = 'none';
    $('nc-ai-section').style.display = 'none';

    // ── Call the real ML pipeline ───────────────────────────────────────────
    let mlResult = null;
    try {
      const claim_data = {
        incident_type:              incident,
        incident_severity:          severity,
        police_report_available:    police,
        incident_hour_of_the_day:   hour,
        bodily_injuries:            injuries,
        total_claim_amount:         amount,
        months_as_customer:         months,
        claim_to_balance_ratio:     Math.round((amount / 30000) * 10) / 10,
        spend_spike_ratio:          prior >= 3 ? 8.5 : prior >= 1 ? 4.0 : 1.0,
        multi_device_flag:          0,
        multi_location_flag:        0,
        high_login_flag:            0,
        auto_year:                  new Date().getFullYear(),
        story,
      };

      const body = { claim_id: `CLM-${Date.now()}`, claim_data, story };
      if (ncImageB64) { body.imageBase64 = ncImageB64; body.mimeType = ncImageMime; }

      const res = await fetch('/api/claims/evaluate', {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body:    JSON.stringify({ ...body, lm_studio_url: configLMURL })
      });
      mlResult = await res.json();
    } catch (err) {
      toast('ML Engine call failed: ' + err.message, 'err');
    } finally {
      $('nc-loading').style.display = 'none';
    }

    if (!mlResult) return;

    // ── Parse ML response ───────────────────────────────────────────────────
    const isAIFraud   = mlResult.image_gate?.triggered && mlResult.image_gate?.image_fraud;
    const score       = mlResult.risk?.risk_score_pct ?? 0;
    const riskStr     = mlResult.risk?.risk_level ?? (score >= 65 ? 'HIGH' : score >= 35 ? 'MEDIUM' : 'LOW');
    const risk        = (riskStr === 'LOW' ? 'LOW' : riskStr === 'MEDIUM' ? 'MEDIUM' : riskStr === 'HIGH' ? 'HIGH' : 'CRITICAL');
    const col         = riskColor(risk);
    const stageScores = mlResult.risk?.stage_scores || {};

    // ── Display result card ─────────────────────────────────────────────────
    const result = $('nc-result');
    result.style.display = 'block';
    $('nc-score').textContent = score + '%';
    $('nc-score').style.color = col;
    $('nc-risk-label').innerHTML = `<span class="badge badge-${risk.toLowerCase()}">${risk}</span>`;

    const analysisStatus = isAIFraud
      ? '<span style="color:var(--red);font-weight:700">🚨 REJECTED BY AI GUARD</span>'
      : `<span style="color:var(--green)">✅ PASSED — ${mlResult.decision?.status || 'SCORED'}</span>`;

    const rows = [
      ['Claimant',          name],
      ['Amount',            `₹${amount.toLocaleString()}`],
      ['Incident',          incident],
      ['Severity',          severity],
      ['Police Report',     police],
      ['Hour',              `${hour}:00 hrs`],
      ['Prior Claims',      prior],
      ['Months Customer',   months],
      ['Bodily Injuries',   injuries],
      ['ML Stage: Consistency',  `${Math.round((stageScores.consistency_score  || 0) * 100)}%`],
      ['ML Stage: Behavioral',   `${Math.round((stageScores.behavior_risk_score || 0) * 100)}%`],
      ['ML Stage: Claim',        `${Math.round((stageScores.claim_risk_score    || 0) * 100)}%`],
      ['Analysis Status',   analysisStatus],
    ];

    $('nc-rows').innerHTML = rows.map(([l, v]) =>
      `<div class="result-row"><span class="rr-label">${l}</span><span class="rr-val">${v}</span></div>`
    ).join('');

    // ── SHAP Factors section ────────────────────────────────────────────────
    const allFactors = [
      ...(mlResult.top_factors?.behavioral || []),
      ...(mlResult.top_factors?.claim      || []),
    ].slice(0, 5);

    // Pull flags from LLM Call 1 (verify) and SHAP from ML engine
    const llmFlags  = mlResult.llm_verify?.flags || [];
    const shapItems = isAIFraud ? [] : allFactors.slice(0, 5);

    if (llmFlags.length || shapItems.length || isAIFraud) {
      const flagColors = { HIGH: 'var(--red)', MEDIUM: 'var(--amber)', LOW: 'var(--green)', CRITICAL: 'var(--red)' };
      const verifyFlags = isAIFraud
        ? `<div class="flag-item"><div class="flag-dot" style="background:var(--red)"></div><div><strong style="color:var(--text)">AI-Generated Image Detected</strong> — Claim automatically rejected.</div></div>`
        : llmFlags.map(f => `<div class="flag-item"><div class="flag-dot" style="background:${flagColors[f.severity] || 'var(--t2)'}"></div><div><strong style="color:var(--text)">${f.type}</strong> — ${f.detail}</div></div>`).join('');

      const shapHtml = shapItems.map(f => {
        const dir = f.direction || 'increases_fraud';
        const col = dir === 'increases_fraud' ? 'var(--red)' : 'var(--green)';
        const arrow = dir === 'increases_fraud' ? '↑' : '↓';
        return `<div class="flag-item"><div class="flag-dot" style="background:${col}"></div><div><strong style="color:var(--text)">${(f.feature||'').replace(/_/g,' ')}</strong> — ${arrow} ${Math.abs(f.shap_value||0).toFixed(3)} SHAP</div></div>`;
      }).join('');

      const aiTitle = document.querySelector('#nc-ai-section .section-label');
      if (aiTitle) aiTitle.innerHTML = isAIFraud ? '🚨 LOCAL AI FRAUD GUARD — REJECT' : '🤖 LLM CALL 1 · IMAGE+STORY AUDIT';

      const matchScore = isAIFraud ? 0 : (mlResult.image_gate?.match_score ?? 50);
      const matchCol   = matchScore < 40 ? 'var(--red)' : matchScore < 70 ? 'var(--amber)' : 'var(--green)';
      $('nc-match-fill').style.width = matchScore + '%';
      $('nc-match-fill').style.background = matchCol;
      $('nc-match-val').textContent = matchScore + '%';
      $('nc-match-val').style.color = matchCol;

      $('nc-ai-flags').innerHTML = verifyFlags + (shapHtml ? `<div style="margin-top:10px;font-size:10px;color:var(--t3);text-transform:uppercase;letter-spacing:.05em">ML SHAP Drivers</div>${shapHtml}` : '');

      // LLM Call 2 full report — render as beautiful HTML
      const fullReport = mlResult.report?.full_report || mlResult.report?.summary || '';
      if (fullReport) {
        $('nc-ai-verdict').style.cssText = 'margin-top:16px;border-top:1px solid var(--border);padding-top:14px';
        $('nc-ai-verdict').innerHTML = renderReport(fullReport);
      }

      $('nc-ai-section').style.display = 'block';
    }

    // ── Add to CLAIMS dashboard ─────────────────────────────────────────────
    const claimRatioVal  = Math.round((amount / 30000) * 10) / 10;
    const trustVal       = isAIFraud ? 0 : Math.max(5, 100 - score);
    const newPolicyNum   = (Date.now() % 900000) + 100000;
    const newClaimId     = 'CLM-N' + String(newPolicyNum).slice(-4);
    const imgMatchScore  = isAIFraud ? 0 : Math.round((1 - (mlResult.risk?.fraud_probability || 0)) * 100);

    // Convert SHAP data to display format for detail panel
    const top3 = isAIFraud
      ? [{ label: 'CRITICAL: AI-Generated Evidence Detected', shap: 1.0 }]
      : allFactors.slice(0, 3).map(f => ({
          label: f.feature?.replace(/_/g, ' ') || 'Unknown factor',
          shap:  f.shap_value || 0,
        }));

    if (!top3.length) top3.push({ label: 'Standard claim — no major flags', shap: 0.05 });

    const xgbScore = Math.round((stageScores.claim_risk_score       || 0) * 100);
    const nnScore  = Math.round((stageScores.behavior_risk_score     || 0) * 100);
    const rfScore  = Math.round((stageScores.consistency_score       || 0) * 100);

    CLAIMS.unshift({
      policy_number:          newPolicyNum,
      claim_id:               newClaimId,
      claimant_name:          name,
      insured_occupation:     'other',
      incident_type:          incident,
      incident_city:          'Manual Entry',
      incident_state:         '—',
      incident_severity:      severity,
      auto_make: '', auto_model: 'Manual Claim', auto_year: new Date().getFullYear(),
      total_claim_amount:     amount,
      months_as_customer:     months,
      days_to_claim:          0,
      incident_hour_of_the_day: hour,
      is_late_night:          hour <= 5 || hour >= 22,
      police_report_available: police,
      bodily_injuries:        injuries,
      claim_to_premium:       claimRatioVal,
      ensemble:               score,
      xgb_score:              xgbScore || Math.min(99, score + 2),
      nn_score:               nnScore  || Math.max(1,  score - 2),
      rf_score:               rfScore  || Math.min(99, score + 1),
      risk,
      trust_score:            trustVal,
      img_match:              imgMatchScore,
      top3,
      story,
      llm_report:             mlResult.report?.full_report || '',
      _isManual: true,
    });

    renderList();
    updateTopbarSub();
    result.scrollIntoView({ behavior: 'smooth' });
    toast(`${risk} risk · ${score}% · ML Engine scored ✓`);
  }

  // ── Analytics ────────────────────────────────────────────
  function buildAnalytics() {
    const CHART_OPTS = {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: '#7480a8', font: { size: 11, family: 'JetBrains Mono' }, boxWidth: 12 } } },
      scales: {
        x: { grid: { color: '#1a1d2e' }, ticks: { color: '#7480a8', font: { size: 10 } } },
        y: { grid: { color: '#1a1d2e' }, ticks: { color: '#7480a8', font: { size: 10 } } }
      }
    };

    // Distribution doughnut
    const counts = { CRITICAL: 0, HIGH: 0, MEDIUM: 0, LOW: 0 };
    CLAIMS.forEach(c => counts[c.risk]++);
    new Chart($('chart-dist'), {
      type: 'doughnut',
      data: {
        labels: ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW'],
        datasets: [{ data: [counts.CRITICAL, counts.HIGH, counts.MEDIUM, counts.LOW], backgroundColor: ['#ff475730', '#e6394620', '#f4a26120', '#06d6a015'], borderColor: ['#ff4757', '#e63946', '#f4a261', '#06d6a0'], borderWidth: 2 }]
      },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { labels: { color: '#7480a8', font: { size: 11, family: 'JetBrains Mono' }, boxWidth: 12 } } } }
    });

    // Score distribution bar
    const buckets = Array(10).fill(0);
    CLAIMS.forEach(c => { const b = Math.min(9, Math.floor(c.ensemble / 10)); buckets[b]++; });
    new Chart($('chart-scores'), {
      type: 'bar',
      data: {
        labels: ['0-10', '10-20', '20-30', '30-40', '40-50', '50-60', '60-70', '70-80', '80-90', '90-100'],
        datasets: [{ label: 'Claims', data: buckets, backgroundColor: '#e6394630', borderColor: '#e63946', borderWidth: 1, borderRadius: 4 }]
      },
      options: CHART_OPTS
    });

    // Incident type
    const types = {};
    CLAIMS.forEach(c => { types[c.incident_type] = (types[c.incident_type] || 0) + 1; });
    new Chart($('chart-types'), {
      type: 'bar',
      data: {
        labels: Object.keys(types),
        datasets: [{ label: 'Claims', data: Object.values(types), backgroundColor: '#4cc9f030', borderColor: '#4cc9f0', borderWidth: 1, borderRadius: 4 }]
      },
      options: { ...CHART_OPTS, indexAxis: 'y' }
    });

    // Claims by hour
    const hours = Array(24).fill(0);
    CLAIMS.forEach(c => hours[c.incident_hour_of_the_day]++);
    new Chart($('chart-hours'), {
      type: 'line',
      data: {
        labels: hours.map((_, i) => `${i}:00`),
        datasets: [{ label: 'Claims', data: hours, borderColor: '#a855f7', backgroundColor: 'rgba(168,85,247,0.08)', borderWidth: 2, pointRadius: 3, pointBackgroundColor: '#a855f7', tension: 0.4, fill: true }]
      },
      options: CHART_OPTS
    });
  }

  // ── Init ─────────────────────────────────────────────────
  function init() {
    // Nav items
    document.querySelectorAll('.nav-item').forEach(item => {
      item.addEventListener('click', () => nav(item.dataset.view));
    });

    // Tabs
    document.querySelectorAll('.tab').forEach(tab => {
      tab.addEventListener('click', () => switchTab(tab.dataset.tab));
    });

    // Filter pills
    document.querySelectorAll('.pill').forEach(pill => {
      pill.addEventListener('click', () => setFilter(pill.dataset.f));
    });

    // List search
    $('list-search').addEventListener('input', e => {
      searchQ = e.target.value;
      renderList();
    });

    // Global search
    $('global-search').addEventListener('input', e => {
      searchQ = e.target.value;
      renderList();
    });

    // Initial render
    renderList();
    updateTopbarSub();
    loadConfig();

    // Auto-open first claim
    setTimeout(() => {
      if (CLAIMS.length) openClaim(CLAIMS[0].policy_number);
    }, 150);
  }

  // Public API
  return { nav, openClaim, setFilter, verifyImage, handleImage, handleNewClaimImage, generateReport, submitClaim, copyReport, printReport, updateConfig, init };

})();

// Boot
document.addEventListener('DOMContentLoaded', App.init);
