/* =====================================================================
   FL Experiment Dashboard — Frontend Logic
   ===================================================================== */

const API = '';
let originalConfig = {};

// ---------------------------------------------------------------------------
// Toast notifications
// ---------------------------------------------------------------------------
function toast(msg, type = 'info') {
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = msg;
  document.getElementById('toast-container').appendChild(el);
  setTimeout(() => {
    el.classList.add('fadeOut');
    setTimeout(() => el.remove(), 300);
  }, 4000);
}

// ---------------------------------------------------------------------------
// Load config from backend
// ---------------------------------------------------------------------------
async function loadConfig() {
  try {
    const res = await fetch(`${API}/api/config`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const cfg = await res.json();
    originalConfig = { ...cfg };
    populateFields(cfg);
    toast('Configuration loaded', 'success');
  } catch (e) {
    toast(`Failed to load config: ${e.message}`, 'error');
  }
}

function populateFields(cfg) {
  document.querySelectorAll('[data-key]').forEach(el => {
    const key = el.dataset.key;
    if (key in cfg) {
      el.value = cfg[key];
      el.classList.remove('changed');
    }
  });
}

// ---------------------------------------------------------------------------
// Track changes
// ---------------------------------------------------------------------------
document.addEventListener('input', (e) => {
  const el = e.target;
  if (!el.dataset || !el.dataset.key) return;
  const key = el.dataset.key;
  if (el.value !== originalConfig[key]) {
    el.classList.add('changed');
  } else {
    el.classList.remove('changed');
  }
});

document.addEventListener('change', (e) => {
  const el = e.target;
  if (!el.dataset || !el.dataset.key) return;
  const key = el.dataset.key;

  // Auto-sync ALPHA ↔ PREP_ALPHA
  if (key === 'ALPHA') {
    const prep = document.getElementById('PREP_ALPHA');
    if (prep) { prep.value = el.value; prep.classList.add('changed'); }
  } else if (key === 'PREP_ALPHA') {
    const alpha = document.getElementById('ALPHA');
    if (alpha) { alpha.value = el.value; alpha.classList.add('changed'); }
  }

  // Auto-sync CUT_LAYER ↔ CLIENT_CUT_LAYER
  if (key === 'CUT_LAYER') {
    const cl = document.getElementById('CLIENT_CUT_LAYER');
    if (cl) { cl.value = el.value; cl.classList.add('changed'); }
  } else if (key === 'CLIENT_CUT_LAYER') {
    const cut = document.getElementById('CUT_LAYER');
    if (cut) { cut.value = el.value; cut.classList.add('changed'); }
  }

  if (el.value !== originalConfig[key]) {
    el.classList.add('changed');
  } else {
    el.classList.remove('changed');
  }
});

// ---------------------------------------------------------------------------
// Collect changed values
// ---------------------------------------------------------------------------
function getChangedConfig() {
  const changes = {};
  document.querySelectorAll('[data-key]').forEach(el => {
    const key = el.dataset.key;
    if (el.value !== (originalConfig[key] || '')) {
      changes[key] = el.value;
    }
  });
  return changes;
}

function getAllConfig() {
  const cfg = {};
  document.querySelectorAll('[data-key]').forEach(el => {
    cfg[el.dataset.key] = el.value;
  });
  return cfg;
}

// ---------------------------------------------------------------------------
// Save config
// ---------------------------------------------------------------------------
async function saveConfig() {
  const btn = document.getElementById('btn-save');
  btn.classList.add('loading');
  btn.disabled = true;
  try {
    const cfg = getAllConfig();
    const res = await fetch(`${API}/api/config`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ config: cfg }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    originalConfig = { ...cfg };
    document.querySelectorAll('.changed').forEach(el => el.classList.remove('changed'));
    toast(`Config saved (${data.updated.length} keys)`, 'success');
  } catch (e) {
    toast(`Save failed: ${e.message}`, 'error');
  } finally {
    btn.classList.remove('loading');
    btn.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Deploy
// ---------------------------------------------------------------------------
async function deploy(target, btnId) {
  const btn = document.getElementById(btnId);
  btn.classList.add('loading');
  btn.disabled = true;
  toast(`Deploying ${target}...`, 'info');
  try {
    // Save config first
    const cfg = getAllConfig();
    await fetch(`${API}/api/config`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ config: cfg }),
    });
    originalConfig = { ...cfg };
    document.querySelectorAll('.changed').forEach(el => el.classList.remove('changed'));

    const res = await fetch(`${API}/api/deploy`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (data.status === 'ok') {
      toast(`✓ ${target} deployed successfully`, 'success');
    } else {
      const errMsg = data.results
        .filter(r => r.returncode !== 0)
        .map(r => r.stderr.trim())
        .join('; ');
      toast(`Deploy warning: ${errMsg || 'partial failure'}`, 'error');
    }
    // Refresh pod status after deploy
    setTimeout(refreshPods, 3000);
  } catch (e) {
    toast(`Deploy failed: ${e.message}`, 'error');
  } finally {
    btn.classList.remove('loading');
    btn.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Pod status
// ---------------------------------------------------------------------------
async function refreshPods() {
  const list = document.getElementById('pod-list');
  list.innerHTML = '<span class="status-hint">Fetching...</span>';
  try {
    const res = await fetch(`${API}/api/pods`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (data.error) {
      list.innerHTML = `<span class="status-hint" style="color:var(--accent-red)">${data.error}</span>`;
      return;
    }
    if (!data.pods.length) {
      list.innerHTML = '<span class="status-hint">No pods found in mlflow namespace</span>';
      return;
    }
    list.innerHTML = data.pods.map(p => {
      const phase = p.phase.toLowerCase();
      const dotClass = ['running', 'succeeded', 'pending', 'failed'].includes(phase) ? phase : 'unknown';
      return `<span class="pod-chip"><span class="pod-dot ${dotClass}"></span>${p.name} <span style="color:var(--text-muted)">${p.ready}</span></span>`;
    }).join('');
  } catch (e) {
    list.innerHTML = `<span class="status-hint" style="color:var(--accent-red)">Error: ${e.message}</span>`;
  }
}

// ---------------------------------------------------------------------------
// Collapsible advanced section
// ---------------------------------------------------------------------------
function initCollapsible() {
  const toggle = document.getElementById('toggle-advanced');
  const body = document.getElementById('advanced-body');
  const arrow = document.getElementById('collapse-arrow');
  toggle.addEventListener('click', () => {
    body.classList.toggle('open');
    arrow.classList.toggle('open');
  });
}

// ---------------------------------------------------------------------------
// Wire up buttons
// ---------------------------------------------------------------------------
function initButtons() {
  document.getElementById('btn-save').addEventListener('click', saveConfig);
  document.getElementById('btn-reload-config').addEventListener('click', loadConfig);
  document.getElementById('btn-refresh-status').addEventListener('click', refreshPods);
  document.getElementById('btn-deploy-prep').addEventListener('click', () => deploy('dataset-prep', 'btn-deploy-prep'));
  document.getElementById('btn-deploy-server').addEventListener('click', () => deploy('server', 'btn-deploy-server'));
  document.getElementById('btn-deploy-clients').addEventListener('click', () => deploy('clients', 'btn-deploy-clients'));
  document.getElementById('btn-deploy-all').addEventListener('click', () => deploy('all', 'btn-deploy-all'));
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------
document.addEventListener('DOMContentLoaded', () => {
  initButtons();
  initCollapsible();
  loadConfig();
});
