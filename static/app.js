/* ReelSense — Frontend Controller */
(() => {
  const HISTORY_KEY = "reelsense_history_v1";
  const THEME_KEY = "reelsense_theme";
  const MAX_HISTORY = 30;
  const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 50;

  let maxLen = 200;
  let modelLoaded = false;
  let sampleReviews = [];
  let lastBatchResults = [];

  const $ = (id) => document.getElementById(id);

  // Theme setup
  function initTheme() {
    const saved = localStorage.getItem(THEME_KEY) || "dark";
    applyTheme(saved);
    $("theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      applyTheme(next);
      localStorage.setItem(THEME_KEY, next);
    });
  }

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    const isDark = theme === "dark";
    $("icon-sun").classList.toggle("hidden", !isDark);
    $("icon-moon").classList.toggle("hidden", isDark);
  }

  // Tabs
  function initTabs() {
    const tabs = document.querySelectorAll(".tab");
    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        const target = tab.dataset.tab;
        tabs.forEach((t) => {
          const active = t === tab;
          t.classList.toggle("active", active);
          t.setAttribute("aria-selected", String(active));
        });
        document.querySelectorAll(".tab-panel").forEach((panel) => {
          panel.classList.toggle("active", panel.id === `panel-${target}`);
        });
      });
    });
  }

  function switchToTab(name) {
    const btn = document.querySelector(`.tab[data-tab="${name}"]`);
    if (btn) btn.click();
  }

  // Input telemetry
  function countWords(text) {
    const cleaned = text.trim();
    if (!cleaned) return 0;
    return cleaned.split(/\s+/).length;
  }

  function updateInputCounts() {
    const text = $("review-input").value;
    const words = countWords(text);
    const pct = Math.min(100, (words / maxLen) * 100);
    const bar = $("input-token-bar");
    bar.style.width = `${pct}%`;
    bar.classList.toggle("over-limit", words > maxLen);
    $("input-counts").textContent = `${words} word${words === 1 ? "" : "s"} · ${Math.min(words, maxLen)} / ${maxLen} window`;
  }

  // Status & model info
  async function loadModelInfo() {
    const pill = $("status-pill");
    const statusText = $("status-text");

    try {
      const res = await fetch("/api/model-info");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      maxLen = data.preprocessing?.max_len || 200;
      $("metric-maxlen").textContent = String(maxLen);
      $("metric-vocab").textContent = (data.preprocessing?.max_words || 5000).toLocaleString();

      const totalEntries = data.preprocessing?.vocab_entries || 0;
      $("metric-vocab-total").textContent = totalEntries
        ? `of ${totalEntries.toLocaleString()} indexed`
        : "Tokenizer unavailable";

      if (data.training_metrics?.val_accuracy) {
        $("metric-acc").textContent = `${(data.training_metrics.val_accuracy * 100).toFixed(2)}%`;
      }
      if (data.architecture?.total_params) {
        $("metric-params").textContent = `${data.architecture.total_params.toLocaleString()} parameters`;
      }

      sampleReviews = Array.isArray(data.samples) ? data.samples : [];
      renderSampleChips();

      modelLoaded = Boolean(data.runtime?.model_loaded);
      pill.classList.remove("status-loading", "status-ready", "status-warn", "status-err");

      if (modelLoaded) {
        const engineLabel = data.runtime.engine === "tensorflow" ? "TensorFlow" : "NumPy";
        pill.classList.add("status-ready");
        statusText.textContent = `Model Ready · ${engineLabel}`;
        $("model-banner").classList.add("hidden");
      } else {
        pill.classList.add("status-warn");
        statusText.textContent = data.runtime?.tokenizer_loaded
          ? "Tokenizer Ready · Model Missing"
          : "Setup Needed";
        $("model-banner").classList.remove("hidden");
        if (data.runtime?.error) {
          $("model-banner-detail").textContent = data.runtime.error;
        }
      }
      updateInputCounts();
    } catch (err) {
      pill.classList.remove("status-loading", "status-ready", "status-warn");
      pill.classList.add("status-err");
      statusText.textContent = "Backend Offline";
      console.error("Failed to fetch model info:", err);
    }
  }

  function renderSampleChips() {
    const container = $("sample-chips");
    container.innerHTML = "";
    sampleReviews.forEach((sample) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-chip";
      btn.textContent = sample.title;
      btn.title = sample.source || "";
      btn.addEventListener("click", () => {
        $("review-input").value = sample.text;
        updateInputCounts();
        hideError("single-error");
        if (modelLoaded) {
          runPredict();
        } else {
          runTokenize();
        }
      });
      container.appendChild(btn);
    });
  }

  // Helpers
  function setButtonLoading(btnId, loading) {
    const btn = $(btnId);
    btn.disabled = loading;
    const spinner = btn.querySelector(".btn-spinner");
    if (spinner) spinner.classList.toggle("hidden", !loading);
  }

  function showError(id, message) {
    const el = $(id);
    el.textContent = message;
    el.classList.remove("hidden");
  }

  function hideError(id) {
    const el = $(id);
    el.textContent = "";
    el.classList.add("hidden");
  }

  function renderVerdict(data) {
    $("verdict-empty").classList.add("hidden");
    $("verdict-result").classList.remove("hidden");

    const isPositive = data.label === "Positive";
    const badge = $("verdict-badge");
    badge.textContent = data.label;
    badge.classList.remove("verdict-positive", "verdict-negative");
    badge.classList.add(isPositive ? "verdict-positive" : "verdict-negative");

    $("verdict-tier").textContent = data.confidence_tier;
    $("verdict-raw").textContent = Number(data.score).toFixed(4);
    $("verdict-meta").textContent = `${data.latency_ms} ms · ${data.engine}`;

    const arc = $("gauge-arc");
    const confRatio = Math.max(0, Math.min(1, data.confidence));
    arc.style.stroke = isPositive ? "var(--pos)" : "var(--neg)";
    arc.style.strokeDashoffset = String(GAUGE_CIRCUMFERENCE * (1 - confRatio));
    $("gauge-pct").textContent = `${data.confidence_pct}%`;

    $("prob-pos-pct").textContent = `${data.positive_pct}%`;
    $("prob-neg-pct").textContent = `${data.negative_pct}%`;
    $("prob-neg-bar").style.width = `${data.negative_pct}%`;
    $("prob-pos-bar").style.width = `${data.positive_pct}%`;
  }

  function renderTokenization(tok) {
    $("token-empty").classList.add("hidden");
    $("token-content").classList.remove("hidden");

    $("stat-kept").textContent = String(tok.kept_count);
    $("stat-vocab").textContent = String(tok.in_vocab_count);
    $("stat-oov").textContent = String(tok.oov_count);
    $("stat-cov").textContent = `${tok.coverage_pct}%`;
    $("token-stats").textContent = `${tok.kept_count} / ${tok.max_len} window`;

    const truncPill = $("stat-trunc-pill");
    if (tok.truncated_count > 0) {
      $("stat-trunc").textContent = String(tok.truncated_count);
      truncPill.classList.remove("hidden");
    } else {
      truncPill.classList.add("hidden");
    }

    const stream = $("token-stream");
    stream.innerHTML = "";
    const frag = document.createDocumentFragment();
    (tok.tokens || []).forEach((item) => {
      const span = document.createElement("span");
      span.className = `tok ${item.status === "vocab" ? "tok-vocab" : "tok-oov"}`;
      span.title =
        item.status === "vocab"
          ? `Position ${item.position + 1} · Token ID ${item.token_id}`
          : `Position ${item.position + 1} · Mapped to <OOV> (ID ${item.token_id})`;

      const wordNode = document.createTextNode(item.word);
      const idEl = document.createElement("span");
      idEl.className = "tok-id";
      idEl.textContent = `#${item.token_id}`;

      span.appendChild(wordNode);
      span.appendChild(idEl);
      frag.appendChild(span);
    });
    stream.appendChild(frag);
  }

  // API actions
  async function runPredict() {
    const text = $("review-input").value.trim();
    if (!text) {
      showError("single-error", "Please enter a movie review first.");
      return;
    }

    hideError("single-error");
    setButtonLoading("predict-btn", true);

    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const body = await res.json();
      if (!res.ok) {
        if (res.status === 503) {
          // Still show live tokenization so user sees real feedback
          await runTokenize({ silentError: true });
        }
        throw new Error(body.detail || `Request failed (${res.status})`);
      }

      renderVerdict(body);
      renderTokenization(body.tokenization);
      saveToHistory(body);
    } catch (err) {
      showError("single-error", err.message || "Prediction failed.");
    } finally {
      setButtonLoading("predict-btn", false);
    }
  }

  async function runTokenize({ silentError = false } = {}) {
    const text = $("review-input").value.trim();
    if (!text) {
      if (!silentError) showError("single-error", "Please enter a movie review to inspect tokens.");
      return;
    }
    if (!silentError) hideError("single-error");
    $("tokenize-btn").disabled = true;

    try {
      const res = await fetch("/api/tokenize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || `Tokenization failed (${res.status})`);
      renderTokenization(body);
    } catch (err) {
      if (!silentError) showError("single-error", err.message);
    } finally {
      $("tokenize-btn").disabled = false;
    }
  }

  async function runBatch() {
    const lines = $("batch-input")
      .value.split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);

    if (!lines.length) {
      showError("batch-error", "Enter at least one review (one per line).");
      return;
    }
    if (lines.length > 50) {
      showError("batch-error", "Please limit batch runs to 50 reviews at a time.");
      return;
    }

    hideError("batch-error");
    setButtonLoading("batch-run-btn", true);

    try {
      const res = await fetch("/api/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reviews: lines }),
      });
      const body = await res.json();
      if (!res.ok) throw new Error(body.detail || `Batch failed (${res.status})`);

      lastBatchResults = body.results || [];
      renderBatch(body);
    } catch (err) {
      showError("batch-error", err.message || "Batch analysis failed.");
    } finally {
      setButtonLoading("batch-run-btn", false);
    }
  }

  function renderBatch(data) {
    const { summary, results } = data;
    $("batch-results-wrap").classList.remove("hidden");
    $("batch-export-btn").classList.remove("hidden");

    $("batch-total").textContent = String(summary.total);
    $("batch-pos").textContent = String(summary.positive);
    $("batch-neg").textContent = String(summary.negative);
    $("batch-avg").textContent = Number(summary.avg_score).toFixed(3);
    $("batch-lat").textContent = `${summary.latency_ms} ms`;

    const posShare = summary.total ? (summary.positive / summary.total) * 100 : 0;
    $("batch-pos-bar").style.width = `${posShare}%`;
    $("batch-neg-bar").style.width = `${100 - posShare}%`;

    const tbody = $("batch-tbody");
    tbody.innerHTML = "";
    const frag = document.createDocumentFragment();

    results.forEach((row) => {
      const tr = document.createElement("tr");
      const isPos = row.label === "Positive";

      const tdIdx = document.createElement("td");
      tdIdx.className = "mono-sm";
      tdIdx.textContent = String(row.index);

      const tdText = document.createElement("td");
      tdText.className = "review-cell";
      tdText.textContent = row.text;

      const tdVerdict = document.createElement("td");
      const badge = document.createElement("span");
      badge.className = `mini-badge ${isPos ? "verdict-positive" : "verdict-negative"}`;
      badge.textContent = row.label;
      tdVerdict.appendChild(badge);

      const tdScore = document.createElement("td");
      tdScore.className = "mono";
      tdScore.textContent = `${Number(row.score).toFixed(4)}`;

      const tdTok = document.createElement("td");
      tdTok.className = "mono-sm";
      tdTok.textContent = `${row.token_count} (${row.oov_count} OOV)`;

      tr.append(tdIdx, tdText, tdVerdict, tdScore, tdTok);
      frag.appendChild(tr);
    });
    tbody.appendChild(frag);
  }

  function exportBatchCsv() {
    if (!lastBatchResults.length) return;
    const esc = (v) => `"${String(v).replace(/"/g, '""')}"`;
    const header = ["index", "label", "score", "confidence", "confidence_tier", "token_count", "oov_count", "review"];
    const rows = lastBatchResults.map((r) =>
      [r.index, r.label, r.score, r.confidence, r.confidence_tier, r.token_count, r.oov_count, r.text]
        .map(esc)
        .join(",")
    );
    const csv = [header.join(","), ...rows].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "reelsense-batch-predictions.csv";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // History
  function readHistory() {
    try {
      const raw = localStorage.getItem(HISTORY_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  function saveToHistory(entry) {
    const list = readHistory();
    list.unshift({
      text: entry.text,
      label: entry.label,
      score: entry.score,
      confidence_pct: entry.confidence_pct,
      ts: Date.now(),
    });
    const trimmed = list.slice(0, MAX_HISTORY);
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(trimmed));
    } catch {
      // ignore storage quota errors
    }
    renderHistory();
  }

  function renderHistory() {
    const list = readHistory();
    $("history-count").textContent = String(list.length);
    const empty = $("history-empty");
    const container = $("history-list");
    container.innerHTML = "";

    if (!list.length) {
      empty.classList.remove("hidden");
      return;
    }
    empty.classList.add("hidden");

    const frag = document.createDocumentFragment();
    list.forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "history-item";

      const textSpan = document.createElement("span");
      textSpan.className = "history-text";
      textSpan.textContent = item.text;

      const right = document.createElement("span");
      right.className = "history-right";

      const scoreSpan = document.createElement("span");
      scoreSpan.className = "mono-sm";
      scoreSpan.textContent = Number(item.score).toFixed(3);

      const badge = document.createElement("span");
      badge.className = `mini-badge ${item.label === "Positive" ? "verdict-positive" : "verdict-negative"}`;
      badge.textContent = item.label;

      right.append(scoreSpan, badge);
      btn.append(textSpan, right);

      btn.addEventListener("click", () => {
        $("review-input").value = item.text;
        updateInputCounts();
        switchToTab("single");
        if (modelLoaded) runPredict();
        else runTokenize();
      });
      frag.appendChild(btn);
    });
    container.appendChild(frag);
  }

  // Event bindings
  function bindEvents() {
    $("review-input").addEventListener("input", updateInputCounts);
    $("review-input").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        runPredict();
      }
    });

    $("clear-btn").addEventListener("click", () => {
      $("review-input").value = "";
      updateInputCounts();
      hideError("single-error");
      $("verdict-result").classList.add("hidden");
      $("verdict-empty").classList.remove("hidden");
      $("verdict-meta").textContent = "";
      $("token-content").classList.add("hidden");
      $("token-empty").classList.remove("hidden");
      $("token-stats").textContent = `Max ${maxLen} tokens`;
      $("review-input").focus();
    });

    $("predict-btn").addEventListener("click", runPredict);
    $("tokenize-btn").addEventListener("click", () => runTokenize());

    $("batch-run-btn").addEventListener("click", runBatch);
    $("batch-load-samples").addEventListener("click", () => {
      if (!sampleReviews.length) return;
      $("batch-input").value = sampleReviews.map((s) => s.text).join("\n");
      hideError("batch-error");
    });
    $("batch-export-btn").addEventListener("click", exportBatchCsv);

    $("history-clear-btn").addEventListener("click", () => {
      localStorage.removeItem(HISTORY_KEY);
      renderHistory();
    });
  }

  // Boot
  initTheme();
  initTabs();
  bindEvents();
  renderHistory();
  updateInputCounts();
  loadModelInfo();
})();
