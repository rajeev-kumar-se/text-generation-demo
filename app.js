/* OLMoE from Scratch — static browser demo app.
 * Loads the int8 manifest + weights, runs the pure-JS OLMoE forward pass one
 * token at a time on a closed menu of curated prompts, and streams the result.
 */
(function () {
  "use strict";

  const DATA = window.OLMOE_DATA || { stats: {}, prompts: [] };
  const MODEL_BASE = "./model/olmoe_v2";

  // Elements
  const promptList = document.getElementById("prompt-list");
  const promptForm = document.getElementById("prompt-form");
  const promptCount = document.getElementById("prompt-count");
  const runBtn = document.getElementById("run-btn");
  const runConfig = document.getElementById("run-config");
  const outputText = document.getElementById("output-text");
  const statusDot = document.getElementById("status-dot");
  const statusText = document.getElementById("status-text");
  const copyBtn = document.getElementById("copy-btn");
  const loadingVeil = document.getElementById("loading-veil");
  const veilTitle = document.getElementById("veil-title");
  const veilDetail = document.getElementById("veil-detail");
  const progressFill = document.getElementById("progress-fill");
  const modelMeta = document.getElementById("model-meta");
  const routingGrid = document.getElementById("routing-grid");
  const archExpertBank = document.getElementById("arch-expert-bank");

  const LAYERS = 4;
  const EXPERTS = 64;

  /** @type {OlmoeModel | null} */
  let model = null;
  let selected = 0;
  let busy = false;
  let lastText = "";
  const routingCells = [];

  // ------------------------------------------------------------------ utils
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randomSeed() {
    if (window.crypto && typeof window.crypto.getRandomValues === "function") {
      const buf = new Uint32Array(1);
      window.crypto.getRandomValues(buf);
      return buf[0];
    }
    return (Date.now() ^ Math.floor(Math.random() * 0xffffffff)) >>> 0;
  }

  function formatRunConfig(p, seed) {
    const span = (p.min_new && p.min_new < p.max_new) ? (p.min_new + "–" + p.max_new) : String(p.max_new);
    const seedLabel = seed === null || seed === undefined ? "new seed each run" : "seed " + seed;
    return seedLabel + " · T " + p.temperature + " · top-p " + p.top_p + " · " + span + " tok";
  }

  function fmtInt(n) {
    return Number(n).toLocaleString("en-US");
  }

  function fillStats() {
    const stats = DATA.stats || {};
    document.querySelectorAll("[data-stat]").forEach((el) => {
      const key = el.getAttribute("data-stat");
      if (Object.prototype.hasOwnProperty.call(stats, key) && stats[key] !== undefined && stats[key] !== null) {
        el.textContent = String(stats[key]);
      }
    });
  }

  function setStatus(kind, text) {
    statusDot.className = "status-dot" + (kind ? " " + kind : "");
    statusText.textContent = text;
  }

  function showVeil(title, detail, showReload) {
    veilTitle.textContent = title;
    veilDetail.textContent = detail;
    loadingVeil.hidden = false;
    if (showReload) {
      let btn = loadingVeil.querySelector(".reload-btn");
      if (!btn) {
        btn = document.createElement("button");
        btn.type = "button";
        btn.className = "reload-btn";
        btn.textContent = "Reload page";
        btn.addEventListener("click", () => location.reload());
        loadingVeil.appendChild(btn);
      }
    }
  }

  function hideVeil() { loadingVeil.hidden = true; }

  // ------------------------------------------------------------- static DOM
  function buildArchBank() {
    if (!archExpertBank) return;
    archExpertBank.textContent = "";
    const active = new Set([3, 11, 18, 25, 34, 41, 50, 58]);
    for (let i = 0; i < EXPERTS; i++) {
      const cell = document.createElement("i");
      if (active.has(i)) cell.className = "on";
      archExpertBank.appendChild(cell);
    }
  }

  function buildRoutingGrid() {
    routingGrid.textContent = "";
    for (let l = 0; l < LAYERS; l++) {
      const row = document.createElement("div");
      row.className = "routing-row";

      const name = document.createElement("span");
      name.className = "layer-name";
      name.textContent = "layer " + (l + 1);

      const strip = document.createElement("div");
      strip.className = "expert-strip";
      const cells = [];
      for (let e = 0; e < EXPERTS; e++) {
        const c = document.createElement("i");
        c.className = "expert-cell";
        c.style.opacity = "0";
        strip.appendChild(c);
        cells.push(c);
      }

      const meta = document.createElement("span");
      meta.className = "layer-meta";
      meta.textContent = "—";

      row.appendChild(name);
      row.appendChild(strip);
      row.appendChild(meta);
      routingGrid.appendChild(row);
      routingCells.push({ cells, meta });
    }
  }

  function resetRouting() {
    for (const layer of routingCells) {
      layer.meta.textContent = "—";
      for (const cell of layer.cells) cell.className = "expert-cell";
    }
  }

  function updateRouting(routing) {
    if (!routing) return;
    for (let l = 0; l < routingCells.length; l++) {
      const info = routing[l];
      const layer = routingCells[l];
      if (!info) continue;
      const active = new Map();
      let maxP = 0;
      let sum = 0;
      for (let j = 0; j < info.experts.length; j++) {
        const e = info.experts[j];
        const p = info.probs[j];
        active.set(e, p);
        if (p > maxP) maxP = p;
        sum += p;
      }
      for (let e = 0; e < EXPERTS; e++) {
        const cell = layer.cells[e];
        if (active.has(e)) {
          const p = active.get(e);
          cell.className = "expert-cell on";
          cell.style.opacity = String(0.34 + 0.66 * (maxP > 0 ? p / maxP : 1));
        } else {
          cell.className = "expert-cell";
          cell.style.opacity = "0.18";
        }
      }
      layer.meta.textContent = "mass " + sum.toFixed(2);
    }
  }

  function buildPrompts() {
    promptList.textContent = "";
    const prompts = DATA.prompts || [];
    if (promptCount) promptCount.textContent = prompts.length + " fixed";
    prompts.forEach((p, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "prompt-btn";
      btn.setAttribute("aria-pressed", i === selected ? "true" : "false");
      btn.dataset.index = String(i);

      const idx = document.createElement("span");
      idx.className = "idx";
      idx.textContent = String(i + 1).padStart(2, "0");

      const text = document.createElement("span");
      text.className = "ptext";
      text.textContent = p.label || p.prompt;

      btn.appendChild(idx);
      btn.appendChild(text);
      btn.addEventListener("click", () => {
        if (busy) return;
        selected = i;
        updateSelectedUI();
        runGeneration();
      });
      promptList.appendChild(btn);
    });
    updateSelectedUI();
  }

  function updateSelectedUI() {
    const buttons = promptList.querySelectorAll(".prompt-btn");
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", i === selected ? "true" : "false"));
    const p = (DATA.prompts || [])[selected];
    if (p && runConfig) {
      runConfig.textContent = formatRunConfig(p, null);
    }
  }

  // ---------------------------------------------------------------- loading
  async function fetchWithProgress(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(url + " → HTTP " + res.status);
    const total = res.headers.has("content-encoding") ? 0 : Number(res.headers.get("content-length")) || 0;
    if (!res.body || typeof res.body.getReader !== "function") {
      const buf = await res.arrayBuffer();
      onProgress(buf.byteLength, buf.byteLength);
      return buf;
    }
    const reader = res.body.getReader();
    const chunks = [];
    let received = 0;
    for (;;) {
      const step = await reader.read();
      if (step.done) break;
      chunks.push(step.value);
      received += step.value.length;
      onProgress(received, total);
    }
    const out = new Uint8Array(received);
    let off = 0;
    for (const c of chunks) { out.set(c, off); off += c.length; }
    return out.buffer;
  }

  async function loadModel() {
    showVeil("Loading OLMoE v2", "Fetching manifest…", false);
    setStatus("", "fetching manifest");
    let manifest;
    try {
      const mres = await fetch(MODEL_BASE + ".json");
      if (!mres.ok) throw new Error("manifest → HTTP " + mres.status);
      manifest = await mres.json();
    } catch (err) {
      loadingFailed(err);
      return;
    }

    showVeil("Loading OLMoE v2", "Downloading int8 weights…", false);
    let buffer;
    try {
      buffer = await fetchWithProgress(MODEL_BASE + ".bin", (received, total) => {
        const pct = total > 0 ? Math.min(100, Math.round((received / total) * 100)) : 0;
        progressFill.style.width = pct + "%";
        veilDetail.textContent = total > 0
          ? "Downloading int8 weights · " + (received / 1e6).toFixed(2) + " / " + (total / 1e6).toFixed(2) + " MB (" + pct + "%)"
          : "Downloading int8 weights · " + (received / 1e6).toFixed(2) + " MB";
      });
    } catch (err) {
      loadingFailed(err);
      return;
    }

    try {
      model = new window.OlmoeModel(manifest, buffer);
    } catch (err) {
      loadingFailed(err);
      return;
    }
    hideVeil();
    runBtn.disabled = false;
    document.querySelectorAll(".prompt-btn").forEach((b) => (b.disabled = false));
    const stepTxt = manifest.step ? " · step " + fmtInt(manifest.step) : "";
    modelMeta.textContent = "int8 · " + (buffer.byteLength / 1e6).toFixed(2) + " MB" + stepTxt;
    setStatus("ready", "model loaded · ready");
    updateOutputPlaceholder();
    // Auto-run the first curated prompt, like a REPL demo.
    if ((DATA.prompts || []).length > 0) runGeneration();
  }

  function loadingFailed(err) {
    const msg = (err && err.message) ? err.message : String(err);
    const isFile = location.protocol === "file:";
    showVeil(
      "Could not load the model",
      isFile
        ? "Open this site over HTTP (for example: python -m http.server) — browsers block model fetch on file://."
        : msg + ". Check that model/olmoe_v2.json and model/olmoe_v2.bin are next to index.html.",
      true
    );
    setStatus("error", "model failed to load");
    progressFill.style.width = "0%";
  }

  // ------------------------------------------------------------- generation
  function updateOutputPlaceholder() {
    const p = (DATA.prompts || [])[selected];
    outputText.textContent = "";
    if (!p) return;
    const echo = document.createElement("span");
    echo.className = "prompt-echo";
    echo.textContent = p.prompt;
    outputText.appendChild(echo);
  }

  const ABBREV_RE = /(?:^|\s)(?:Mr|Mrs|Ms|Dr|Prof|St|Mt|Ft|Jr|Sr|vs|etc|No|Vol|Rev|Gen|Col|Capt|Lt|Sgt|Pres|Gov|Sen|Rep|Hon|Inc|Ltd|Co|Corp|Ave|Blvd|Rd|U\.S|U\.K|e\.g|i\.e|a\.m|p\.m)\.$/i;

  function endsSentence(text) {
    const trimmed = text.replace(/\s+$/u, "");
    if (!/[.!?]["'\u201d\u2019)\]]*$/u.test(trimmed)) return false;
    if (ABBREV_RE.test(trimmed)) return false;
    // Do not stop on a middle initial or a dotted acronym (e.g. "Hugh A." / "U.S.").
    if (/(?:^|\s)[A-Z]\.$/.test(trimmed)) return false;
    if (/(?:^|\s)(?:[A-Za-z]\.){2,}["'\u201d\u2019)\]]*$/.test(trimmed)) return false;
    return true;
  }

  function sampleToken(logits, temperature, topP, rng) {
    const V = logits.length;
    const scaled = new Float64Array(V);
    let max = -Infinity;
    for (let i = 0; i < V; i++) {
      const v = logits[i] / temperature;
      scaled[i] = v;
      if (v > max) max = v;
    }
    let sum = 0;
    for (let i = 0; i < V; i++) {
      const e = Math.exp(scaled[i] - max);
      scaled[i] = e;
      sum += e;
    }
    const order = new Array(V);
    for (let i = 0; i < V; i++) order[i] = i;
    order.sort((a, b) => (scaled[b] - scaled[a]) || (a - b));
    let cum = 0;
    let cutoff = V;
    for (let k = 0; k < V; k++) {
      cum += scaled[order[k]] / sum;
      if (cum >= topP) { cutoff = k + 1; break; }
    }
    let mass = 0;
    for (let k = 0; k < cutoff; k++) mass += scaled[order[k]] / sum;
    const r = rng() * mass;
    let acc = 0;
    for (let k = 0; k < cutoff; k++) {
      acc += scaled[order[k]] / sum;
      if (r <= acc) return order[k];
    }
    return order[cutoff - 1];
  }

  function cleanText(text) {
    // WikiText occasionally contains line breaks; collapse whitespace for display.
    return text.replace(/\s+/g, " ");
  }

  function nextFrame() {
    return new Promise((resolve) => {
      if (document.hidden) setTimeout(resolve, 0);
      else requestAnimationFrame(() => resolve());
    });
  }

  async function runGeneration() {
    if (busy || !model) return;
    const p = (DATA.prompts || [])[selected];
    if (!p) return;
    busy = true;
    const seed = randomSeed();
    runConfig.textContent = formatRunConfig(p, seed);
    runBtn.disabled = true;
    copyBtn.disabled = true;
    resetRouting();
    document.querySelectorAll(".prompt-btn").forEach((b) => (b.disabled = true));
    setStatus("live", "prompting the model…");

    // Prepare output DOM: prompt echo + generated span + blinking cursor.
    outputText.textContent = "";
    const echo = document.createElement("span");
    echo.className = "prompt-echo";
    echo.textContent = p.prompt;
    const genSpan = document.createElement("span");
    genSpan.className = "gen-text";
    const cursor = document.createElement("span");
    cursor.className = "cursor";
    cursor.setAttribute("aria-hidden", "true");
    outputText.appendChild(echo);
    outputText.appendChild(genSpan);
    outputText.appendChild(cursor);

    // Yield once so the "live" status paints before the first forward pass.
    await nextFrame();

    let ok = false;
    try {
      model.reset();
      let logits = null;
      for (let i = 0; i < p.prompt_ids.length; i++) {
        logits = model.forward(p.prompt_ids[i], false);
      }
      if (!logits) throw new Error("empty prompt token list");

      const rng = mulberry32(seed);
      const genIds = [];
      const t0 = performance.now();
      let lastYield = t0;
      const minNew = Math.max(1, Math.min(p.min_new || p.max_new || 32, p.max_new));

      for (let step = 0; step < p.max_new; step++) {
        const next = sampleToken(logits, p.temperature, p.top_p, rng);
        genIds.push(next);
        const partial = model.decode(genIds);
        genSpan.textContent = cleanText(partial);

        const complete = genIds.length >= minNew && endsSentence(partial);
        // Forward the just-sampled token and record its routing decision.
        logits = model.forward(next, true);
        updateRouting(model.lastRouting);
        if (complete || step === p.max_new - 1) break;

        const now = performance.now();
        if (now - lastYield > 32) {
          const msPer = (now - t0) / (step + 1);
          setStatus("live", "generating · " + genIds.length + "/" + p.max_new + " tokens · " + msPer.toFixed(1) + " ms/token");
          await nextFrame();
          lastYield = performance.now();
        }
      }

      const elapsed = (performance.now() - t0) / 1000;
      const msPer = (elapsed * 1000) / Math.max(1, genIds.length);
      lastText = p.prompt + cleanText(model.decode(genIds));
      cursor.hidden = true;
      copyBtn.disabled = false;
      setStatus("ready", "done · " + genIds.length + " tokens in " + elapsed.toFixed(2) + " s (" + msPer.toFixed(1) + " ms/token)");
      ok = true;
    } catch (err) {
      cursor.hidden = true;
      setStatus("error", "generation error: " + (err && err.message ? err.message : err));
    } finally {
      busy = false;
      runBtn.disabled = false;
      document.querySelectorAll(".prompt-btn").forEach((b) => (b.disabled = false));
      if (!ok) updateOutputPlaceholder();
    }
  }

  async function copyOutput() {
    const text = lastText || outputText.textContent || "";
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      copyBtn.textContent = "copied";
      setTimeout(() => { copyBtn.textContent = "copy text"; }, 1400);
    } catch (err) {
      copyBtn.textContent = "copy failed";
      setTimeout(() => { copyBtn.textContent = "copy text"; }, 1400);
    }
  }

  // -------------------------------------------------------------------- init
  function init() {
    fillStats();
    buildArchBank();
    buildRoutingGrid();
    buildPrompts();
    resetRouting();
    runBtn.addEventListener("click", () => runGeneration());
    promptForm.addEventListener("submit", (e) => e.preventDefault());
    copyBtn.addEventListener("click", copyOutput);
    // Keyboard: left/right arrows cycle curated prompts when a prompt button has focus.
    promptList.addEventListener("keydown", (e) => {
      if (busy) return;
      if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      e.preventDefault();
      const dir = e.key === "ArrowDown" ? 1 : -1;
      const n = (DATA.prompts || []).length;
      if (!n) return;
      selected = (selected + dir + n) % n;
      updateSelectedUI();
      const target = promptList.querySelector('.prompt-btn[data-index="' + selected + '"]');
      if (target) target.focus();
    });
    loadModel();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
