const SAMPLES = [
  {
    lang: "Hindi · Devanagari",
    text: "जलवायु परिवर्तन हमारे अस्तित्व के लिए सबसे गंभीर खतरा है और हमें तुरंत सौर ऊर्जा अपनानी चाहिए।",
  },
  {
    lang: "Bengali · বাংলা",
    text: "জলবায়ু পরিবর্তন একটি বাস্তব ও ভয়াবহ সংকট, এখনই নবায়নযোগ্য শক্তিতে বিনিয়োগ জরুরি।",
  },
  {
    lang: "Hinglish · Roman",
    text: "Yeh sab global warming ka drama hai, koi serious issue nahi hai bhai.",
  },
  {
    lang: "Banglish · Roman",
    text: "Global warming kono issue na, shob fake news ar natok.",
  },
  {
    lang: "English · News",
    text: "Renewable energy investments are essential to fight climate change.",
  },
  {
    lang: "Hindi · Neutral",
    text: "सौर ऊर्जा पैनल लगाने का सरकारी खर्च कितना आता है?",
  },
];

const STANCE_MEANINGS = {
  FAVOUR: "Supports climate urgency or mitigation action",
  AGAINST: "Dismisses, opposes, or doubts climate concern",
  NONE: "Neutral, informational, or non-stance commentary",
};

let selectedFile = null;
let latestEvalResult = null;
const readingHistory = [];

// Tab switching
document.querySelectorAll(".nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".nav-tab").forEach((b) => {
      b.classList.toggle("active", b === btn);
      b.setAttribute("aria-selected", String(b === btn));
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${target}`);
    });
  });
});

// Sample cards
const chipsEl = document.getElementById("example-chips");
SAMPLES.forEach((sample) => {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "sample-card-btn";
  btn.innerHTML = `<span class="sample-lang">${escapeHtml(sample.lang)}</span><span class="sample-snippet">${escapeHtml(sample.text)}</span>`;
  btn.addEventListener("click", () => {
    const input = document.getElementById("single-text");
    input.value = sample.text;
    updateCharCount();
    runSingleAnalysis();
  });
  chipsEl.appendChild(btn);
});

const singleTextEl = document.getElementById("single-text");
function updateCharCount() {
  document.getElementById("char-count").textContent = `${singleTextEl.value.length} chars`;
}
singleTextEl.addEventListener("input", updateCharCount);

document.getElementById("clear-btn").addEventListener("click", () => {
  singleTextEl.value = "";
  updateCharCount();
  document.getElementById("single-output").classList.add("hidden");
  document.getElementById("single-error").classList.add("hidden");
  document.getElementById("single-empty").classList.remove("hidden");
  document.getElementById("single-latency").textContent = "Idle";
});

function addHistoryEntry(text, label, confidence) {
  readingHistory.unshift({ text, label, confidence });
  if (readingHistory.length > 5) readingHistory.pop();

  const drawer = document.getElementById("history-drawer");
  const list = document.getElementById("history-list");
  document.getElementById("history-count").textContent = String(readingHistory.length);
  drawer.classList.remove("hidden");

  list.innerHTML = "";
  readingHistory.forEach((item) => {
    const row = document.createElement("button");
    row.type = "button";
    row.className = "history-item";
    row.innerHTML = `
      <span class="history-text">${escapeHtml(item.text)}</span>
      <span class="label-pill ${item.label}">${item.label} ${(item.confidence * 100).toFixed(0)}%</span>
    `;
    row.addEventListener("click", () => {
      singleTextEl.value = item.text;
      updateCharCount();
      runSingleAnalysis();
    });
    list.appendChild(row);
  });
}

async function runSingleAnalysis() {
  const btn = document.getElementById("analyze-btn");
  const emptyEl = document.getElementById("single-empty");
  const errEl = document.getElementById("single-error");
  const outEl = document.getElementById("single-output");
  const latencyEl = document.getElementById("single-latency");

  const text = singleTextEl.value.trim();
  errEl.classList.add("hidden");

  if (!text) {
    emptyEl.classList.add("hidden");
    outEl.classList.add("hidden");
    errEl.textContent = "Enter a Hindi, Bengali, Hinglish, Banglish, or English comment first.";
    errEl.classList.remove("hidden");
    return;
  }

  btn.disabled = true;
  btn.textContent = "Reading...";
  latencyEl.textContent = "Running";

  try {
    const res = await fetch("/api/v1/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, explain: false }),
    });
    const data = await res.json();
    if (!res.ok || (data.error && !data.predicted_label)) {
      throw new Error(data.error || data.detail || "Inference failed");
    }

    emptyEl.classList.add("hidden");
    outEl.classList.remove("hidden");
    latencyEl.textContent = `${data.latency_ms} ms`;

    const lbl = data.predicted_label;
    document.getElementById("verdict-banner").className = `verdict-banner ${lbl}`;
    const badge = document.getElementById("verdict-badge");
    badge.textContent = lbl;
    badge.className = `stance-pill ${lbl}`;
    document.getElementById("verdict-meaning").textContent = STANCE_MEANINGS[lbl] || "";
    document.getElementById("confidence-value").textContent = `${(data.confidence * 100).toFixed(1)}%`;

    const probs = data.probabilities || {};
    const fPct = ((probs.FAVOUR || 0) * 100).toFixed(1);
    const nPct = ((probs.NONE || 0) * 100).toFixed(1);
    const aPct = ((probs.AGAINST || 0) * 100).toFixed(1);

    document.getElementById("seg-favour").style.width = `${fPct}%`;
    document.getElementById("seg-none").style.width = `${nPct}%`;
    document.getElementById("seg-against").style.width = `${aPct}%`;

    ["FAVOUR", "AGAINST", "NONE"].forEach((key) => {
      const pct = ((probs[key] || 0) * 100).toFixed(1);
      document.getElementById(`prob-${key.toLowerCase()}-val`).textContent = `${pct}%`;
      document.getElementById(`prob-${key.toLowerCase()}-bar`).style.width = `${pct}%`;
    });

    document.getElementById("meta-lang").textContent = data.language || "—";
    document.getElementById("meta-script").textContent = data.script || "—";
    document.getElementById("meta-mixed").textContent = data.is_code_mixed ? "Yes" : "No";
    document.getElementById("meta-neg").textContent = data.has_negation ? "Present" : "None";
    document.getElementById("meta-device").textContent = (data.device || "cpu").toUpperCase();
    document.getElementById("meta-trunc").textContent = data.truncated ? "Truncated" : "Full text";

    addHistoryEntry(text, lbl, data.confidence);
  } catch (err) {
    emptyEl.classList.add("hidden");
    outEl.classList.add("hidden");
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
    latencyEl.textContent = "Error";
  } finally {
    btn.disabled = false;
    btn.textContent = "Classify Stance";
  }
}

document.getElementById("analyze-btn").addEventListener("click", runSingleAnalysis);
singleTextEl.addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    runSingleAnalysis();
  }
});

// Batch CSV Evaluation
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("csv-file-input");
const groupIdInput = document.getElementById("group-id-input");
const runEvalBtn = document.getElementById("run-eval-btn");

function updateOutputPreviewName() {
  const raw = groupIdInput.value.trim().replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "");
  document.getElementById("output-name-preview").textContent = `output_${raw || "group_01"}.csv`;
}
groupIdInput.addEventListener("input", updateOutputPreviewName);

function setSelectedFile(file) {
  selectedFile = file;
  document.getElementById("dropzone-title").textContent = file.name;
  document.getElementById("dropzone-sub").textContent = `${(file.size / 1024).toFixed(1)} KB · Ready for batched classification`;
  runEvalBtn.disabled = false;
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") fileInput.click();
});
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length > 0) setSelectedFile(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) setSelectedFile(fileInput.files[0]);
});

document.getElementById("load-sample-csv-btn").addEventListener("click", () => {
  const rows = [
    ["Id", "text"],
    ["1", "जलवायु परिवर्तन हमारे भविष्य के लिए सबसे बड़ा संकट है।"],
    ["2", "জলবায়ু পরিবর্তন মোকাবিলায় এখনই নবায়নযোগ্য শক্তি ব্যবহার করা উচিত।"],
    ["3", "Yeh sab global warming ka drama hai, koi problem nahi hai."],
    ["4", "Global warming kono issue na, shob fake news."],
    ["5", "Solar energy adoption helps reduce carbon emissions."],
    ["6", "আজকের আবহাওয়া বেশ ভালো এবং আকাশ পরিষ্কার।"],
  ];
  const csvStr = rows.map((r) => r.map((c) => `"${String(c).replace(/"/g, '""')}"`).join(",")).join("\n");
  setSelectedFile(new File([csvStr], "input.csv", { type: "text/csv" }));
});

runEvalBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  const evalErr = document.getElementById("eval-error");
  const evalEmpty = document.getElementById("eval-empty");
  const evalResults = document.getElementById("eval-results");
  const downloadBtn = document.getElementById("download-csv-btn");

  evalErr.classList.add("hidden");
  runEvalBtn.disabled = true;
  runEvalBtn.textContent = "Processing Dataset...";

  try {
    const form = new FormData();
    form.append("file", selectedFile);
    form.append("group_id", groupIdInput.value.trim() || "group_01");
    form.append("id_column", document.getElementById("id-col-input").value.trim() || "Id");
    form.append("text_column", document.getElementById("text-col-input").value.trim() || "text");

    const res = await fetch("/api/v1/evaluate", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Evaluation failed");

    latestEvalResult = data;
    evalEmpty.classList.add("hidden");
    evalResults.classList.remove("hidden");

    document.getElementById("eval-summary-line").textContent =
      `${data.output_filename} · ${data.total_samples} exact Id,label rows`;
    document.getElementById("stat-total").textContent = data.total_samples;
    document.getElementById("stat-latency").textContent = `${data.latency_ms} ms`;
    document.getElementById("stat-throughput").textContent = `${data.throughput_items_per_sec} /s`;
    document.getElementById("stat-fallback").textContent = data.fallback_count;

    const total = Math.max(data.total_samples, 1);
    const cd = data.class_distribution || {};
    document.getElementById("eval-class-chart").innerHTML = `
      <div class="seg favour" style="width:${((cd.FAVOUR || 0) / total) * 100}%"></div>
      <div class="seg none" style="width:${((cd.NONE || 0) / total) * 100}%"></div>
      <div class="seg against" style="width:${((cd.AGAINST || 0) / total) * 100}%"></div>
    `;

    document.getElementById("eval-class-dist").innerHTML = Object.entries(cd)
      .map(([k, v]) => `<span class="label-pill ${k}">${k}: ${v}</span>`)
      .join("");

    document.getElementById("eval-lang-dist").innerHTML = Object.entries(data.language_distribution || {})
      .map(([k, v]) => `<span class="mini-chip">${escapeHtml(k)}: <strong>${v}</strong></span>`)
      .join("");

    document.getElementById("eval-preview-body").innerHTML = (data.preview || [])
      .map(
        (row) => `
      <tr>
        <td class="mono">${escapeHtml(row.id)}</td>
        <td>${escapeHtml(row.text)}</td>
        <td><span class="label-pill ${row.label}">${row.label}</span></td>
        <td class="mono">${row.confidence != null ? (row.confidence * 100).toFixed(1) + "%" : "—"}</td>
        <td>${escapeHtml(row.language || "—")}</td>
      </tr>`
      )
      .join("");

    downloadBtn.textContent = `Download ${data.output_filename}`;
    downloadBtn.classList.remove("hidden");
  } catch (err) {
    evalErr.textContent = err.message;
    evalErr.classList.remove("hidden");
  } finally {
    runEvalBtn.disabled = false;
    runEvalBtn.textContent = "Generate Predictions CSV";
  }
});

document.getElementById("download-csv-btn").addEventListener("click", () => {
  if (!latestEvalResult) return;
  const blob = new Blob([latestEvalResult.csv_content], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = latestEvalResult.output_filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
});

async function loadOverview() {
  const origin = window.location.origin;
  document.getElementById("api-snippet").textContent =
`# Single stance prediction
curl -X POST "${origin}/api/v1/predict" \\
  -H "Content-Type: application/json" \\
  -d '{"text": "जलवायु परिवर्तन गंभीर खतरा है", "explain": false}'

# Generate submission CSV (input.csv -> output_<group_id>.csv)
curl -X POST "${origin}/api/v1/evaluate/download" \\
  -F "file=@input.csv" \\
  -F "group_id=group_01" \\
  -o output_group_01.csv`;

  try {
    const [infoRes, benchRes] = await Promise.all([
      fetch("/api/v1/model/info"),
      fetch("/api/v1/benchmarks"),
    ]);
    if (infoRes.ok) {
      const info = await infoRes.json();
      const items = [
        ["Base Encoder", info.base_encoder],
        ["Depth", `${info.layers} Transformer Layers`],
        ["LoRA Adapter", `r=${info.lora_rank}, alpha=${info.lora_alpha}`],
        ["Total Params", info.total_parameters.toLocaleString()],
        ["Trainable Params", info.trainable_parameters.toLocaleString()],
        ["Sequence Limit", `${info.max_sequence_length} tokens`],
      ];
      document.getElementById("model-info-grid").innerHTML = items
        .map(([k, v]) => `<div class="forensic-cell"><span>${k}</span><strong>${escapeHtml(v)}</strong></div>`)
        .join("");
    }
    if (benchRes.ok) {
      const bench = await benchRes.json();
      document.getElementById("benchmarks-body").innerHTML = (bench.models || [])
        .map((m) => {
          const isOurs = String(m.name).includes("Ours");
          return `<tr class="${isOurs ? "highlight-row" : ""}">
            <td>${escapeHtml(m.name)}</td>
            <td class="mono">${escapeHtml(m.parameters)}</td>
            <td class="mono">${(m.macro_f1 * 100).toFixed(2)}%</td>
            <td class="mono">${(m.hindi_f1 * 100).toFixed(2)}%</td>
            <td class="mono">${(m.bengali_f1 * 100).toFixed(2)}%</td>
            <td class="mono">${m.latency_ms} ms</td>
          </tr>`;
        })
        .join("");

      const cm = bench.confusion_matrix;
      if (cm && Array.isArray(cm.matrix)) {
        const labels = cm.labels || ["FAVOUR", "AGAINST", "NONE"];
        const rowsHtml = cm.matrix
          .map((row, rIdx) => {
            const cells = row
              .map((val, cIdx) => `<td class="${rIdx === cIdx ? "cm-diag mono" : "mono"}">${val}</td>`)
              .join("");
            return `<tr><th>True ${labels[rIdx]}</th>${cells}</tr>`;
          })
          .join("");
        document.getElementById("confusion-matrix-wrap").innerHTML = `
          <table class="cm-table">
            <thead>
              <tr><th></th>${labels.map((l) => `<th>Pred ${l}</th>`).join("")}</tr>
            </thead>
            <tbody>${rowsHtml}</tbody>
          </table>`;
      }
    }
  } catch (err) {
    console.error("Failed loading model overview:", err);
  }
}

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

loadOverview();
