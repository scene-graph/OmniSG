/* OmniSG evaluation page: upload gold/pred → POST /api/eval → render report and export */
"use strict";

const $ = (sel) => document.querySelector(sel);

const data = { gold: null, pred: null, vocab: null };
let lastReport = null;

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/* ---------------- File selection ---------------- */
function wireFile(kind) {
  const input = $(`#file-${kind}`);
  document.querySelector(`button[data-target="${kind}"]`)
    .addEventListener("click", () => input.click());
  input.addEventListener("change", async (ev) => {
    const file = ev.target.files[0];
    if (!file) return;
    try {
      data[kind] = JSON.parse(await file.text());
      $(`#chip-${kind}`).textContent = `${file.name} ✓`;
    } catch (e) {
      data[kind] = null;
      $(`#chip-${kind}`).textContent = `${file.name} — JSON parse failed`;
    }
  });
  const dz = $(`#dz-${kind}`);
  ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (ev) => {
    ev.preventDefault(); dz.classList.add("dragover");
  }));
  ["dragleave", "drop"].forEach((t) => dz.addEventListener(t, (ev) => {
    ev.preventDefault(); dz.classList.remove("dragover");
  }));
  dz.addEventListener("drop", async (ev) => {
    const file = ev.dataTransfer?.files?.[0];
    if (!file) return;
    try {
      data[kind] = JSON.parse(await file.text());
      $(`#chip-${kind}`).textContent = `${file.name} ✓`;
    } catch { $(`#chip-${kind}`).textContent = "JSON parse failed"; }
  });
}
wireFile("gold");
wireFile("pred");

$("#pick-vocab").addEventListener("click", () => $("#file-vocab").click());
$("#file-vocab").addEventListener("change", async (ev) => {
  const file = ev.target.files[0];
  if (!file) { data.vocab = null; $("#chip-vocab").textContent = ""; return; }
  try {
    data.vocab = JSON.parse(await file.text());
    $("#chip-vocab").textContent = `${file.name} ✓`;
  } catch { data.vocab = null; $("#chip-vocab").textContent = "Parse failed"; }
});

$("#load-demo").addEventListener("click", async () => {
  const err = $("#eval-error");
  err.classList.add("hidden");
  try {
    const [gold, pred] = await Promise.all([
      fetch("api/eval/demo/gold"), fetch("api/eval/demo/pred")]);
    if (!gold.ok || !pred.ok) throw new Error("Failed to load sample data (examples/eval/ missing?)");
    data.gold = await gold.json();
    data.pred = await pred.json();
    $("#chip-gold").textContent = "examples/eval/gold.json ✓";
    $("#chip-pred").textContent = "examples/eval/pred.json ✓";
    runEval(); // report immediately after loading the sample, no need to click "Evaluate"
  } catch (e) {
    err.textContent = String(e);
    err.classList.remove("hidden");
  }
});

/* ---------------- Evaluation ---------------- */
async function runEval() {
  const err = $("#eval-error");
  err.classList.add("hidden");
  if (!data.gold || !data.pred) {
    err.textContent = 'Please select both gold and pred JSON files first (or click "Load sample data")';
    err.classList.remove("hidden");
    return;
  }
  const btn = $("#run-eval");
  btn.disabled = true;
  btn.textContent = "Evaluating…";
  try {
    const picked = (grp) =>
      [...document.querySelectorAll(`#${grp} input:checked`)].map((i) => i.value);
    const resp = await fetch("api/eval", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pred: data.pred, gt: data.gold,
        protocols: picked("grp-protocols"),
        triplet_metrics: picked("grp-triplet"),
        other_metrics: picked("grp-other"),
        match: $("#match-mode").value,
        iou_threshold: parseFloat($("#iou-thr").value) || 0.5,
        ks: $("#ks-input").value.split(",").map((v) => parseInt(v.trim(), 10))
            .filter((v) => Number.isInteger(v) && v > 0),
        vocab: data.vocab,
      }),
    });
    if (!resp.ok) throw new Error(await resp.text());
    lastReport = await resp.json();
    renderReport(lastReport);
  } catch (e) {
    err.textContent = String(e);
    err.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.innerHTML = 'Evaluate <span class="arrow">&rarr;</span>';
  }
}
$("#run-eval").addEventListener("click", runEval);

const METRIC_NAMES = {
  recall: "Recall@K",
  ng_recall: "No Graph Constraint Recall@K",
  mean_recall: "Mean Recall@K",
  topk_accuracy: "Top-K Accuracy",
};
const PROTO_NAMES = {
  phrase: "Phrase · triplets only (no grounding, non-standard protocol)",
  sgdet: "SGDet · localization + classes",
  sgcls: "SGCls · boxes given",
  predcls: "PredCls · predicates only",
};

function renderReport(report) {
  $("#eval-result").classList.remove("hidden");
  const cfg = report.config;
  let cfgText = `${cfg.samples} samples · match: ${cfg.match_mode} · IoU ${cfg.iou_threshold}`;
  if (cfg.closed_vocab) cfgText += " · vocab ✓";
  if (cfg.notes?.length) cfgText += ` · ⚠ ${cfg.notes.join("; ")}`;
  $("#eval-config").textContent = cfgText;

  // One table per protocol: rows = metrics, columns = K
  const kLabels = [...cfg.ks.map(String), "all"];
  const grid = $("#protocol-tables");
  grid.innerHTML = "";
  for (const [proto, entry] of Object.entries(report.protocols || {})) {
    const pane = document.createElement("article");
    pane.className = "pane";
    let html = `<div class="pane-label">${esc(PROTO_NAMES[proto] || proto)}</div>` +
      `<div class="pane-body"><table class="rtable"><tr><th>Metric</th>` +
      kLabels.map((kl) => `<th class="mono">@${kl}</th>`).join("") + "</tr>";
    for (const [key, values] of Object.entries(entry)) {
      html += `<tr><td>${esc(METRIC_NAMES[key] || key)}</td>` +
        kLabels.map((kl) => {
          const v = values[kl];
          return `<td class="mono">${v === null || v === undefined ? "–" : v}</td>`;
        }).join("") + "</tr>";
    }
    pane.innerHTML = html + "</table></div>";
    grid.appendChild(pane);
  }

  // Other metrics
  const other = Object.entries(report.other || {});
  $("#other-pane").classList.toggle("hidden", !other.length);
  $("#tbl-other").innerHTML = "<tr><th>Metric</th><th>Value</th></tr>" +
    other.map(([k, v]) =>
      `<tr><td class="mono">${esc(k)}</td><td class="mono">${v === null ? "–" : esc(v)}</td></tr>`).join("");
}

/* ---------------- Export ---------------- */
function download(name, content, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([content], { type }));
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}
$("#dl-json").addEventListener("click", () => {
  if (lastReport) download("omnisg-eval.json", JSON.stringify(lastReport, null, 2), "application/json");
});
$("#dl-csv").addEventListener("click", () => {
  if (!lastReport) return;
  const rows = ["metric,value"];
  for (const [proto, entry] of Object.entries(lastReport.protocols || {})) {
    for (const [key, values] of Object.entries(entry)) {
      for (const [kl, v] of Object.entries(values)) rows.push(`${proto}/${key}@${kl},${v}`);
    }
  }
  for (const [k, v] of Object.entries(lastReport.other || {})) rows.push(`other/${k},${v}`);
  download("omnisg-eval.csv", rows.join("\n"), "text/csv");
});
