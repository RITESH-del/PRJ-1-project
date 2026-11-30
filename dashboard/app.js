/* Offline dashboard reading results/results_index.json (Schema v1). */
(function () {
  "use strict";

  const PAGES = [
    { id: "overview", label: "Overview" },
    { id: "leaderboard", label: "Leaderboard" },
    { id: "a1", label: "Approach 1: Pooled" },
    { id: "a2", label: "Approach 2: LOSO" },
    { id: "a3", label: "Approach 3: Foundation" },
    { id: "a4", label: "Approach 4: Privileged Text" },
    { id: "a5", label: "Approach 5: Ensemble" },
    { id: "matrix", label: "Source Matrix" },
    { id: "gap", label: "Generalization Gap" },
    { id: "calibration", label: "Calibration & Thresholds" },
    { id: "errors", label: "Error Analysis" },
    { id: "health", label: "Data & Splits Health" },
    { id: "live", label: "Runs & Live Status" },
    { id: "reproduce", label: "Reproduce & Verify" },
  ];

  const APPROACH_META = {
    a1: { title: "Approach 1: Pooled Multi-Source", desc: "70/15/15 patient-stratified pooled split across all sources (target >=95%)." },
    a2: { title: "Approach 2: Leave-One-Source-Out", desc: "Cross-site transfer onto completely unseen held-out hospital sources." },
    a3: { title: "Approach 3: CXR Foundation Models", desc: "Chest X-ray encoders (XRV, Ark+, CheXFound, BiomedCLIP, DINOv2, OpenCLIP)." },
    a4: { title: "Approach 4: Privileged Report-Text", desc: "Training-time structured clinical metadata supervision, image-only inference." },
    a5: { title: "Approach 5: Ensemble & Stacking", desc: "E1-E6 combinations built strictly from saved validation/test predictions." },
  };

  let state = {
    page: "overview",
    index: { runs: [], errors: [], statuses: [], splits: [], run_details: {} },
    sortCol: "accuracy",
    sortDesc: true,
    filterApproach: "all",
    compareIds: [],
    selectedRunId: null,
  };

  function esc(val) {
    return String(val == null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtPct(metricObj) {
    if (!metricObj || metricObj.value == null) return "N/A";
    const v = (metricObj.value * 100).toFixed(2) + "%";
    if (Array.isArray(metricObj.ci95) && metricObj.ci95.length === 2) {
      return `${v} [${(metricObj.ci95[0] * 100).toFixed(1)}, ${(metricObj.ci95[1] * 100).toFixed(1)}]`;
    }
    return v;
  }

  function fmtAuc(metricObj) {
    if (!metricObj || metricObj.value == null) return "N/A";
    const v = Number(metricObj.value).toFixed(4);
    if (Array.isArray(metricObj.ci95) && metricObj.ci95.length === 2) {
      return `${v} [${Number(metricObj.ci95[0]).toFixed(3)}, ${Number(metricObj.ci95[1]).toFixed(3)}]`;
    }
    return v;
  }

  function matchApproach(runApp, tabKey) {
    const s = String(runApp || "");
    return s === tabKey || s.startsWith(tabKey + "_");
  }

  function isPooled(run) {
    return (run.scheme || "").startsWith("pooled");
  }

  function worstCrossSite(runs, modelFilter) {
    const loso = runs.filter((r) => !isPooled(r) && (!modelFilter || r.model === modelFilter));
    if (!loso.length) return null;
    return loso.reduce((minR, r) => {
      const a = r.overall?.accuracy?.value ?? 1;
      const b = minR.overall?.accuracy?.value ?? 1;
      return a < b ? r : minR;
    }, loso[0]);
  }

  function claimCheckerFlags(runs) {
    const flags = [];
    const byApp = {};
    runs.forEach((r) => {
      byApp[r.approach] = byApp[r.approach] || [];
      byApp[r.approach].push(r);
    });
    Object.entries(byApp).forEach(([app, list]) => {
      const hasPooled = list.some(isPooled);
      const hasCross = list.some((r) => !isPooled(r));
      if (hasPooled && !hasCross && matchApproach(app, "a1")) {
        flags.push(`Approach 1 shows pooled metrics only; pair with Approach 2 cross-site results before making generalization claims.`);
      }
      list.forEach((r) => {
        if (!r.per_source || Object.keys(r.per_source).length === 0) {
          flags.push(`Run ${r.run_id} is missing mandatory per_source breakdown.`);
        }
        Object.entries(r.per_source || {}).forEach(([src, m]) => {
          if (isPooled(r) && (m.accuracy?.value ?? 1) < 0.9) {
            flags.push(`Run ${r.run_id}: source '${src}' accuracy is ${(m.accuracy.value * 100).toFixed(1)}% (< 90% flag).`);
          }
        });
      });
    });
    return flags;
  }

  function renderCurveSvg(curvesList, kind, title) {
    const colors = ["#56b4e9", "#e69f00", "#009e73", "#cc79a7", "#d55e00"];
    const w = 360, h = 220, pad = 32;
    let paths = "";
    curvesList.forEach((item, idx) => {
      const pts = item[kind];
      if (!pts) return;
      const xs = kind === "roc" ? pts.fpr : pts.recall;
      const ys = kind === "roc" ? pts.tpr : pts.precision;
      if (!xs || !xs.length) return;
      const d = xs.map((x, i) => {
        const px = pad + x * (w - 2 * pad);
        const py = h - pad - ys[i] * (h - 2 * pad);
        return `${i === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
      }).join(" ");
      paths += `<path d="${d}" fill="none" stroke="${colors[idx % colors.length]}" stroke-width="2"><title>${esc(item.run_id)}</title></path>`;
    });
    const diag = kind === "roc" ? `<line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${pad}" stroke="#445" stroke-dasharray="4,4"/>` : "";
    return `<div class="card"><strong>${esc(title)}</strong><svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}">
      <rect x="${pad}" y="${pad}" width="${w - 2 * pad}" height="${h - 2 * pad}" fill="none" stroke="#344"/>
      ${diag}${paths}
      <text x="${w / 2}" y="${h - 6}" fill="#9fb0c3" font-size="10" text-anchor="middle">${kind === "roc" ? "False Positive Rate" : "Recall"}</text>
      <text x="12" y="${h / 2}" fill="#9fb0c3" font-size="10" transform="rotate(-90 12 ${h / 2})" text-anchor="middle">${kind === "roc" ? "True Positive Rate" : "Precision"}</text>
    </svg></div>`;
  }

  function renderCalibrationSvg(calData, title) {
    const w = 360, h = 220, pad = 32;
    const drawLine = (bins, color) => {
      const valid = (bins || []).filter((b) => b.count > 0);
      if (!valid.length) return "";
      const d = valid.map((b, i) => {
        const px = pad + b.mean_prob * (w - 2 * pad);
        const py = h - pad - b.empirical_pos * (h - 2 * pad);
        return `${i === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
      }).join(" ");
      return `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.2"/>`;
    };
    return `<div class="card"><strong>${esc(title)}</strong><svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}">
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${pad}" stroke="#556" stroke-dasharray="4,4"/>
      ${drawLine(calData?.before, "#e69f00")}
      ${drawLine(calData?.after, "#009e73")}
      <text x="${w / 2}" y="${h - 6}" fill="#9fb0c3" font-size="10" text-anchor="middle">Mean Predicted Probability (Orange: Before, Green: After)</text>
    </svg></div>`;
  }

  function renderNav() {
    const nav = document.getElementById("nav-tabs");
    nav.innerHTML = PAGES.map((p) =>
      `<button data-page="${p.id}" class="${state.page === p.id ? "active" : ""}">${esc(p.label)}</button>`
    ).join("");
    nav.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.page = btn.getAttribute("data-page");
        render();
      });
    });
  }

  function renderOverview(runs, errors, statuses) {
    const cards = Object.entries(APPROACH_META).map(([app, meta]) => {
      const appRuns = runs.filter((r) => matchApproach(r.approach, app));
      const blocked = statuses.find((s) => matchApproach(s.approach, app) && s.state === "blocked");
      const running = statuses.find((s) => matchApproach(s.approach, app) && s.state === "running");
      let statusLabel = "not_started";
      if (blocked) statusLabel = "blocked";
      else if (running) statusLabel = "running";
      else if (appRuns.length) statusLabel = "complete";

      const pooled = appRuns.filter(isPooled).sort((a, b) => (b.overall?.accuracy?.value ?? 0) - (a.overall?.accuracy?.value ?? 0))[0];
      const cross = appRuns.filter((r) => !isPooled(r)).sort((a, b) => (a.overall?.accuracy?.value ?? 1) - (b.overall?.accuracy?.value ?? 1))[0];
      return `<div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong>${esc(meta.title)}</strong>
          <span class="badge ${statusLabel}">${esc(statusLabel)}</span>
        </div>
        <p style="color:#9fb0c3;font-size:0.85rem;">${esc(meta.desc)}</p>
        <div><strong>Runs:</strong> ${appRuns.length}</div>
        <div><strong>Best Pooled:</strong> ${pooled ? `${fmtPct(pooled.overall?.accuracy)} | AUC ${fmtAuc(pooled.overall?.roc_auc)}` : "—"}</div>
        <div><strong>Worst Cross-Site:</strong> ${cross ? `${fmtPct(cross.overall?.accuracy)} | AUC ${fmtAuc(cross.overall?.roc_auc)}` : "—"}</div>
        ${blocked ? `<div style="color:#ffd479;font-size:0.82rem;margin-top:0.4rem;">Blocker: ${esc(blocked.message)}</div>` : ""}
      </div>`;
    }).join("");

    const errCards = errors.map((e) => `<div class="card error">
      <strong>Rejected Run Manifest:</strong> <code>${esc(e.path)}</code><br>
      <span>${esc(e.error)}</span>
    </div>`).join("");

    const claims = claimCheckerFlags(runs);
    const claimHtml = claims.length ? `<div class="card" style="margin-top:1rem;border-color:#e69f00;">
      <strong>Claim Checker Alerts (${claims.length})</strong>
      <ul>${claims.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>
    </div>` : "";

    return `<div class="grid">${cards}</div>${errCards ? `<h3 style="margin-top:1.2rem;">Validation Errors</h3><div class="grid">${errCards}</div>` : ""}${claimHtml}`;
  }

  function renderLeaderboard(runs) {
    const filtered = runs.filter((r) => state.filterApproach === "all" || matchApproach(r.approach, state.filterApproach));
    const sorted = [...filtered].sort((a, b) => {
      const av = a.overall?.[state.sortCol]?.value ?? -1;
      const bv = b.overall?.[state.sortCol]?.value ?? -1;
      return state.sortDesc ? bv - av : av - bv;
    });

    const rows = sorted.map((r) => {
      const cross = worstCrossSite(runs, r.model);
      const contam = (r.flags?.contaminated_sources || []).length ? `<span class="badge warn">Contaminated</span>` : `<span class="badge pass">Clean</span>`;
      const checked = state.compareIds.includes(r.run_id) ? "checked" : "";
      return `<tr>
        <td><input type="checkbox" class="cmp-box" data-run="${esc(r.run_id)}" ${checked} aria-label="Compare ${esc(r.run_id)}"></td>
        <td><a href="#" class="run-link" data-run="${esc(r.run_id)}" style="color:#56b4e9;">${esc(r.run_id)}</a></td>
        <td>${esc(r.approach)}</td>
        <td>${esc(r.model)}</td>
        <td>${esc(r.scheme)}</td>
        <td>${fmtPct(r.overall?.accuracy)}</td>
        <td>${fmtAuc(r.overall?.roc_auc)}</td>
        <td>${cross ? `${fmtPct(cross.overall?.accuracy)} (${esc(cross.scheme)})` : "—"}</td>
        <td>${contam}</td>
      </tr>`;
    }).join("");

    return `<div class="controls">
      <label>Approach: <select id="flt-app">
        <option value="all">All</option>
        ${["a1", "a2", "a3", "a4", "a5"].map((a) => `<option value="${a}" ${state.filterApproach === a ? "selected" : ""}>${a}</option>`).join("")}
      </select></label>
      <button class="btn" id="btn-export-csv">Export CSV</button>
    </div>
    <table><thead><tr>
      <th>Cmp</th><th>Run ID</th><th>Approach</th><th>Model</th><th>Scheme</th>
      <th data-sort="accuracy">Accuracy</th><th data-sort="roc_auc">ROC-AUC</th>
      <th>Worst Cross-Site</th><th>Flags</th>
    </tr></thead><tbody>${rows || "<tr><td colspan='9'>No indexed runs yet.</td></tr>"}</tbody></table>`;
  }

  function renderApproachPage(app, runs) {
    const list = runs.filter((r) => matchApproach(r.approach, app));
    const meta = APPROACH_META[app];
    const details = state.index.run_details || {};
    const curveItems = list.slice(0, 5).map((r) => ({ run_id: r.run_id, roc: details[r.run_id]?.curves?.roc, pr: details[r.run_id]?.curves?.pr })).filter((x) => x.roc);

    const perSrcRows = list.map((r) => {
      const srcs = Object.entries(r.per_source || {}).map(([s, m]) => `${s}: ${fmtPct(m.accuracy)} (AUC ${fmtAuc(m.roc_auc)})`).join(" | ");
      return `<tr><td>${esc(r.run_id)}</td><td>${esc(r.model)}</td><td>${esc(r.scheme)}</td><td>${fmtPct(r.overall?.accuracy)}</td><td>${fmtAuc(r.overall?.roc_auc)}</td><td>${esc(srcs)}</td></tr>`;
    }).join("");

    return `<div class="card"><h2>${esc(meta.title)}</h2><p>${esc(meta.desc)}</p></div>
      <table><thead><tr><th>Run ID</th><th>Model</th><th>Scheme</th><th>Overall Acc</th><th>ROC-AUC</th><th>Per-Source Breakdown</th></tr></thead>
      <tbody>${perSrcRows || "<tr><td colspan='6'>No runs recorded for this approach yet.</td></tr>"}</tbody></table>
      ${curveItems.length ? `<div class="charts">${renderCurveSvg(curveItems, "roc", "ROC Curves")}${renderCurveSvg(curveItems, "pr", "Precision-Recall Curves")}</div>` : ""}`;
  }

  function renderSourceMatrix(runs) {
    const sources = ["shenzhen", "montgomery", "nih"];
    const header = sources.map((s) => `<th>${esc(s.toUpperCase())}</th>`).join("");
    const rows = runs.map((r) => {
      const cells = sources.map((s) => {
        const m = r.per_source?.[s];
        return `<td>${m ? `${fmtPct(m.accuracy)}<br><small>AUC ${fmtAuc(m.roc_auc)}</small>` : "—"}</td>`;
      }).join("");
      return `<tr><td><code>${esc(r.run_id)}</code></td><td>${esc(r.approach)}</td><td>${esc(r.scheme)}</td>${cells}</tr>`;
    }).join("");
    return `<div class="card"><h2>Source Matrix (Per-Source Accuracy & ROC-AUC with 95% CIs)</h2>
      <table><thead><tr><th>Run ID</th><th>Approach</th><th>Split</th>${header}</tr></thead>
      <tbody>${rows || "<tr><td colspan='6'>No runs available.</td></tr>"}</tbody></table></div>`;
  }

  function renderGap(runs) {
    const models = [...new Set(runs.map((r) => r.model))];
    const rows = models.map((m) => {
      const p = runs.filter((r) => r.model === m && isPooled(r)).sort((a, b) => (b.overall?.accuracy?.value ?? 0) - (a.overall?.accuracy?.value ?? 0))[0];
      const c = worstCrossSite(runs, m);
      const gap = p && c ? (((p.overall.accuracy.value - c.overall.accuracy.value) * 100).toFixed(2) + " pp") : "—";
      return `<tr><td>${esc(m)}</td><td>${p ? fmtPct(p.overall.accuracy) : "—"}</td><td>${c ? `${fmtPct(c.overall.accuracy)} (${esc(c.scheme)})` : "—"}</td><td><strong>${esc(gap)}</strong></td></tr>`;
    }).join("");
    return `<div class="card"><h2>Generalization Gap (Pooled vs. Leave-One-Source-Out)</h2>
      <table><thead><tr><th>Model</th><th>Best Pooled Accuracy</th><th>Worst Cross-Site Accuracy</th><th>Generalization Gap</th></tr></thead>
      <tbody>${rows || "<tr><td colspan='4'>No paired models available yet.</td></tr>"}</tbody></table></div>`;
  }

  function renderCalibration(runs) {
    const details = state.index.run_details || {};
    const first = runs.find((r) => details[r.run_id]?.calibration);
    const rows = runs.map((r) => {
      const d = details[r.run_id]?.metrics || r;
      const cal = d.calibration || {};
      const dr = d.threshold_drift || {};
      return `<tr><td><code>${esc(r.run_id)}</code></td><td>${cal.temperature ?? "—"}</td><td>${cal.ece_before ?? "—"} -> ${cal.ece_after ?? "—"}</td><td>${cal.brier_before ?? "—"} -> ${cal.brier_after ?? "—"}</td><td>Val ${(Number(dr.val_sensitivity || 0) * 100).toFixed(1)}% -> Test ${(Number(dr.test_sensitivity || 0) * 100).toFixed(1)}%</td></tr>`;
    }).join("");
    return `<table><thead><tr><th>Run ID</th><th>Temp</th><th>ECE (Before->After)</th><th>Brier (Before->After)</th><th>Sensitivity Drift</th></tr></thead><tbody>${rows}</tbody></table>
      ${first ? `<div class="charts">${renderCalibrationSvg(details[first.run_id].calibration, `Reliability Curve: ${first.run_id}`)}</div>` : ""}`;
  }

  function renderErrors(runs) {
    const details = state.index.run_details || {};
    const blocks = runs.map((r) => {
      const err = details[r.run_id]?.errors;
      if (!err) return "";
      const fps = (err.top_false_positives || []).slice(0, 5).map((x) => `${x.image_id} (${x.source}: ${x.prob})`).join("<br>");
      const fns = (err.top_false_negatives || []).slice(0, 5).map((x) => `${x.image_id} (${x.source}: ${x.prob})`).join("<br>");
      return `<div class="card"><strong>${esc(r.run_id)}</strong> (FP: ${err.false_positives_count}, FN: ${err.false_negatives_count})
        <div style="margin-top:0.5rem;"><strong>Top FPs:</strong><br>${fps || "None"}</div>
        <div style="margin-top:0.5rem;"><strong>Top FNs:</strong><br>${fns || "None"}</div>
      </div>`;
    }).join("");
    return `<div class="grid">${blocks || "<div class='card'>No error analysis files indexed yet.</div>"}</div>`;
  }

  function renderHealth() {
    const splits = state.index.splits || [];
    const rows = splits.map((s) => `<tr>
      <td>${esc(s.scheme)} (s${s.seed})</td>
      <td><code>${esc((s.split_hash || "").slice(0, 12))}...</code></td>
      <td>Train ${s.counts?.train?.total || 0} / Val ${s.counts?.val?.total || 0} / Test ${s.counts?.test?.total || 0}</td>
      <td><span class="badge ${s.validator?.passed ? "pass" : "fail"}">${s.validator?.passed ? "0 Overlap (PASS)" : "LEAK DETECTED"}</span></td>
    </tr>`).join("");
    return `<div class="card"><h2>Data & Splits Health</h2>
      <table><thead><tr><th>Split Scheme</th><th>Split Hash</th><th>Counts</th><th>Leakage Validator</th></tr></thead>
      <tbody>${rows || "<tr><td colspan='4'>No split_ref.json summaries loaded.</td></tr>"}</tbody></table></div>`;
  }

  function renderLive() {
    const statuses = state.index.statuses || [];
    const cards = statuses.map((s) => `<div class="card">
      <div style="display:flex;justify-content:space-between;"><strong>${esc(s.run_id)}</strong><span class="badge ${esc(s.state)}">${esc(s.state)}</span></div>
      <div>Epoch: ${s.epoch || 0} / ${s.epochs_total || 0} | Val AUC: ${s.val_auc ?? "—"} | Loss: ${s.train_loss ?? "—"}</div>
      <div style="color:#9fb0c3;font-size:0.82rem;">${esc(s.message || "")}</div>
    </div>`).join("");
    return `<div class="grid">${cards || "<div class='card'>No active or recorded run statuses.</div>"}</div>`;
  }

  function renderReproduce(runs) {
    const target = runs.find((r) => r.run_id === state.selectedRunId) || runs[0];
    if (!target) return `<div class="card">Select a run to inspect provenance and verify commands.</div>`;
    const det = (state.index.run_details || {})[target.run_id]?.metrics || target;
    const prov = det.provenance || {};
    const leak = det.split?.leakage_check || {};
    return `<div class="card">
      <h2>Verify & Reproduce: <code>${esc(target.run_id)}</code></h2>
      <p><span class="badge ${leak.passed ? "pass" : "fail"}">Leakage Validator: ${leak.passed ? "PASS (0 overlap)" : "FAIL"}</span>
      <span class="badge pass">Split Hash: ${esc((det.split?.split_hash || "").slice(0, 12))}</span>
      <span class="badge pass">Git Commit: ${esc(prov.git_commit || "unknown")}</span></p>
      <p><strong>Recompute Metrics Command:</strong></p>
      <pre>tb eval --run ${esc(target.path || `results/${target.approach}/${target.run_id}`)} --recompute</pre>
      <p><strong>Original Run Command:</strong></p>
      <pre>${esc(prov.command || `tb train --config configs/${target.run_id}.toml`)}</pre>
    </div>`;
  }

  function render() {
    renderNav();
    const root = document.getElementById("app-root");
    const runs = state.index.runs || [];
    const errors = state.index.errors || [];
    const statuses = state.index.statuses || [];

    let html = "";
    if (state.page === "overview") html = renderOverview(runs, errors, statuses);
    else if (state.page === "leaderboard") html = renderLeaderboard(runs);
    else if (["a1", "a2", "a3", "a4", "a5"].includes(state.page)) html = renderApproachPage(state.page, runs);
    else if (state.page === "matrix") html = renderSourceMatrix(runs);
    else if (state.page === "gap") html = renderGap(runs);
    else if (state.page === "calibration") html = renderCalibration(runs);
    else if (state.page === "errors") html = renderErrors(runs);
    else if (state.page === "health") html = renderHealth();
    else if (state.page === "live") html = renderLive();
    else if (state.page === "reproduce") html = renderReproduce(runs);

    root.innerHTML = html;
    bindEvents();
  }

  function bindEvents() {
    const flt = document.getElementById("flt-app");
    if (flt) {
      flt.addEventListener("change", () => { state.filterApproach = flt.value; render(); });
    }
    document.querySelectorAll("th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.getAttribute("data-sort");
        if (state.sortCol === col) state.sortDesc = !state.sortDesc;
        else { state.sortCol = col; state.sortDesc = true; }
        render();
      });
    });
    document.querySelectorAll(".run-link").forEach((a) => {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        state.selectedRunId = a.getAttribute("data-run");
        state.page = "reproduce";
        render();
      });
    });
    const expBtn = document.getElementById("btn-export-csv");
    if (expBtn) {
      expBtn.addEventListener("click", () => {
        const lines = ["run_id,approach,model,scheme,accuracy,roc_auc"];
        (state.index.runs || []).forEach((r) => {
          lines.push(`${r.run_id},${r.approach},${r.model},${r.scheme},${r.overall?.accuracy?.value ?? ""},${r.overall?.roc_auc?.value ?? ""}`);
        });
        const blob = new Blob([lines.join("\n")], { type: "text/csv" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "tb_leaderboard.csv";
        a.click();
      });
    }
  }

  async function loadData() {
    const embedded = document.getElementById("embedded-data");
    if (embedded && embedded.textContent.trim() !== "null") {
      try {
        state.index = JSON.parse(embedded.textContent);
        render();
        return;
      } catch (_err) {}
    }
    try {
      const resp = await fetch("/results/results_index.json");
      if (resp.ok) {
        state.index = await resp.json();
      }
    } catch (_err) {}
    render();
  }

  loadData();
  setInterval(async () => {
    if (state.page !== "live") return;
    try {
      const resp = await fetch("/results/results_index.json");
      if (resp.ok) {
        state.index = await resp.json();
        render();
      }
    } catch (_err) {}
  }, 10000);
})();
