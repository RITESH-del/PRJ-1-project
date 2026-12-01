/* Offline TB-Bench Platform reading results/results_index.json (Schema v1). */
(function () {
  "use strict";

  const PAGES = [
    { id: "overview", label: "Overview & Architecture" },
    { id: "methodology", label: "Methodology & Metrics" },
    { id: "approaches", label: "Approaches (A1–A5)" },
    { id: "leaderboard", label: "173-Run Explorer & Matrix" },
    { id: "calibration", label: "Calibration & Error Audit" },
    { id: "reproduce", label: "Splits & Reproducibility" },
  ];

  const APPROACH_META = {
    a1: {
      title: "Approach 1: Pooled Multi-Source Upper Bound",
      short: "A1: Pooled",
      desc: "70/15/15 patient-grouped stratified split across NIH (Belarus TB + NIH Normal), Shenzhen, and Montgomery. Quantifies in-distribution capacity across CNN and ViT families, fine-tuning depths, losses, scanner augmentations, Optuna HPO, and 5-seed variance.",
      protocol: "Optimizer: AdamW + Linear Warmup + Cosine Annealing | Checkpoint Selection: Val ROC-AUC | Thresholding: Val Youden J & Sens95",
      takeaway: "Pooled accuracy exceeds 95% (up to 98.30% / 0.9985 AUC), yet 37/38 pooled runs fall below 90% on smaller hospitals (Shenzhen/Montgomery), demonstrating NIH cohort dominance (89.7%).",
    },
    a2: {
      title: "Approach 2: Leave-One-Source-Out (LOSO) Domain Adaptation",
      short: "A2: LOSO",
      desc: "Trains on K-1 hospitals and evaluates on the strictly held-out unseen target site (Shenzhen n=662, Montgomery n=138, NIH n=7,000; private N/A). Evaluates DANN, GroupDRO, MixStyle StyleRand, Test-Time BN-Adapt, CLAHE+Scanner, and Intensity Standardization.",
      protocol: "Rotations: loso_shenzhen, loso_montgomery, loso_nih | Uncontaminated baselines: convnextt / biomedclip / xrv_chex | Flagged on NIH: xrv/densenet121-res224-all (CONTAM:nih)",
      takeaway: "Feature style randomization (xrv_dn121_style_rand) achieves best worst-source accuracy (72.66%), but site shift causes severe sensitivity & calibration drift when locking thresholds on source validation splits.",
    },
    a3: {
      title: "Approach 3: Chest X-Ray & Biomedical Foundation Encoders",
      short: "A3: Foundation",
      desc: "Benchmarks domain-specific medical encoders (BiomedCLIP, XRV DenseNet121 CheX/PC/All) against general vision controls (DINOv2-Small, OpenCLIP ViT-B-32) via zero-shot text prompting, linear probing, partial last-2, and full fine-tuning.",
      protocol: "Audited blockers: MedSigLIP-448 (gated, no HF_TOKEN), Ark+ & CheXFound (form/GDrive overlap) | Geometry: 600-point 2D UMAP silhouettes | Zero-shot: 5 clinical prompt templates",
      takeaway: "Zero-shot BiomedCLIP achieves the top clean unseen cross-site ROC-AUC (0.9240 NIH, 0.8877 Montgomery) and highest disease-vs-source UMAP separation (+0.4720 vs -0.0303 source).",
    },
    a4: {
      title: "Approach 4: Privileged Structured Clinical Supervision",
      short: "A4: Privileged Text",
      desc: "Uses training-only auxiliary supervision from non-leaking structured patient demographics (age, sex) on the 800-scan covered subset (Shenzhen + Montgomery). Strictly excludes leaky findings columns and performs zero-text image-only test inference.",
      protocol: "Covered cohort: N=800 (Shenzhen 662 + Montgomery 138; NIH excluded without imputation) | Strict Guard: LEAKY_TOKENS assertion & predict_image_only()",
      takeaway: "Paired bootstrap confirms demographic auxiliary alignment yields negligible pooled delta (+0.0012 AUC, n.s.) and zero benefit under cross-site LOSO shifts (-0.0036 Shenzhen, -0.0013 Montgomery).",
    },
    a5: {
      title: "Approach 5: Ensembles, Stacking & Representation GBDT",
      short: "A5: Ensembles",
      desc: "Builds E1-E6 combinations strictly from saved validation/test predictions.csv and uncontaminated frozen feature caches without retraining backbones, measuring member Pearson diversity, disagreement rates, and paired bootstrap significance.",
      protocol: "E1 Simple Avg | E2 Val-Weighted | E3 Rank Avg | E4 Logistic Stacking | E5 XGBoost on clean embeddings | E6 Cross-Technique LOSO Blend",
      takeaway: "Pooled stacking (E4: 98.12% / 0.9984 AUC) delivers statistically significant AUC gains over the best validation member; on LOSO, ensembling cuts calibration ECE (to 0.028 on NIH E3) and reduces variance.",
    },
  };

  const SOURCE_COLORS = {
    nih: "#56b4e9",
    shenzhen: "#e69f00",
    montgomery: "#009e73",
  };

  let state = {
    page: "overview",
    subApproach: "a1",
    index: { runs: [], errors: [], statuses: [], splits: [], summaries: {}, run_details: {} },
    sortCol: "roc_auc",
    sortDesc: true,
    filterApproach: "all",
    filterScheme: "all",
    cleanOnly: false,
    searchQuery: "",
    compareIds: [],
    selectedRunId: null,
    umapEncoder: "biomedclip",
    umapColorBy: "label",
    a5SelectedRun: null,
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

  function fmtScalar(val, digits = 4) {
    if (val == null || Number.isNaN(Number(val))) return "—";
    return Number(val).toFixed(digits);
  }

  function matchApproach(runApp, tabKey) {
    const s = String(runApp || "");
    return s === tabKey || s.startsWith(tabKey + "_");
  }

  function getScheme(run) {
    return String(run.scheme || run.split?.scheme || "");
  }

  function isPooled(run) {
    return getScheme(run).startsWith("pooled");
  }

  function isContaminatedOnTest(run) {
    const contam = new Set(run.flags?.contaminated_sources || []);
    const tsrcs = run.test_sources || Object.keys(run.per_source || {});
    return tsrcs.some((s) => contam.has(s));
  }

  function heatClass(acc) {
    if (acc == null) return "";
    if (acc >= 0.9) return "heat-hi";
    if (acc >= 0.75) return "heat-mid";
    return "heat-lo";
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
    const pooledSub90 = runs.filter((r) => isPooled(r) && Object.values(r.per_source || {}).some((m) => (m.accuracy?.value ?? 1) < 0.9));
    if (pooledSub90.length > 0) {
      flags.push(`Cohort Inequality Alert: ${pooledSub90.length} pooled run(s) score >=90% overall while dropping <90% on smaller hospitals (Montgomery or Shenzhen) due to NIH volume dominance (7,000/7,800 scans).`);
    }
    const contamRuns = runs.filter(isContaminatedOnTest);
    if (contamRuns.length > 0) {
      flags.push(`Pretraining Overlap Disclosure: ${contamRuns.length} run(s) carry CONTAM:nih flags because torchxrayvision densenet121-res224-all includes NIH ChestX-ray14 during upstream pretraining; excluded from clean cross-site claims.`);
    }
    const emptySources = runs.filter((r) => !r.per_source || Object.keys(r.per_source).length === 0);
    emptySources.forEach((r) => flags.push(`Schema Alert: Run ${r.run_id} is missing mandatory per_source breakdown.`));
    return flags;
  }

  function renderCurveSvg(curvesList, kind, title) {
    const colors = ["#56b4e9", "#e69f00", "#009e73", "#cc79a7", "#d55e00"];
    const w = 420, h = 250, pad = 38;
    let paths = "";
    const legendItems = [];
    curvesList.forEach((item, idx) => {
      const pts = item[kind];
      if (!pts) return;
      const xs = kind === "roc" ? pts.fpr : pts.recall;
      const ys = kind === "roc" ? pts.tpr : pts.precision;
      if (!xs || !xs.length) return;
      const col = colors[idx % colors.length];
      const d = xs.map((x, i) => {
        const px = pad + x * (w - 2 * pad);
        const py = h - pad - ys[i] * (h - 2 * pad);
        return `${i === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
      }).join(" ");
      paths += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2.1"><title>${esc(item.run_id)}</title></path>`;
      legendItems.push(`<span><i class="legend-dot" style="background:${col}"></i><code>${esc(item.run_id)}</code></span>`);
    });
    const diag = kind === "roc"
      ? `<line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${pad}" stroke="#3e5068" stroke-dasharray="4,4"/>`
      : "";
    return `<div class="card">
      <strong>${esc(title)}</strong>
      <svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}">
        <rect x="${pad}" y="${pad}" width="${w - 2 * pad}" height="${h - 2 * pad}" fill="none" stroke="#2e3b4e"/>
        ${diag}${paths}
        <text x="${pad}" y="${h - 20}" fill="#9fb0c3" font-size="9">0.0</text>
        <text x="${w - pad}" y="${h - 20}" fill="#9fb0c3" font-size="9" text-anchor="end">1.0</text>
        <text x="${pad - 6}" y="${pad + 4}" fill="#9fb0c3" font-size="9" text-anchor="end">1.0</text>
        <text x="${w / 2}" y="${h - 6}" fill="#9fb0c3" font-size="10" text-anchor="middle">${kind === "roc" ? "False Positive Rate (1 - Specificity)" : "Recall (Sensitivity)"}</text>
        <text x="13" y="${h / 2}" fill="#9fb0c3" font-size="10" transform="rotate(-90 13 ${h / 2})" text-anchor="middle">${kind === "roc" ? "True Positive Rate (Sensitivity)" : "Precision (PPV)"}</text>
      </svg>
      <div class="legend-row">${legendItems.join("")}</div>
    </div>`;
  }

  function renderCalibrationSvg(calData, title) {
    const w = 420, h = 250, pad = 38;
    const drawLine = (bins, color) => {
      const valid = (bins || []).filter((b) => b.count > 0);
      if (!valid.length) return "";
      const pts = valid.map((b) => ({
        x: pad + b.mean_prob * (w - 2 * pad),
        y: h - pad - b.empirical_pos * (h - 2 * pad),
        b,
      }));
      const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
      const dots = pts.map((p) => `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.2" fill="${color}"><title>Bin n=${p.b.count}, pred=${p.b.mean_prob.toFixed(2)}, emp=${p.b.empirical_pos.toFixed(2)}</title></circle>`).join("");
      return `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.2"/>${dots}`;
    };
    return `<div class="card">
      <strong>${esc(title)}</strong>
      <svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}">
        <rect x="${pad}" y="${pad}" width="${w - 2 * pad}" height="${h - 2 * pad}" fill="none" stroke="#2e3b4e"/>
        <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${pad}" stroke="#516278" stroke-dasharray="4,4"/>
        ${drawLine(calData?.before, "#e69f00")}
        ${drawLine(calData?.after, "#009e73")}
        <text x="${w / 2}" y="${h - 6}" fill="#9fb0c3" font-size="10" text-anchor="middle">Mean Predicted Probability</text>
        <text x="13" y="${h / 2}" fill="#9fb0c3" font-size="10" transform="rotate(-90 13 ${h / 2})" text-anchor="middle">Empirical TB Fraction</text>
      </svg>
      <div class="legend-row">
        <span><i class="legend-dot" style="background:#e69f00"></i>Raw Logits (Uncalibrated)</span>
        <span><i class="legend-dot" style="background:#009e73"></i>Temperature-Scaled (Val T)</span>
        <span><i class="legend-dot" style="background:#516278"></i>Perfect Calibration Diagonal</span>
      </div>
    </div>`;
  }

  function renderPipelineDiagramSvg() {
    const stages = [
      { x: 14, w: 170, title: "1. Raw Cohorts", l1: "7,800 Scans (3 ZIPs)", l2: "NIH/Belarus · SZ · MC", col: "#56b4e9" },
      { x: 204, w: 175, title: "2. Dedup & Patient", l1: "Belarus P*C*X* Regex", l2: "64-bit pHash + dHash", col: "#009e73" },
      { x: 399, w: 175, title: "3. Zero-Leak Splits", l1: "Pooled s42..s46 + LOSO", l2: "A4 N=800 Text Subset", col: "#cc79a7" },
      { x: 594, w: 180, title: "4. 5 Approaches", l1: "CNN · ViT · XRV · VLM", l2: "DA · PrivText · E1–E6", col: "#e69f00" },
      { x: 794, w: 185, title: "5. Eval Harness", l1: "Val-Only Temp Scaling", l2: "Cluster Bootstrap 95% CI", col: "#56b4e9" },
    ];
    const boxes = stages.map((st, idx) => {
      const arrow = idx < stages.length - 1
        ? `<line x1="${st.x + st.w}" y1="65" x2="${stages[idx + 1].x - 4}" y2="65" stroke="#56b4e9" stroke-width="2" marker-end="url(#arrow)" />`
        : "";
      return `<g>
        <rect x="${st.x}" y="18" width="${st.w}" height="94" rx="7" fill="#18202a" stroke="${st.col}" stroke-width="1.5"/>
        <text x="${st.x + 12}" y="40" fill="${st.col}" font-size="11.5" font-weight="700">${esc(st.title)}</text>
        <text x="${st.x + 12}" y="66" fill="#f0f4f8" font-size="11">${esc(st.l1)}</text>
        <text x="${st.x + 12}" y="88" fill="#9fb0c3" font-size="10">${esc(st.l2)}</text>
      </g>${arrow}`;
    }).join("");
    return `<svg class="diagram" viewBox="0 0 995 130" role="img" aria-label="End-to-end leak-free evaluation workflow diagram">
      <defs><marker id="arrow" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#56b4e9"/></marker></defs>
      ${boxes}
    </svg>`;
  }

  function renderPooledVsLosoSvg(runs) {
    const models = [...new Set(runs.map((r) => r.model))];
    const pairs = models.map((m) => {
      const p = runs.filter((r) => r.model === m && isPooled(r)).sort((a, b) => (b.overall?.roc_auc?.value ?? 0) - (a.overall?.roc_auc?.value ?? 0))[0];
      const cList = runs.filter((r) => r.model === m && !isPooled(r) && !isContaminatedOnTest(r));
      const cBest = cList.sort((a, b) => (b.overall?.roc_auc?.value ?? 0) - (a.overall?.roc_auc?.value ?? 0))[0];
      return p && cBest ? { model: m, pooledAuc: p.overall?.roc_auc?.value ?? 0, losoAuc: cBest.overall?.roc_auc?.value ?? 0, scheme: getScheme(cBest) } : null;
    }).filter(Boolean).slice(0, 7);

    if (!pairs.length) return "";
    const w = 680, rowH = 34, h = 44 + pairs.length * rowH, left = 215, right = 45;
    const barW = w - left - right;
    const rows = pairs.map((d, idx) => {
      const y = 24 + idx * rowH;
      const wp = d.pooledAuc * barW;
      const wc = d.losoAuc * barW;
      return `<g>
        <text x="${left - 8}" y="${y + 13}" fill="#f0f4f8" font-size="10.5" text-anchor="end">${esc(d.model)}</text>
        <rect x="${left}" y="${y}" width="${wp.toFixed(1)}" height="10" rx="2" fill="#56b4e9"><title>Pooled AUC: ${d.pooledAuc.toFixed(4)}</title></rect>
        <text x="${(left + wp + 5).toFixed(1)}" y="${y + 9}" fill="#8ad6ff" font-size="9.5">${d.pooledAuc.toFixed(3)}</text>
        <rect x="${left}" y="${y + 12}" width="${wc.toFixed(1)}" height="10" rx="2" fill="#e69f00"><title>Best Clean LOSO AUC (${esc(d.scheme)}): ${d.losoAuc.toFixed(4)}</title></rect>
        <text x="${(left + wc + 5).toFixed(1)}" y="${y + 21}" fill="#ffd479" font-size="9.5">${d.losoAuc.toFixed(3)}</text>
      </g>`;
    }).join("");
    return `<div class="card">
      <strong>In-Distribution (Pooled) vs. Best Clean Unseen Cross-Site (LOSO) ROC-AUC by Backbone</strong>
      <svg class="chart" style="height:${Math.max(200, h)}px;" viewBox="0 0 ${w} ${h}" role="img" aria-label="Comparison of pooled versus clean LOSO ROC-AUC across model architectures">
        ${rows}
      </svg>
      <div class="legend-row">
        <span><i class="legend-dot" style="background:#56b4e9"></i>Best Pooled ROC-AUC</span>
        <span><i class="legend-dot" style="background:#e69f00"></i>Best Uncontaminated LOSO ROC-AUC</span>
      </div>
    </div>`;
  }

  function renderNav() {
    const nav = document.getElementById("nav-tabs");
    nav.innerHTML = PAGES.map((p) =>
      `<button role="tab" aria-selected="${state.page === p.id}" data-page="${p.id}" class="${state.page === p.id ? "active" : ""}">${esc(p.label)}</button>`
    ).join("");
    nav.querySelectorAll("button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.page = btn.getAttribute("data-page");
        render();
      });
    });
  }

  function renderOverview(runs, errors, statuses) {
    const summaries = state.index.summaries || {};
    const pooledRuns = runs.filter(isPooled).sort((a, b) => (b.overall?.roc_auc?.value ?? 0) - (a.overall?.roc_auc?.value ?? 0));
    const cleanLosoRuns = runs.filter((r) => !isPooled(r) && !isContaminatedOnTest(r)).sort((a, b) => (b.overall?.roc_auc?.value ?? 0) - (a.overall?.roc_auc?.value ?? 0));
    const bestPooled = pooledRuns[0];
    const bestCleanLoso = cleanLosoRuns[0];
    const a2s = summaries.a2_summary || {};
    const penalty = bestPooled && bestCleanLoso
      ? (((bestPooled.overall?.accuracy?.value ?? 0) - (bestCleanLoso.overall?.accuracy?.value ?? 0)) * 100).toFixed(2) + " pp"
      : "—";

    const kpis = `<div class="kpi-grid">
      <div class="kpi-card ok">
        <div class="kpi-label">Validated Experimental Runs</div>
        <div class="kpi-value">${runs.length}</div>
        <div class="kpi-sub">Schema errors: ${errors.length} | Zero split leakage</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Pooled Upper Bound</div>
        <div class="kpi-value">${bestPooled ? ((bestPooled.overall?.accuracy?.value ?? 0) * 100).toFixed(2) + "%" : "—"}</div>
        <div class="kpi-sub">${bestPooled ? `${esc(bestPooled.run_id)} · AUC ${fmtAuc(bestPooled.overall?.roc_auc)}` : "No pooled run"}</div>
      </div>
      <div class="kpi-card warn">
        <div class="kpi-label">Best Clean Unseen Cross-Site</div>
        <div class="kpi-value">${bestCleanLoso ? ((bestCleanLoso.overall?.accuracy?.value ?? 0) * 100).toFixed(2) + "%" : "—"}</div>
        <div class="kpi-sub">${bestCleanLoso ? `${esc(bestCleanLoso.run_id)} · AUC ${fmtAuc(bestCleanLoso.overall?.roc_auc)}` : "No LOSO run"}</div>
      </div>
      <div class="kpi-card purple">
        <div class="kpi-label">A2 Worst-Source DA Champion</div>
        <div class="kpi-value">${a2s.best_worst_source_acc != null ? (a2s.best_worst_source_acc * 100).toFixed(2) + "%" : "—"}</div>
        <div class="kpi-sub">${esc(a2s.best_worst_source_combo || "Awaiting A2 summary")}</div>
      </div>
      <div class="kpi-card bad">
        <div class="kpi-label">Domain Generalization Gap</div>
        <div class="kpi-value">${esc(penalty)}</div>
        <div class="kpi-sub">Accuracy drop from mixed pooled to best clean LOSO</div>
      </div>
    </div>`;

    const cards = Object.entries(APPROACH_META).map(([app, meta]) => {
      const appRuns = runs.filter((r) => matchApproach(r.approach, app));
      const blocked = statuses.find((s) => matchApproach(s.approach, app) && s.state === "blocked");
      const running = statuses.find((s) => matchApproach(s.approach, app) && s.state === "running");
      let statusLabel = "not_started";
      if (blocked) statusLabel = "blocked";
      else if (running) statusLabel = "running";
      else if (appRuns.length) statusLabel = "complete";

      const pooled = appRuns.filter(isPooled).sort((a, b) => (b.overall?.accuracy?.value ?? 0) - (a.overall?.accuracy?.value ?? 0))[0];
      const crossBest = appRuns.filter((r) => !isPooled(r) && !isContaminatedOnTest(r)).sort((a, b) => (b.overall?.roc_auc?.value ?? 0) - (a.overall?.roc_auc?.value ?? 0))[0];
      const crossWorst = appRuns.filter((r) => !isPooled(r)).sort((a, b) => (a.overall?.accuracy?.value ?? 1) - (b.overall?.accuracy?.value ?? 1))[0];
      return `<div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;">
          <strong>${esc(meta.title)}</strong>
          <span class="badge ${statusLabel}">${esc(statusLabel)} (${appRuns.length})</span>
        </div>
        <p style="color:var(--muted);font-size:0.84rem;margin:0.45rem 0;">${esc(meta.desc)}</p>
        <div style="font-size:0.83rem;"><strong>Best Pooled:</strong> <span class="num">${pooled ? `${fmtPct(pooled.overall?.accuracy)} | AUC ${fmtAuc(pooled.overall?.roc_auc)}` : "—"}</span></div>
        <div style="font-size:0.83rem;"><strong>Best Clean Cross-Site:</strong> <span class="num">${crossBest ? `${fmtPct(crossBest.overall?.accuracy)} | AUC ${fmtAuc(crossBest.overall?.roc_auc)} (${esc(getScheme(crossBest))})` : "—"}</span></div>
        <div style="font-size:0.83rem;"><strong>Lowest Cross-Site:</strong> <span class="num">${crossWorst ? `${fmtPct(crossWorst.overall?.accuracy)} (${esc(getScheme(crossWorst))})` : "—"}</span></div>
        <div style="margin-top:0.55rem;"><button class="btn open-app-btn" data-app="${esc(app)}">Inspect ${esc(meta.short)} Details</button></div>
      </div>`;
    }).join("");

    const errCards = errors.map((e) => `<div class="card error">
      <strong>Rejected Run Manifest:</strong> <code>${esc(e.path)}</code><br>
      <span>${esc(e.error)}</span>
    </div>`).join("");

    const claims = claimCheckerFlags(runs);
    const claimHtml = claims.length ? `<div class="card warn-card">
      <strong>Automated Claim Checker &amp; Honesty Audit (${claims.length} Notice${claims.length === 1 ? "" : "s"})</strong>
      <ul style="margin:0.45rem 0 0;padding-left:1.25rem;font-size:0.85rem;">${claims.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>
    </div>` : "";

    return `${kpis}
      <div class="card">
        <h2>End-to-End Experimental Workflow Architecture</h2>
        ${renderPipelineDiagramSvg()}
      </div>
      ${renderPooledVsLosoSvg(runs)}
      <h2 style="margin-top:1.1rem;">Five-Approach Experimental Matrix</h2>
      <div class="grid">${cards}</div>
      ${errCards ? `<h2 style="margin-top:1.2rem;">Rejected / Malformed Artifacts</h2><div class="grid">${errCards}</div>` : ""}
      <div style="margin-top:1rem;">${claimHtml}</div>`;
  }

  function renderMethodology() {
    return `<div class="card method-card">
        <h2>1. Multi-Center Cohort Provenance &amp; Confounder Disclosure</h2>
        <p>All 173 validated experiments derive from a canonical lossless 518x518 non-CLAHE dataset (<code>data/v2/manifest.parquet</code>, <strong>7,800 images</strong>) assembled from three immutable public ZIP archives under <code>data/raw/</code>:</p>
        <div class="table-wrap"><table>
          <thead><tr><th>Source Cohort</th><th>N Scans</th><th>Patient Grouping Rule</th><th>Class Composition &amp; Confounder Risk</th></tr></thead>
          <tbody>
            <tr><td><strong>NIH / Belarus NIAID (<code>nih.zip</code>)</strong></td><td class="num">7,000 (89.7%)</td><td><code>nih:&lt;8digits&gt;</code> &amp; <code>belarus:P&lt;id&gt;</code> via regex <code>^(?P&lt;patient&gt;P\\d+)C\\d+X\\d+$</code></td><td>3,500 NIH Normal + 3,500 Belarus TB. Pairing normal US scans with positive Belarus scans creates scanner/site confounding inside pooled training.</td></tr>
            <tr><td><strong>Shenzhen No. 3 Hospital (<code>shenzen.zip</code>)</strong></td><td class="num">662 (8.5%)</td><td><code>shenzhen:CHNCXR_XXXX</code> (1 scan per patient)</td><td>Balanced TB &amp; Normal from Guangdong province; structured <code>age</code> &amp; <code>sex</code> available (662 rows); free-text <code>findings</code> strictly quarantined.</td></tr>
            <tr><td><strong>Montgomery County (<code>mont_139.zip</code>)</strong></td><td class="num">138 (1.8%)</td><td><code>montgomery:MCUCXR_XXXX</code> + longitudinal follow-up linking (135 unique patients)</td><td>58 TB / 80 Normal (USA); small test fold size (n=138 LOSO, ~20 pooled) yields wider confidence intervals; structured <code>age</code> &amp; <code>sex</code> available.</td></tr>
            <tr><td><strong>External Private Set</strong></td><td class="num">0</td><td>None on disk (<code>Decision 002</code>)</td><td>Marked explicitly N/A (not fabricated or synthesized).</td></tr>
          </tbody>
        </table></div>
      </div>

      <div class="grid-2" style="margin-top:1rem;">
        <div class="card method-card">
          <h2>2. Radiographic Preprocessing &amp; Deduplication Pipeline</h2>
          <ol style="padding-left:1.25rem;font-size:0.86rem;margin:0.4rem 0;">
            <li><strong>Perceptual &amp; Exact Hashing:</strong> Vectorized 64-bit DCT pHash + 64-bit dHash union-find clustering links near-duplicates alongside patient IDs into unified <code>split_group</code> keys verified for zero train/val/test overlap.</li>
            <li><strong>ROI Bounding &amp; Resolution:</strong> Active thoracic bounding crop padded symmetrically to square aspect ratio and resized to <code>518x518</code> uint8 (and dynamically scaled per backbone e.g. <code>224x224</code> for XRV/ConvNeXt/OpenCLIP).</li>
            <li><strong>3-Channel Radiomic Tensor:</strong> Channel 0: CLAHE contrast-normalized lung field; Channel 1: threshold+morphology isolated pulmonary parenchyma; Channel 2: Gaussian high-pass residual highlighting cavitary edges and infiltrates. Normalized via fixed training statistics.</li>
          </ol>
        </div>

        <div class="card method-card">
          <h2>3. Optimization, Domain Adaptation &amp; Regularization</h2>
          <ul style="padding-left:1.25rem;font-size:0.86rem;margin:0.4rem 0;">
            <li><strong>Training Schedule:</strong> AdamW with linear warmup followed by cosine decay, deterministic per-sample RNG seeds, weighted cross-entropy / focal / label smoothing losses, and validation ROC-AUC early stopping.</li>
            <li><strong>DANN (Domain Adversarial):</strong> Gradient Reversal Layer penalizes domain classifier accuracy over hospital logits to encourage scanner-invariant features.</li>
            <li><strong>GroupDRO:</strong> Exponentiated-gradient step updates weights over source cohorts to minimize worst-group risk.</li>
            <li><strong>StyleRand (MixStyle):</strong> Perturbs intermediate CNN/ViT channel statistics across training instances to break scanner intensity shortcuts.</li>
            <li><strong>BN-Adapt:</strong> Adapts BatchNorm running mean/variance without labels using target-site mini-batches.</li>
          </ul>
        </div>
      </div>

      <div class="card method-card" style="margin-top:1rem;">
        <h2>4. Evaluation Harness &amp; Statistical Calibration Equations</h2>
        <div class="grid">
          <div>
            <h3>Temperature Scaling &amp; ECE</h3>
            <div class="math-block">p_cal = sigmoid(z / T*) &nbsp; where T* = argmin_T NLL_val(z / T)</div>
            <p style="font-size:0.83rem;color:var(--muted);">Fitted strictly on the validation split (enforced by <code>assert_no_test_leakage()</code>). Expected Calibration Error (ECE) partitions predictions into confidence bins and measures weighted |acc(b) - conf(b)|.</p>
          </div>
          <div>
            <h3>Validation-Locked Thresholds</h3>
            <div class="math-block">Youden J: tau* = argmax_tau (Sens_val(tau) + Spec_val(tau) - 1)</div>
            <p style="font-size:0.83rem;color:var(--muted);"><code>sens95</code> selects the highest threshold maintaining &ge;95% sensitivity on validation. Comparing validation vs test sensitivity quantifies operational threshold drift across hospitals.</p>
          </div>
          <div>
            <h3>Patient-Clustered Bootstrap 95% CI</h3>
            <div class="math-block">CI_95 = [Quantile_2.5(theta*), Quantile_97.5(theta*)]</div>
            <p style="font-size:0.83rem;color:var(--muted);">Resamples at the <em>patient</em> level (200–300 replicates) rather than scan level so longitudinal/paired exams never artificially narrow confidence intervals. Paired bootstrap evaluates Ensemble &Delta;AUC vs best single member.</p>
          </div>
        </div>
      </div>`;
  }

  function renderA1Panel(runs) {
    const a1Runs = runs.filter((r) => matchApproach(r.approach, "a1"));
    const sum = state.index.summaries?.a1_summary || {};
    const optuna = state.index.summaries?.optuna_studies || {};
    const details = state.index.run_details || {};

    const seedRows = Object.entries(sum.seed_aggregates || {}).map(([name, obj]) =>
      `<tr><td><code>${esc(name)}</code></td><td class="num">${obj.n_seeds}</td><td class="num">${(obj.acc_mean * 100).toFixed(2)}% &plusmn; ${(obj.acc_std * 100).toFixed(2)}%</td></tr>`
    ).join("");

    const optRows = Object.entries(optuna).map(([k, v]) =>
      `<tr><td><code>${esc(v.model_name || k)}</code></td><td class="num">${v.n_trials} x ${v.max_epochs_per_trial} ep</td><td class="num">${fmtScalar(v.best_val_auc)}</td><td><code>${esc(JSON.stringify(v.best_params))}</code></td><td><span class="badge pass">${esc(v.evaluation_split)}</span></td></tr>`
    ).join("");

    // 5-seed bar + error bar SVG
    const seedEntries = Object.entries(sum.seed_aggregates || {});
    let seedSvg = "";
    if (seedEntries.length) {
      const w = 440, h = 210, pad = 42;
      const bars = seedEntries.map(([name, obj], idx) => {
        const y = 30 + idx * 52;
        const mean = obj.acc_mean || 0;
        const std = obj.acc_std || 0;
        const scale = (v) => pad + Math.max(0, (v - 0.85) / 0.15) * (w - pad - 30);
        const xm = scale(mean);
        const x1 = scale(mean - std);
        const x2 = scale(Math.min(1.0, mean + std));
        return `<text x="${pad}" y="${y}" fill="#f0f4f8" font-size="11">${esc(name)} (${(mean * 100).toFixed(2)}% &plusmn; ${(std * 100).toFixed(2)}%)</text>
          <rect x="${pad}" y="${y + 7}" width="${(xm - pad).toFixed(1)}" height="14" rx="3" fill="#56b4e9"/>
          <line x1="${x1.toFixed(1)}" y1="${y + 14}" x2="${x2.toFixed(1)}" y2="${y + 14}" stroke="#ffd479" stroke-width="2.2"/>
          <line x1="${x1.toFixed(1)}" y1="${y + 10}" x2="${x1.toFixed(1)}" y2="${y + 18}" stroke="#ffd479" stroke-width="2"/>
          <line x1="${x2.toFixed(1)}" y1="${y + 10}" x2="${x2.toFixed(1)}" y2="${y + 18}" stroke="#ffd479" stroke-width="2"/>`;
      }).join("");
      seedSvg = `<div class="card"><strong>5-Seed Accuracy Stability (Mean &plusmn; Std Across s42–s46; 85%–100% Scale)</strong>
        <svg class="chart" style="height:210px;" viewBox="0 0 ${w} ${h}" role="img" aria-label="Approach 1 five-seed accuracy mean and standard deviation">${bars}</svg>
      </div>`;
    }

    const curveItems = [...a1Runs].sort((a, b) => (b.overall?.roc_auc?.value ?? 0) - (a.overall?.roc_auc?.value ?? 0)).slice(0, 5)
      .map((r) => ({ run_id: r.run_id, roc: details[r.run_id]?.curves?.roc, pr: details[r.run_id]?.curves?.pr }))
      .filter((x) => x.roc);

    return `<div class="card insight-card">
      <strong>Approach 1 Research Finding:</strong> Peak pooled discrimination reaches <strong>${sum.best_accuracy != null ? (sum.best_accuracy * 100).toFixed(2) + "%" : "—"}</strong> accuracy / <strong>${fmtScalar(sum.best_roc_auc)}</strong> ROC-AUC (<code>${esc(sum.best_run_id || "")}</code>). However, only 1 of 38 runs achieves &ge;90% across all three cohorts simultaneously because mixed training is dominated by NIH+Belarus (89.7% of scans).
    </div>
    <div class="grid-2">
      ${seedSvg}
      ${curveItems.length ? renderCurveSvg(curveItems, "roc", "Top-5 Pooled ROC Curves") : ""}
    </div>
    ${optRows ? `<div class="card" style="margin-top:1rem;"><h3>Validation-Only Optuna HPO Studies (Zero Test-Split Access)</h3>
      <div class="table-wrap"><table><thead><tr><th>Backbone</th><th>Budget</th><th>Best Val AUC</th><th>Best Hyperparameters</th><th>Split Guard</th></tr></thead><tbody>${optRows}</tbody></table></div></div>` : ""}
    ${seedRows ? `<div class="card"><h3>Five-Seed Reproducibility Aggregates</h3>
      <div class="table-wrap"><table><thead><tr><th>Configuration</th><th>Seeds</th><th>Accuracy (Mean &plusmn; Std)</th></tr></thead><tbody>${seedRows}</tbody></table></div></div>` : ""}`;
  }

  function renderA2Panel(runs) {
    const a2s = state.index.summaries?.a2_summary || {};
    const techSum = a2s.technique_summary || {};
    const rotations = ["shenzhen", "montgomery", "nih"];

    const techRows = Object.entries(techSum)
      .sort((a, b) => (b[1].worst_source_acc ?? 0) - (a[1].worst_source_acc ?? 0))
      .map(([combo, obj]) => {
        const rots = obj.rotations || {};
        const cells = rotations.map((rot) => {
          const val = rots[rot];
          const isNihContam = rot === "nih" && combo.startsWith("xrv_dn121");
          return `<td class="num ${heatClass(val)}">${val != null ? (val * 100).toFixed(2) + "%" : "N/A"}${isNihContam ? ' <span class="badge warn">CONTAM:nih</span>' : ""}</td>`;
        }).join("");
        return `<tr><td><code>${esc(combo)}</code></td>${cells}<td class="num"><strong>${obj.worst_source_acc != null ? (obj.worst_source_acc * 100).toFixed(2) + "%" : "—"}</strong></td><td class="num">${obj.mean_acc != null ? (obj.mean_acc * 100).toFixed(2) + "%" : "—"}</td></tr>`;
      }).join("");

    // Threshold drift visualization on top clean LOSO runs
    const a2Runs = runs.filter((r) => matchApproach(r.approach, "a2") && r.threshold_drift?.val_sensitivity != null).slice(0, 10);
    let driftSvg = "";
    if (a2Runs.length) {
      const w = 680, rowH = 26, h = 42 + a2Runs.length * rowH, left = 250, right = 35;
      const bw = w - left - right;
      const lines = a2Runs.map((r, i) => {
        const y = 26 + i * rowH;
        const vs = r.threshold_drift.val_sensitivity;
        const ts = r.threshold_drift.test_sensitivity;
        const x1 = left + vs * bw, x2 = left + ts * bw;
        return `<text x="${left - 8}" y="${y + 4}" fill="#f0f4f8" font-size="9.5" text-anchor="end">${esc(r.run_id)}</text>
          <line x1="${x1.toFixed(1)}" y1="${y}" x2="${x2.toFixed(1)}" y2="${y}" stroke="#e69f00" stroke-width="2"/>
          <circle cx="${x1.toFixed(1)}" cy="${y}" r="4" fill="#56b4e9"><title>Val Sens: ${(vs * 100).toFixed(1)}%</title></circle>
          <circle cx="${x2.toFixed(1)}" cy="${y}" r="4" fill="#d55e00"><title>Unseen Test Sens: ${(ts * 100).toFixed(1)}%</title></circle>`;
      }).join("");
      driftSvg = `<div class="card">
        <strong>Validation-Locked Sensitivity vs. Unseen Hospital Sensitivity (Threshold Drift Under Shift)</strong>
        <svg class="chart" style="height:${Math.max(210, h)}px;" viewBox="0 0 ${w} ${h}" role="img" aria-label="Validation versus unseen test sensitivity drift under cross-site shift">${lines}</svg>
        <div class="legend-row">
          <span><i class="legend-dot" style="background:#56b4e9"></i>Source Validation Sensitivity (Locked tau)</span>
          <span><i class="legend-dot" style="background:#d55e00"></i>Held-Out Target Hospital Sensitivity</span>
        </div>
      </div>`;
    }

    return `<div class="card insight-card">
      <strong>Approach 2 Research Finding:</strong> Leave-One-Source-Out reveals why pooled accuracy fails to transfer: locked Youden thresholds trained on source hospitals collapse sensitivity on unseen Shenzhen scanners (<code>94.5% &rarr; 56.0%</code> for best <code>xrv_dn121_style_rand</code>). Private rotation: <code>${esc(a2s.private_rotation_status || "not_applicable_no_private_dataset")}</code>. Note: 45/48 runs finished; final 3 optional <code>shenzhen_dinov2s</code> runs omitted when worker node transitioned <code>NotReady</code> (Decision 008; Shenzhen <code>dinov2s</code> linear probe already covered in Approach 3).
    </div>
    ${driftSvg}
    <div class="card" style="margin-top:1rem;">
      <h3>Domain Adaptation Matrix (Method &times; Unseen Rotation; Sorted by Worst-Source Accuracy)</h3>
      <div class="table-wrap"><table>
        <thead><tr><th>Backbone + Technique</th><th>Held-Out Shenzhen</th><th>Held-Out Montgomery</th><th>Held-Out NIH</th><th>Worst-Source Acc</th><th>Mean Acc</th></tr></thead>
        <tbody>${techRows || "<tr><td colspan='6'>No A2 summary matrix loaded.</td></tr>"}</tbody>
      </table></div>
    </div>`;
  }

  function renderUmapSvg(umapObj, encKey, colorBy) {
    const entry = umapObj?.[encKey];
    if (!entry || !entry.points?.length) return "<div class='card'>UMAP coordinates unavailable for this encoder.</div>";
    const pts = entry.points;
    const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    const w = 520, h = 320, pad = 28;
    const sx = (x) => pad + ((x - minX) / (maxX - minX || 1)) * (w - 2 * pad);
    const sy = (y) => h - pad - ((y - minY) / (maxY - minY || 1)) * (h - 2 * pad);

    const circles = pts.map((p) => {
      const col = colorBy === "label" ? (p.label === 1 ? "#d55e00" : "#56b4e9") : (SOURCE_COLORS[p.source] || "#cc79a7");
      return `<circle cx="${sx(p.x).toFixed(1)}" cy="${sy(p.y).toFixed(1)}" r="2.6" fill="${col}" fill-opacity="0.78"><title>${esc(p.source)} | ${p.label === 1 ? "TB" : "Normal"}</title></circle>`;
    }).join("");

    const legend = colorBy === "label"
      ? `<span><i class="legend-dot" style="background:#56b4e9"></i>Normal (0)</span><span><i class="legend-dot" style="background:#d55e00"></i>Pulmonary TB (1)</span>`
      : Object.entries(SOURCE_COLORS).map(([s, c]) => `<span><i class="legend-dot" style="background:${c}"></i>${esc(s.toUpperCase())}</span>`).join("");

    return `<div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
        <strong>2D UMAP Feature Geometry: <code>${esc(encKey)}</code> (n=${entry.n_points})</strong>
        <div>
          <span class="badge pass">Disease Silhouette: ${fmtScalar(entry.silhouette_disease)}</span>
          <span class="badge ${entry.silhouette_source > 0.05 ? "warn" : "info"}">Source Silhouette: ${fmtScalar(entry.silhouette_source)}</span>
        </div>
      </div>
      <svg class="chart" style="height:310px;margin-top:0.55rem;" viewBox="0 0 ${w} ${h}" role="img" aria-label="2D UMAP embedding geometry scatter plot">${circles}</svg>
      <div class="legend-row">${legend} &nbsp;|&nbsp; <small>Ideal generalization: high Disease Silhouette, near-zero or negative Source Silhouette.</small></div>
    </div>`;
  }

  function renderA3Panel(runs) {
    const umap = state.index.summaries?.umap_embeddings || {};
    const spreads = state.index.summaries?.prompt_spreads || {};
    const encKeys = Object.keys(umap);
    if (encKeys.length && !umap[state.umapEncoder]) state.umapEncoder = encKeys[0];

    const umapControls = encKeys.length ? `<div class="controls">
      <label>Encoder: <select id="umap-enc">${encKeys.map((k) => `<option value="${esc(k)}" ${state.umapEncoder === k ? "selected" : ""}>${esc(k)}</option>`).join("")}</select></label>
      <label>Color Points By: <select id="umap-col">
        <option value="label" ${state.umapColorBy === "label" ? "selected" : ""}>Disease Class (TB vs Normal)</option>
        <option value="source" ${state.umapColorBy === "source" ? "selected" : ""}>Hospital Source (NIH vs SZ vs MC)</option>
      </select></label>
    </div>` : "";

    const silRows = encKeys.map((k) => {
      const e = umap[k];
      const interp = e.silhouette_disease > 0.4 && e.silhouette_source <= 0
        ? "Strong disease separability &amp; low hospital bias"
        : e.silhouette_source > 0.1
          ? "Noticeable hospital scanner clustering"
          : "Moderate disease / mixed domain clustering";
      return `<tr><td><code>${esc(k)}</code></td><td class="num">${fmtScalar(e.silhouette_disease)}</td><td class="num">${fmtScalar(e.silhouette_source)}</td><td>${interp}</td></tr>`;
    }).join("");

    const spreadRows = Object.entries(spreads).map(([rid, sp]) =>
      `<tr><td><code>${esc(rid)}</code></td><td class="num">${fmtScalar(sp.auc_min)}</td><td class="num">${fmtScalar(sp.auc_max)}</td><td class="num"><strong>${fmtScalar(sp.auc_mean)} &plusmn; ${fmtScalar(sp.auc_std)}</strong></td></tr>`
    ).join("");

    return `<div class="card insight-card">
      <strong>Approach 3 Research Finding:</strong> Zero-shot medical VLM prompting (<code>a3_biomedclip_loso_nih_zeroshot_s42</code>: <strong>83.79% acc / 0.9240 AUC</strong>; Montgomery: <strong>87.68% / 0.8877 AUC</strong>) beats fully fine-tuned models on unseen sites, supported by BiomedCLIP's top disease silhouette (<code>+0.4720</code>) paired with near-zero source clustering (<code>-0.0303</code>). Blocked/form weights logged transparently (<code>google/medsiglip-448</code>: gated without HF token; <code>Ark+</code> &amp; <code>CheXFound</code>: form/overlap gated).
    </div>
    ${umapControls}
    ${encKeys.length ? renderUmapSvg(umap, state.umapEncoder, state.umapColorBy) : ""}
    <div class="grid-2" style="margin-top:1rem;">
      <div class="card">
        <h3>Representation Silhouette Comparison Across Encoders</h3>
        <div class="table-wrap"><table><thead><tr><th>Encoder</th><th>Disease Silhouette &uarr;</th><th>Source Silhouette (Ideal &le;0)</th><th>Interpretation</th></tr></thead><tbody>${silRows || "<tr><td colspan='4'>No UMAP data.</td></tr>"}</tbody></table></div>
      </div>
      <div class="card">
        <h3>Zero-Shot Clinical Prompt Sensitivity (5 Templates)</h3>
        <div class="table-wrap"><table><thead><tr><th>Run ID</th><th>Min AUC</th><th>Max AUC</th><th>Mean &plusmn; Std AUC</th></tr></thead><tbody>${spreadRows || "<tr><td colspan='4'>No prompt spread artifacts.</td></tr>"}</tbody></table></div>
      </div>
    </div>`;
  }

  function renderA4Panel() {
    const a4s = state.index.summaries?.a4_summary || {};
    const comps = a4s.comparisons || [];
    const compRows = comps.map((c) => {
      const ci = Array.isArray(c.ci95) ? `[${Number(c.ci95[0]).toFixed(4)}, ${Number(c.ci95[1]).toFixed(4)}]` : "—";
      const badge = c.auc_delta > 0 && c.significant ? "pass" : c.significant ? "fail" : "neutral";
      return `<tr>
        <td><code>${esc(c.split)}</code></td>
        <td class="num">${fmtScalar(c.without_text_auc)} (${(c.without_text_acc * 100).toFixed(2)}%)</td>
        <td class="num">${fmtScalar(c.with_text_auc)} (${(c.with_text_acc * 100).toFixed(2)}%)</td>
        <td class="num"><strong>${c.auc_delta >= 0 ? "+" : ""}${fmtScalar(c.auc_delta)}</strong></td>
        <td class="num">${esc(ci)}</td>
        <td><span class="badge ${badge}">${c.significant ? (c.auc_delta > 0 ? "Sig Positive" : "Sig Negative") : "Not Significant"}</span></td>
      </tr>`;
    }).join("");

    return `<div class="card method-card">
      <h3>Covered Cohort &amp; Zero-Leakage Text Hygiene</h3>
      <p style="font-size:0.86rem;margin:0.35rem 0;">
        Only <strong>${a4s.subset_size ?? 800}</strong> radiographs from <strong>${esc((a4s.covered_sources || ["shenzhen", "montgomery"]).join(" + "))}</strong> contain real source CSV metadata (<code>${esc((a4s.excluded_sources || ["nih"]).join(", "))}</code> excluded without text imputation). Radiologist <code>findings</code> &amp; <code>findings_tb</code> columns are stripped by <code>LEAKY_TOKENS</code> guards leaving clean demographic templates (<code>age</code>, <code>sex</code>) used only during training alignment; inference uses strictly <code>predict_image_only()</code>.
      </p>
    </div>
    <div class="card">
      <h3>Paired With-Text vs. Without-Text Evaluation Deltas</h3>
      <div class="table-wrap"><table>
        <thead><tr><th>Split Scheme</th><th>Image-Only Baseline AUC (Acc)</th><th>+ Privileged Text Alignment AUC (Acc)</th><th>&Delta;AUC</th><th>Paired 95% CI</th><th>Significance</th></tr></thead>
        <tbody>${compRows || "<tr><td colspan='6'>No A4 paired comparison summary found.</td></tr>"}</tbody>
      </table></div>
    </div>`;
  }

  function renderA5Panel() {
    const a5s = state.index.summaries?.a5_summary || {};
    const a5d = state.index.summaries?.a5_details || {};
    const list = a5s.ensembles || [];
    const eKeys = Object.keys(a5d);
    if (eKeys.length && !a5d[state.a5SelectedRun]) state.a5SelectedRun = eKeys[0];

    const rows = list.map((e) => {
      const pvs = e.paired_vs_best_single || {};
      const delta = pvs.auc_delta != null ? `${pvs.auc_delta >= 0 ? "+" : ""}${Number(pvs.auc_delta).toFixed(4)}` : "Embedding GBDT";
      const ci = Array.isArray(pvs.ci95) ? `[${Number(pvs.ci95[0]).toFixed(4)}, ${Number(pvs.ci95[1]).toFixed(4)}]` : "—";
      const sigBadge = pvs.significant_improvement ? `<span class="badge pass">Significant</span>` : pvs.auc_delta == null ? `<span class="badge info">E5 Feature Fusion</span>` : `<span class="badge neutral">Not Sig</span>`;
      return `<tr>
        <td><code>${esc(e.run_id)}</code></td>
        <td><code>${esc(e.scheme)}</code></td>
        <td class="num">${(e.accuracy * 100).toFixed(2)}%</td>
        <td class="num">${fmtScalar(e.roc_auc)}</td>
        <td class="num">${fmtScalar(e.ece_before, 3)} &rarr; ${fmtScalar(e.ece_after, 3)}</td>
        <td class="num">${esc(delta)} ${esc(ci)}</td>
        <td>${sigBadge}</td>
      </tr>`;
    }).join("");

    const det = a5d[state.a5SelectedRun] || {};
    const divPairs = (det.diversity?.pairs || []).map((p) =>
      `<tr><td><code>${esc(p.member_a)}</code></td><td><code>${esc(p.member_b)}</code></td><td class="num">${fmtScalar(p.pearson_corr)}</td><td class="num">${(p.disagreement_rate * 100).toFixed(2)}%</td></tr>`
    ).join("");
    const weightObj = det.member_weights?.weights ? JSON.stringify(det.member_weights.weights, null, 2) : "—";

    return `<div class="card insight-card">
      <strong>Approach 5 Research Finding:</strong> On pooled evaluation, stacking heterogeneous families (<code>a5_pooled_E4_stacking_s42</code>: <strong>98.12% / 0.9984 AUC</strong>) yields a statistically significant AUC improvement (<code>+0.0018</code>, 95% CI <code>[0.0007, 0.0033]</code>) and halves raw ECE (<code>0.015 &rarr; 0.008</code>). On cross-site rotations, rank/stacking blending markedly lowers calibration error (e.g. <code>loso_nih E3</code> ECE <code>0.078 &rarr; 0.028</code>), whereas blending heterogeneous encoders with weak baselines does not beat specialized zero-shot BiomedCLIP.
    </div>
    <div class="card">
      <h3>Ensemble Summary &amp; Paired Bootstrap Against Best Member</h3>
      <div class="table-wrap"><table>
        <thead><tr><th>Ensemble Run</th><th>Scheme</th><th>Acc</th><th>ROC-AUC</th><th>ECE (Before &rarr; After)</th><th>&Delta;AUC vs Best Single (95% CI)</th><th>Result</th></tr></thead>
        <tbody>${rows || "<tr><td colspan='7'>No A5 ensemble summary loaded.</td></tr>"}</tbody>
      </table></div>
    </div>
    ${eKeys.length ? `<div class="card" style="margin-top:1rem;">
      <div class="controls" style="margin-bottom:0.6rem;">
        <label>Inspect Member Weights &amp; Diversity: <select id="a5-run-sel">${eKeys.map((k) => `<option value="${esc(k)}" ${state.a5SelectedRun === k ? "selected" : ""}>${esc(k)}</option>`).join("")}</select></label>
      </div>
      <div class="grid-2">
        <div>
          <h3>Combiner Weights (<code>${esc(det.member_weights?.combiner || "")}</code>)</h3>
          <pre>${esc(weightObj)}</pre>
        </div>
        <div>
          <h3>Pairwise Prediction Diversity</h3>
          <div class="table-wrap"><table><thead><tr><th>Member A</th><th>Member B</th><th>Pearson r</th><th>Disagreement</th></tr></thead><tbody>${divPairs || "<tr><td colspan='4'>Single/feature combiner.</td></tr>"}</tbody></table></div>
        </div>
      </div>
    </div>` : ""}`;
  }

  function renderApproaches(runs) {
    const app = state.subApproach;
    const meta = APPROACH_META[app];
    const subTabs = Object.entries(APPROACH_META).map(([k, v]) =>
      `<button data-sub="${k}" class="${app === k ? "active" : ""}">${esc(v.short)}</button>`
    ).join("");

    let specificHtml = "";
    if (app === "a1") specificHtml = renderA1Panel(runs);
    else if (app === "a2") specificHtml = renderA2Panel(runs);
    else if (app === "a3") specificHtml = renderA3Panel(runs);
    else if (app === "a4") specificHtml = renderA4Panel();
    else if (app === "a5") specificHtml = renderA5Panel();

    const list = runs.filter((r) => matchApproach(r.approach, app))
      .sort((a, b) => (b.overall?.roc_auc?.value ?? 0) - (a.overall?.roc_auc?.value ?? 0));
    const perSrcRows = list.map((r) => {
      const srcs = Object.entries(r.per_source || {}).map(([s, m]) =>
        `<span class="src-pill">${esc(s)}: <strong>${((m.accuracy?.value ?? 0) * 100).toFixed(1)}%</strong> (AUC ${fmtScalar(m.roc_auc?.value, 3)})</span>`
      ).join(" ");
      return `<tr>
        <td><a href="#" class="run-link" data-run="${esc(r.run_id)}" style="color:var(--accent);"><code>${esc(r.run_id)}</code></a></td>
        <td><code>${esc(r.model)}</code></td>
        <td><code>${esc(getScheme(r))}</code></td>
        <td class="num">${fmtPct(r.overall?.accuracy)}</td>
        <td class="num">${fmtAuc(r.overall?.roc_auc)}</td>
        <td class="num">${fmtPct(r.overall?.sensitivity)}</td>
        <td class="num">${fmtPct(r.overall?.specificity)}</td>
        <td>${srcs || "—"}</td>
      </tr>`;
    }).join("");

    return `<div class="subnav" role="tablist" aria-label="Approach tabs">${subTabs}</div>
      <div class="card method-card">
        <h2>${esc(meta.title)}</h2>
        <p style="margin:0.3rem 0;">${esc(meta.desc)}</p>
        <div style="font-size:0.82rem;color:var(--muted);"><strong>Protocol:</strong> ${esc(meta.protocol)}</div>
      </div>
      ${specificHtml}
      <div class="card" style="margin-top:1rem;">
        <h3>All ${list.length} Validated Runs in ${esc(meta.short)}</h3>
        <div class="table-wrap"><table>
          <thead><tr><th>Run ID</th><th>Backbone</th><th>Split Scheme</th><th>Accuracy (95% CI)</th><th>ROC-AUC (95% CI)</th><th>Sensitivity</th><th>Specificity</th><th>Per-Cohort Breakdown</th></tr></thead>
          <tbody>${perSrcRows || "<tr><td colspan='8'>No runs recorded for this approach yet.</td></tr>"}</tbody>
        </table></div>
      </div>`;
  }

  function renderLeaderboardAndMatrix(runs) {
    const schemes = [...new Set(runs.map(getScheme).filter(Boolean))].sort();
    const q = state.searchQuery.trim().toLowerCase();
    const filtered = runs.filter((r) => {
      if (state.filterApproach !== "all" && !matchApproach(r.approach, state.filterApproach)) return false;
      if (state.filterScheme !== "all" && getScheme(r) !== state.filterScheme) return false;
      if (state.cleanOnly && isContaminatedOnTest(r)) return false;
      if (q && !`${r.run_id} ${r.model} ${getScheme(r)}`.toLowerCase().includes(q)) return false;
      return true;
    });

    const sorted = [...filtered].sort((a, b) => {
      const av = a.overall?.[state.sortCol]?.value ?? -1;
      const bv = b.overall?.[state.sortCol]?.value ?? -1;
      return state.sortDesc ? bv - av : av - bv;
    });

    const rows = sorted.map((r) => {
      const contam = isContaminatedOnTest(r) ? `<span class="badge warn">CONTAM:nih</span>` : `<span class="badge pass">Clean</span>`;
      const below90 = Object.entries(r.per_source || {}).filter(([, m]) => (m.accuracy?.value ?? 1) < 0.9).map(([s]) => s);
      const lowBadge = below90.length ? `<span class="badge neutral">&lt;90%: ${esc(below90.join(","))}</span>` : "";
      const checked = state.compareIds.includes(r.run_id) ? "checked" : "";
      return `<tr>
        <td><input type="checkbox" class="cmp-box" data-run="${esc(r.run_id)}" ${checked} aria-label="Compare ${esc(r.run_id)}"></td>
        <td><a href="#" class="run-link" data-run="${esc(r.run_id)}" style="color:var(--accent);"><code>${esc(r.run_id)}</code></a></td>
        <td><code>${esc(r.approach)}</code></td>
        <td><code>${esc(r.model)}</code></td>
        <td><code>${esc(getScheme(r))}</code></td>
        <td class="num">${fmtPct(r.overall?.accuracy)}</td>
        <td class="num">${fmtPct(r.overall?.balanced_accuracy)}</td>
        <td class="num">${fmtAuc(r.overall?.roc_auc)}</td>
        <td class="num">${fmtPct(r.overall?.sensitivity)}</td>
        <td class="num">${fmtPct(r.overall?.specificity)}</td>
        <td class="num">${fmtScalar(r.overall?.mcc?.value, 3)}</td>
        <td>${contam} ${lowBadge}</td>
      </tr>`;
    }).join("");

    // Side-by-side Comparison Tray
    const cmpRuns = runs.filter((r) => state.compareIds.includes(r.run_id));
    const details = state.index.run_details || {};
    const cmpCurves = cmpRuns.map((r) => ({ run_id: r.run_id, roc: details[r.run_id]?.curves?.roc, pr: details[r.run_id]?.curves?.pr })).filter((x) => x.roc);
    const cmpBlock = cmpRuns.length ? `<div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <strong>Side-by-Side Comparison (${cmpRuns.length}/4 Selected)</strong>
        <button class="btn" id="btn-clear-cmp">Clear Selection</button>
      </div>
      <div class="charts">
        ${cmpCurves.length ? renderCurveSvg(cmpCurves, "roc", "Selected Runs ROC Overlay") + renderCurveSvg(cmpCurves, "pr", "Selected Runs PR Overlay") : ""}
      </div>
    </div>` : "";

    // Compact Source Heatmap Matrix (top 30 filtered)
    const matRows = sorted.slice(0, 35).map((r) => {
      const cells = ["shenzhen", "montgomery", "nih"].map((s) => {
        const m = r.per_source?.[s];
        const v = m?.accuracy?.value;
        return `<td class="num ${heatClass(v)}">${m ? `${(v * 100).toFixed(2)}%<br><small>AUC ${fmtScalar(m.roc_auc?.value, 3)}</small>` : "—"}</td>`;
      }).join("");
      return `<tr><td><code>${esc(r.run_id)}</code></td><td><code>${esc(getScheme(r))}</code></td>${cells}</tr>`;
    }).join("");

    return `<div class="controls">
      <label>Search: <input type="search" id="flt-search" value="${esc(state.searchQuery)}" placeholder="run id / backbone..."></label>
      <label>Approach: <select id="flt-app">
        <option value="all">All (173)</option>
        ${["a1", "a2", "a3", "a4", "a5"].map((a) => `<option value="${a}" ${state.filterApproach === a ? "selected" : ""}>${esc(APPROACH_META[a].short)}</option>`).join("")}
      </select></label>
      <label>Scheme: <select id="flt-scheme">
        <option value="all">All Splits</option>
        ${schemes.map((s) => `<option value="${esc(s)}" ${state.filterScheme === s ? "selected" : ""}>${esc(s)}</option>`).join("")}
      </select></label>
      <label><input type="checkbox" id="flt-clean" ${state.cleanOnly ? "checked" : ""}> Exclude Contaminated Runs</label>
      <button class="btn" id="btn-export-csv">Export Filtered CSV (${sorted.length})</button>
    </div>
    ${cmpBlock}
    <div class="table-wrap"><table><thead><tr>
      <th>Cmp</th><th>Run ID</th><th>App</th><th>Model</th><th>Scheme</th>
      <th data-sort="accuracy">Accuracy</th><th data-sort="balanced_accuracy">Bal Acc</th>
      <th data-sort="roc_auc">ROC-AUC</th><th data-sort="sensitivity">Sens</th>
      <th data-sort="specificity">Spec</th><th data-sort="mcc">MCC</th><th>Flags</th>
    </tr></thead><tbody>${rows || "<tr><td colspan='12'>No matching runs found.</td></tr>"}</tbody></table></div>
    <div class="card" style="margin-top:1.2rem;">
      <h3>Per-Hospital Source Matrix Heatmap (Top ${Math.min(35, sorted.length)} Matching Runs)</h3>
      <div class="table-wrap"><table><thead><tr><th>Run ID</th><th>Split</th><th>Shenzhen (n=662 / 95)</th><th>Montgomery (n=138 / 20)</th><th>NIH + Belarus (n=7,000 / 1,000)</th></tr></thead><tbody>${matRows}</tbody></table></div>
    </div>`;
  }

  function renderCalibrationAndErrors(runs) {
    const details = state.index.run_details || {};
    const sel = runs.find((r) => r.run_id === state.selectedRunId) || runs[0];
    if (!sel) return "<div class='card'>No evaluated runs available for calibration audit.</div>";

    const dObj = details[sel.run_id] || {};
    const m = dObj.metrics || sel;
    const cal = m.calibration || {};
    const thr = m.threshold || {};
    const dr = m.threshold_drift || {};
    const cm = m.overall?.confusion_matrix || [[0, 0], [0, 0]];
    const [[tn, fp], [fn, tp]] = cm;
    const err = dObj.errors || {};
    const curveItem = dObj.curves?.roc ? [{ run_id: sel.run_id, roc: dObj.curves.roc, pr: dObj.curves.pr }] : [];

    const fpRows = (err.top_false_positives || []).slice(0, 10).map((x) =>
      `<tr><td><code>${esc(x.image_id)}</code></td><td>${esc(x.source)}</td><td class="num">${fmtScalar(x.prob, 4)}</td></tr>`
    ).join("");
    const fnRows = (err.top_false_negatives || []).slice(0, 10).map((x) =>
      `<tr><td><code>${esc(x.image_id)}</code></td><td>${esc(x.source)}</td><td class="num">${fmtScalar(x.prob, 4)}</td></tr>`
    ).join("");

    return `<div class="controls">
      <label>Inspect Evaluated Run (${runs.length} total): <select id="cal-run-sel">${runs.map((r) => `<option value="${esc(r.run_id)}" ${sel.run_id === r.run_id ? "selected" : ""}>${esc(r.run_id)} [${esc(getScheme(r))}]</option>`).join("")}</select></label>
      <button class="btn open-repro-btn" data-run="${esc(sel.run_id)}">View Provenance &amp; CLI</button>
    </div>
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Fitted Temperature (Val Only)</div>
        <div class="kpi-value">T = ${fmtScalar(cal.temperature, 3)}</div>
        <div class="kpi-sub">Fitted on ${esc(cal.fitted_on || "validation")}</div>
      </div>
      <div class="kpi-card ok">
        <div class="kpi-label">ECE (Raw &rarr; Temp-Scaled)</div>
        <div class="kpi-value">${fmtScalar(cal.ece_before, 4)} &rarr; ${fmtScalar(cal.ece_after, 4)}</div>
        <div class="kpi-sub">Brier: ${fmtScalar(cal.brier_before, 4)} &rarr; ${fmtScalar(cal.brier_after, 4)}</div>
      </div>
      <div class="kpi-card warn">
        <div class="kpi-label">Locked Operating Thresholds</div>
        <div class="kpi-value">J: ${fmtScalar(thr.youden, 3)} | S95: ${fmtScalar(thr.sens95, 3)}</div>
        <div class="kpi-sub">Active rule: ${esc(thr.used || "youden")}</div>
      </div>
      <div class="kpi-card ${Math.abs((dr.val_sensitivity || 0) - (dr.test_sensitivity || 0)) > 0.15 ? "bad" : "ok"}">
        <div class="kpi-label">Sensitivity Drift (Val &rarr; Test)</div>
        <div class="kpi-value">${((dr.val_sensitivity || 0) * 100).toFixed(1)}% &rarr; ${((dr.test_sensitivity || 0) * 100).toFixed(1)}%</div>
        <div class="kpi-sub">Spec: ${((dr.val_specificity || 0) * 100).toFixed(1)}% &rarr; ${((dr.test_specificity || 0) * 100).toFixed(1)}%</div>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <strong>Test Confusion Matrix (N=${m.overall?.n || 0}, ${m.overall?.n_patients || 0} Patients)</strong>
        <div class="cm-grid">
          <div class="cm-cell cm-tn"><div class="kpi-label">True Negative (TN)</div><div class="kpi-value">${tn}</div></div>
          <div class="cm-cell cm-fp"><div class="kpi-label">False Positive (FP)</div><div class="kpi-value">${fp}</div></div>
          <div class="cm-cell cm-fn"><div class="kpi-label">False Negative (FN)</div><div class="kpi-value">${fn}</div></div>
          <div class="cm-cell cm-tp"><div class="kpi-label">True Positive (TP)</div><div class="kpi-value">${tp}</div></div>
        </div>
        <div style="margin-top:0.75rem;font-size:0.84rem;" class="num">
          Accuracy: ${fmtPct(m.overall?.accuracy)} &nbsp;|&nbsp; PPV/Prec: ${fmtPct(m.overall?.precision)} &nbsp;|&nbsp; F1: ${fmtScalar(m.overall?.f1?.value)} &nbsp;|&nbsp; MCC: ${fmtScalar(m.overall?.mcc?.value)}
        </div>
      </div>
      ${dObj.calibration ? renderCalibrationSvg(dObj.calibration, `Reliability Diagram: ${sel.run_id}`) : "<div class='card'>No binned calibration curve stored for this run.</div>"}
    </div>
    ${curveItem.length ? `<div class="charts">${renderCurveSvg(curveItem, "roc", `ROC Curve: ${sel.run_id}`)}${renderCurveSvg(curveItem, "pr", `PR Curve: ${sel.run_id}`)}</div>` : ""}
    <div class="grid-2" style="margin-top:1rem;">
      <div class="card">
        <h3>Highest-Confidence False Positives (Total FP: ${err.false_positives_count ?? fp})</h3>
        <div class="table-wrap"><table><thead><tr><th>Image ID</th><th>Source</th><th>Calibrated P(TB)</th></tr></thead><tbody>${fpRows || "<tr><td colspan='3'>Zero false positives recorded.</td></tr>"}</tbody></table></div>
      </div>
      <div class="card">
        <h3>Missed TB False Negatives (Total FN: ${err.false_negatives_count ?? fn})</h3>
        <div class="table-wrap"><table><thead><tr><th>Image ID</th><th>Source</th><th>Calibrated P(TB)</th></tr></thead><tbody>${fnRows || "<tr><td colspan='3'>Zero false negatives recorded.</td></tr>"}</tbody></table></div>
      </div>
    </div>`;
  }

  function renderReproduceAndSplits(runs) {
    const splits = state.index.splits || [];
    const statuses = state.index.statuses || [];
    const target = runs.find((r) => r.run_id === state.selectedRunId) || runs[0];

    const splitRows = splits.map((s) => `<tr>
      <td><code>${esc(s.scheme)}</code> (s${s.seed})</td>
      <td><code>${esc((s.split_hash || "").slice(0, 14))}...</code></td>
      <td class="num">Train ${s.counts?.train?.total || 0} / Val ${s.counts?.val?.total || 0} / Test ${s.counts?.test?.total || 0}</td>
      <td><span class="badge ${s.validator?.passed ? "pass" : "fail"}">${s.validator?.passed ? "0 Overlap (PASS)" : "LEAK DETECTED"}</span></td>
    </tr>`).join("");

    let provCard = "<div class='card'>No runs available for provenance inspection.</div>";
    if (target) {
      const det = (state.index.run_details || {})[target.run_id]?.metrics || target;
      const prov = det.provenance || {};
      const leak = det.split?.leakage_check || {};
      provCard = `<div class="card method-card">
        <h2>Provenance &amp; Deterministic Recompute Inspector</h2>
        <div class="controls" style="margin:0.6rem 0;">
          <label>Select Run: <select id="repro-run-sel">${runs.map((r) => `<option value="${esc(r.run_id)}" ${target.run_id === r.run_id ? "selected" : ""}>${esc(r.run_id)}</option>`).join("")}</select></label>
          <span class="badge ${leak.passed ? "pass" : "fail"}">Patient/Dup Overlap: ${leak.passed ? "0 (PASS)" : "FAIL"}</span>
          <span class="badge pass">Git: ${esc(prov.git_commit || "unknown")}</span>
          <span class="badge info">Split Hash: ${esc((det.split?.split_hash || "").slice(0, 14))}</span>
        </div>
        <p style="font-size:0.84rem;"><strong>Exact Evaluation Recompute Command (From Saved <code>predictions.csv</code>):</strong></p>
        <pre>.venv/bin/tb eval --run ${esc(target.path || `results/${target.approach}/${target.run_id}`)} --recompute</pre>
        <p style="font-size:0.84rem;"><strong>Original Training / Execution Command:</strong></p>
        <pre>${esc(prov.command || `.venv/bin/tb train --config configs/${target.run_id}.toml`)}</pre>
      </div>`;
    }

    const statusCards = statuses.slice(0, 12).map((s) => `<div class="card">
      <div style="display:flex;justify-content:space-between;"><strong>${esc(s.run_id)}</strong><span class="badge ${esc(s.state)}">${esc(s.state)}</span></div>
      <div class="num" style="font-size:0.82rem;">Epoch: ${s.epoch || 0}/${s.epochs_total || 0} | Val AUC: ${s.val_auc ?? "—"}</div>
    </div>`).join("");

    return `${provCard}
      <div class="card">
        <h2>Canonical Zero-Leakage Splits Registry (<code>data/v2/splits/</code>)</h2>
        <div class="table-wrap"><table>
          <thead><tr><th>Split Scheme</th><th>Deterministic Hash</th><th>Partition Counts</th><th>Leakage Audit</th></tr></thead>
          <tbody>${splitRows || "<tr><td colspan='4'>No split_ref.json summaries loaded.</td></tr>"}</tbody>
        </table></div>
      </div>
      ${statuses.length ? `<h3>Tracked Execution States (${statuses.length})</h3><div class="grid">${statusCards}</div>` : ""}`;
  }

  function render() {
    renderNav();
    const root = document.getElementById("app-root");
    const runs = state.index.runs || [];
    const errors = state.index.errors || [];
    const statuses = state.index.statuses || [];

    const pill = document.getElementById("hdr-summary-pill");
    if (pill) pill.textContent = `${runs.length} Validated Runs · ${errors.length} Errors`;

    let html = "";
    if (state.page === "overview") html = renderOverview(runs, errors, statuses);
    else if (state.page === "methodology") html = renderMethodology();
    else if (state.page === "approaches") html = renderApproaches(runs);
    else if (state.page === "leaderboard") html = renderLeaderboardAndMatrix(runs);
    else if (state.page === "calibration") html = renderCalibrationAndErrors(runs);
    else if (state.page === "reproduce") html = renderReproduceAndSplits(runs);

    root.innerHTML = html;
    bindEvents(runs);
  }

  function bindEvents(runs) {
    document.querySelectorAll(".subnav button[data-sub]").forEach((btn) => {
      btn.addEventListener("click", () => { state.subApproach = btn.getAttribute("data-sub"); render(); });
    });
    document.querySelectorAll(".open-app-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.subApproach = btn.getAttribute("data-app");
        state.page = "approaches";
        render();
      });
    });
    document.querySelectorAll(".open-repro-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedRunId = btn.getAttribute("data-run");
        state.page = "reproduce";
        render();
      });
    });
    const fltApp = document.getElementById("flt-app");
    if (fltApp) fltApp.addEventListener("change", () => { state.filterApproach = fltApp.value; render(); });
    const fltSch = document.getElementById("flt-scheme");
    if (fltSch) fltSch.addEventListener("change", () => { state.filterScheme = fltSch.value; render(); });
    const fltClean = document.getElementById("flt-clean");
    if (fltClean) fltClean.addEventListener("change", () => { state.cleanOnly = fltClean.checked; render(); });
    const fltSearch = document.getElementById("flt-search");
    if (fltSearch) {
      fltSearch.addEventListener("input", () => {
        state.searchQuery = fltSearch.value;
        render();
        const inp = document.getElementById("flt-search");
        if (inp) { inp.focus(); inp.setSelectionRange(inp.value.length, inp.value.length); }
      });
    }
    const umapEnc = document.getElementById("umap-enc");
    if (umapEnc) umapEnc.addEventListener("change", () => { state.umapEncoder = umapEnc.value; render(); });
    const umapCol = document.getElementById("umap-col");
    if (umapCol) umapCol.addEventListener("change", () => { state.umapColorBy = umapCol.value; render(); });
    const a5Sel = document.getElementById("a5-run-sel");
    if (a5Sel) a5Sel.addEventListener("change", () => { state.a5SelectedRun = a5Sel.value; render(); });
    const calSel = document.getElementById("cal-run-sel");
    if (calSel) calSel.addEventListener("change", () => { state.selectedRunId = calSel.value; render(); });
    const reproSel = document.getElementById("repro-run-sel");
    if (reproSel) reproSel.addEventListener("change", () => { state.selectedRunId = reproSel.value; render(); });

    document.querySelectorAll("th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.getAttribute("data-sort");
        if (state.sortCol === col) state.sortDesc = !state.sortDesc;
        else { state.sortCol = col; state.sortDesc = true; }
        render();
      });
    });
    document.querySelectorAll(".cmp-box").forEach((cb) => {
      cb.addEventListener("change", () => {
        const rid = cb.getAttribute("data-run");
        if (cb.checked && !state.compareIds.includes(rid) && state.compareIds.length < 4) state.compareIds.push(rid);
        else if (!cb.checked) state.compareIds = state.compareIds.filter((x) => x !== rid);
        render();
      });
    });
    const clrCmp = document.getElementById("btn-clear-cmp");
    if (clrCmp) clrCmp.addEventListener("click", () => { state.compareIds = []; render(); });
    document.querySelectorAll(".run-link").forEach((a) => {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        state.selectedRunId = a.getAttribute("data-run");
        state.page = "calibration";
        render();
      });
    });
    const expBtn = document.getElementById("btn-export-csv");
    if (expBtn) {
      expBtn.addEventListener("click", () => {
        const lines = ["run_id,approach,model,scheme,accuracy,balanced_accuracy,roc_auc,sensitivity,specificity,mcc"];
        runs.forEach((r) => {
          lines.push([
            r.run_id, r.approach, r.model, getScheme(r),
            r.overall?.accuracy?.value ?? "", r.overall?.balanced_accuracy?.value ?? "",
            r.overall?.roc_auc?.value ?? "", r.overall?.sensitivity?.value ?? "",
            r.overall?.specificity?.value ?? "", r.overall?.mcc?.value ?? "",
          ].join(","));
        });
        const blob = new Blob([lines.join("\n")], { type: "text/csv" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "tb_benchmark_leaderboard.csv";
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
})();
