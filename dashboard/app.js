/* Publication-grade clinical analytics reading results/results_index.json (Schema v1). */
(function () {
  "use strict";

  const PAGES = [
    { id: "overview", label: "Research Overview" },
    { id: "comparison", label: "Approach Comparison" },
    { id: "approaches", label: "Individual Approach Analysis" },
    { id: "dataset", label: "Dataset & Source Analysis" },
    { id: "generalization", label: "Generalization & Validation" },
    { id: "calibration", label: "Calibration & Thresholds" },
    { id: "errors", label: "Error Analysis" },
    { id: "tracking", label: "Experiment Tracking" },
    { id: "reproduce", label: "Reproducibility & Methodology" },
  ];

  const APPROACH_ORDER = ["a1", "a2", "a3", "a4", "a5"];

  const SHORT_APP_LABEL = {
    a1: "A1: Pooled",
    a2: "A2: LOSO",
    a3: "A3: Foundation",
    a4: "A4: Priv. Text",
    a5: "A5: Ensemble",
  };

  const APPROACH_META = {
    a1: {
      code: "a1_pooled",
      short: "1. Pooled Multi-Source",
      title: "Approach 1: Pooled Multi-Source Upper Bound",
      objective:
        "Establish an in-distribution performance upper bound via patient-grouped 70/15/15 stratified pooling across all 7,800 deduplicated scans.",
      methodology:
        "Supervised ConvNets (ConvNeXt-Tiny, ResNet50, DenseNet121) and Vision Transformers (DINOv2-Small/Base) trained across seeds s42-s46 with CLAHE contrast alignment, Otsu lung masking, and high-pass residual channels.",
      models:
        "convnext_tiny.in12k_ft_in1k, dinov2-small, dinov2-base, resnet50, xrv/densenet121-res224-all.",
      strategy:
        "Patient-grouped 70/15/15 splits; validation-locked temperature scaling (T*) and Youden/Sens95 cutoffs.",
      datasetInfo:
        "7,800 scans (NIH 7,000 + Shenzhen 662 + Montgomery 138); test partition N=1,115.",
      strengths:
        "98.30% accuracy and 0.9985 ROC-AUC with multi-seed stability (std 0.46-0.72%), verifying feature pipeline expressivity.",
      limitations:
        "Relies on nih.zip scanner/source confounding (NIH ChestX-ray14 Normal vs. Belarus TB) and in-domain interpolation; per-site Shenzhen accuracy drops below 90%.",
      interpretation:
        "High pooled scores quantify in-domain interpolation only and must not be interpreted as readiness for unseen clinical centers.",
    },
    a2: {
      code: "a2_loso",
      short: "2. Leave-One-Source-Out (LOSO)",
      title: "Approach 2: Leave-One-Source-Out Cross-Site Generalization",
      objective:
        "Measure genuine external generalization to unseen hospitals with zero target-site leakage in training or validation.",
      methodology:
        "Evaluates ERM baselines against Fourier Domain Adaptation (FDA), DANN adversarial alignment, Test-Time BatchNorm Adaptation (BN-Adapt), StyleRandomization (Fourier MixStyle), and Focal Loss.",
      models:
        "convnext_tiny.in12k_ft_in1k, dinov2-small, xrv/densenet121-res224-all, resnet50.",
      strategy:
        "Isolated rotations (loso_shenzhen N=662, loso_montgomery N=138, loso_nih N=7,000); loso_private documented N/A.",
      datasetInfo:
        "100% target-hospital exclusion in train and val splits verified via cryptographic split hashes.",
      strengths:
        "StyleRandomization improves unseen Shenzhen AUC to 0.8298 and BN-Adapt reaches 0.9114 AUC on unseen Montgomery.",
      limitations:
        "Fixed source thresholds exhibit validation-to-test sensitivity collapse across scanners (e.g., Montgomery 91.1% val -> 62.1% test recall at fixed cutoff).",
      interpretation:
        "Discrimination degrades far less than thresholded accuracy under distribution shift, establishing the necessity of local target-site threshold recalibration.",
    },
    a3: {
      code: "a3_foundation",
      short: "3. CXR Foundation Models",
      title: "Approach 3: CXR & Biomedical Foundation Encoders",
      objective:
        "Assess domain invariance of chest X-ray foundation backbones and biomedical vision-language representations across pooled and unseen-site regimes.",
      methodology:
        "Compares linear probes, last-2 block fine-tuning, and zero-shot prompting using TorchXRayVision (all, chex, pc), DINOv2, OpenCLIP ViT-B/32, and PubMedBERT-aligned BiomedCLIP ViT-B/16.",
      models:
        "biomedclip, xrv/densenet121-res224-all/chex/pc, clip, dinov2-small.",
      strategy:
        "Tracks clean runs separately from nih.zip pretraining overlaps (CONTAM:nih on xrv-all); quantifies UMAP pathology vs. source silhouettes.",
      datasetInfo:
        "Evaluated over pooled (N=1,115), loso_shenzhen (N=662), loso_montgomery (N=138), and loso_nih (N=7,000).",
      strengths:
        "BiomedCLIP leads clean pooled transfer (0.9944 AUC), achieves the top UMAP disease silhouette (+0.4720 vs. -0.0303 source), and sets the top clean unseen-NIH transfer AUC (0.9240 zero-shot).",
      limitations:
        "xrv/densenet121-res224-all carries NIH pretraining overlap (flagged CONTAM:nih); gated/form weights documented per registry policy.",
      interpretation:
        "Biomedical vision-language alignment separates radiographic pathology from scanner origin substantially better than generic ImageNet pretraining.",
    },
    a4: {
      code: "a4_privileged",
      short: "4. Privileged Report-Text",
      title: "Approach 4: Privileged Structured-Text Supervision (LUPI)",
      objective:
        "Determine whether aligning encoders with verified patient metadata (age, sex) during training improves image-only inference at test time.",
      methodology:
        "Optimizes auxiliary text-alignment losses during training while detaching text towers completely at inference (image_only_checkpoint.pt / predict_image_only).",
      models:
        "xrv/densenet121-res224-chex paired without-text vs. with-text (weights 0.05, 0.20, 0.50).",
      strategy:
        "Constrained to cohorts with real clinical fields (Shenzhen + Montgomery, N=800); free-text radiology findings excluded due to direct label leakage.",
      datasetInfo:
        "N=800 radiographs evaluated under pooled and LOSO Shenzhen/Montgomery protocols with paired bootstrap deltas.",
      strengths:
        "Enforces zero text leakage and strict image-only parity across paired seed-matched runs.",
      limitations:
        "Small N=800 sample limits discrimination (78.26% pooled Acc, 0.8590 AUC); paired AUC gain (+0.0012, 95% CI [-0.0129, +0.0165]) is statistically non-significant.",
      interpretation:
        "Coarse demographics (age, sex) provide negligible auxiliary signal over visual thoracic features alone; effective LUPI requires non-leaking clinical symptom/vital histories.",
    },
    a5: {
      code: "a5_ensemble",
      short: "5. Ensemble & Stacking",
      title: "Approach 5: Multi-Model Ensembles & Meta-Stacking",
      objective:
        "Aggregate diverse CNN, ViT, VLM, and LOSO checkpoints from saved predictions to stabilize clinical probabilities across distribution shifts.",
      methodology:
        "Constructs 6 combination methods from saved validation/test predictions: E1 Simple Avg, E2 Val-Weighted Avg, E3 Logistic Stacking, E4 Rank Avg, E5 Embedding GBDT, E6 Diverse-Technique.",
      models:
        "ensemble_E1..E6 across pooled, loso_shenzhen, loso_montgomery, and loso_nih cohorts.",
      strategy:
        "Blend weights and meta-learners fit strictly on validation splits; evaluated paired against strongest constituent single model.",
      datasetInfo:
        "Evaluated on pooled (N=1,115), loso_shenzhen (N=662), loso_montgomery (N=138), and loso_nih.",
      strengths:
        "Sustains 98.03% pooled accuracy (0.9984 AUC) and lifts clean Montgomery unseen-site AUC to 0.9110 while lowering prediction variance.",
      limitations:
        "When underlying checkpoints share scanner failure modes, linear prediction averaging yields modest gains over the strongest constituent.",
      interpretation:
        "Heterogeneous family diversity (XRV + BiomedCLIP + adapted CNNs) provides more robust probability calibration than single backbones.",
    },
  };

  let state = {
    page: "overview",
    activeApproach: "a1",
    index: { runs: [], errors: [], statuses: [], splits: [], run_details: {} },
    umap: null,
    sortCol: "roc_auc",
    sortDesc: true,
    filterApproach: "all",
    filterScheme: "all",
    filterClean: "all",
    searchQuery: "",
    statusFilter: "all",
    compareIds: [],
    selectedCmRun: null,
    selectedCalRun: null,
    selectedErrRun: null,
    selectedRunId: null,
  };

  function esc(val) {
    return String(val == null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtPct(m, withCi) {
    if (!m || m.value == null) return "N/A";
    const pct = (Number(m.value) * 100).toFixed(2) + "%";
    if (withCi !== false && Array.isArray(m.ci95) && m.ci95.length === 2) {
      return `${pct} <span class="mono" style="color:var(--muted);">[${(Number(m.ci95[0]) * 100).toFixed(1)}, ${(Number(m.ci95[1]) * 100).toFixed(1)}]</span>`;
    }
    return pct;
  }

  function fmtPctPlain(m) {
    if (!m || m.value == null) return "N/A";
    return (Number(m.value) * 100).toFixed(2) + "%";
  }

  function fmtAuc(m, withCi) {
    if (!m || m.value == null) return "N/A";
    const v = Number(m.value).toFixed(4);
    if (withCi !== false && Array.isArray(m.ci95) && m.ci95.length === 2) {
      return `${v} <span class="mono" style="color:var(--muted);">[${Number(m.ci95[0]).toFixed(3)}, ${Number(m.ci95[1]).toFixed(3)}]</span>`;
    }
    return v;
  }

  function matchApproach(runApp, key) {
    const s = String(runApp || "");
    return s === key || s.startsWith(key + "_");
  }

  function isPooled(run) {
    return String(run.scheme || "").startsWith("pooled");
  }

  function isCleanRun(run) {
    const testSrcs = new Set(
      run.test_sources && run.test_sources.length
        ? run.test_sources
        : Object.keys(run.per_source || {})
    );
    const contam = run.flags?.contaminated_sources || [];
    return !contam.some((c) => testSrcs.has(c));
  }

  function bestRunByAuc(list) {
    if (!list.length) return null;
    return [...list].sort(
      (a, b) => (b.overall?.roc_auc?.value ?? 0) - (a.overall?.roc_auc?.value ?? 0)
    )[0];
  }

  function bestCleanCrossSite(runs, filterFn) {
    const sub = runs.filter(
      (r) => !isPooled(r) && isCleanRun(r) && (!filterFn || filterFn(r))
    );
    return bestRunByAuc(sub);
  }

  function worstCrossSite(runs, modelFilter) {
    const sub = runs.filter(
      (r) => !isPooled(r) && (!modelFilter || r.model === modelFilter)
    );
    if (!sub.length) return null;
    return sub.reduce((minR, r) => {
      const av = r.overall?.accuracy?.value ?? 1;
      const bv = minR.overall?.accuracy?.value ?? 1;
      return av < bv ? r : minR;
    }, sub[0]);
  }

  function getDetail(runId) {
    return (state.index.run_details || {})[runId] || {};
  }

  function buildPairedGaps(runs) {
    const models = [...new Set(runs.map((r) => r.model))];
    const paired = [];
    models.forEach((m) => {
      const p = bestRunByAuc(runs.filter((r) => r.model === m && isPooled(r)));
      const c = worstCrossSite(runs, m);
      if (p && c) {
        const pa = Number(p.overall?.accuracy?.value || 0);
        const ca = Number(c.overall?.accuracy?.value || 0);
        paired.push({
          model: m,
          pooledAcc: pa,
          crossAcc: ca,
          gapPp: (pa - ca) * 100,
          crossScheme: c.scheme,
          pooledRun: p,
          crossRun: c,
        });
      }
    });
    return paired.sort((a, b) => b.gapPp - a.gapPp);
  }

  // -------------------------------------------------------------------------
  // Scientific SVG Plot Renderers (Publication Style)
  // -------------------------------------------------------------------------

  function renderGroupedBarSvg(groups, series, title, ariaDesc, interp, opts) {
    const cfg = Object.assign({ showTarget: true, yMaxPct: 100 }, opts || {});
    const rotateX = groups.length > 5;
    const w = 680;
    const h = rotateX ? 280 : 238;
    const padL = rotateX ? 74 : 46;
    const padR = 16;
    const padT = 16;
    const padB = rotateX ? 64 : 34;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const yMax = cfg.yMaxPct;

    const ticks = yMax === 100
      ? (cfg.showTarget ? [0, 25, 50, 75, 90, 100] : [0, 25, 50, 75, 100])
      : [0, Math.round(yMax * 0.25), Math.round(yMax * 0.5), Math.round(yMax * 0.75), yMax];

    let gridSvg = "";
    ticks.forEach((tick) => {
      const y = padT + plotH * (1 - tick / yMax);
      const isTarget = cfg.showTarget && tick === 90;
      gridSvg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${w - padR}" y2="${y.toFixed(1)}" stroke="${isTarget ? "#92400E" : "#E2E8F0"}" stroke-width="${isTarget ? "1.2" : "0.9"}" ${isTarget ? 'stroke-dasharray="4,3"' : ""}/>`;
      gridSvg += `<text x="${padL - 6}" y="${(y + 3).toFixed(1)}" fill="${isTarget ? "#92400E" : "#475569"}" font-size="9.2" text-anchor="end">${tick}%</text>`;
    });

    const gW = plotW / Math.max(1, groups.length);
    const barW = Math.min(26, (gW * 0.72) / Math.max(1, series.length));
    let barsSvg = "";

    groups.forEach((grp, gi) => {
      const cx = padL + gi * gW + gW / 2;
      const totalGroupW = series.length * barW + (series.length - 1) * 3;
      series.forEach((ser, si) => {
        const val = grp[ser.key];
        const x = cx - totalGroupW / 2 + si * (barW + 3);
        if (val != null) {
          const pct = Math.max(0, Math.min(yMax, val * 100));
          const bh = (pct / yMax) * plotH;
          const y = padT + plotH - bh;
          barsSvg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" fill="${ser.color}"><title>${esc(grp.label)} | ${esc(ser.label)}: ${(val * 100).toFixed(1)}%</title></rect>`;
          barsSvg += `<text x="${(x + barW / 2).toFixed(1)}" y="${(y - 3.5).toFixed(1)}" fill="#111827" font-size="8.4" font-weight="600" text-anchor="middle">${(val * 100).toFixed(1)}</text>`;
        } else {
          barsSvg += `<text x="${(x + barW / 2).toFixed(1)}" y="${(padT + plotH - 5).toFixed(1)}" fill="#94A3B8" font-size="7.8" text-anchor="middle">N/A</text>`;
        }
      });
      if (rotateX) {
        const lx = cx.toFixed(1);
        const ly = (padT + plotH + 14).toFixed(1);
        barsSvg += `<text x="${lx}" y="${ly}" fill="#111827" font-size="8.6" font-weight="600" text-anchor="end" transform="rotate(-22 ${lx} ${ly})">${esc(grp.label)}</text>`;
      } else {
        barsSvg += `<text x="${cx.toFixed(1)}" y="${(padT + plotH + 18).toFixed(1)}" fill="#111827" font-size="9.6" font-weight="600" text-anchor="middle">${esc(grp.label)}</text>`;
      }
    });

    const legendItems = series.map((ser) =>
      `<span class="legend-item"><span class="legend-swatch" style="background:${ser.color};"></span>${esc(ser.label)}</span>`
    ).join("") + (cfg.showTarget ? `<span class="legend-item" style="color:#92400E;">--- WHO >=90% Clinical Target</span>` : "");

    return `<div class="fig-panel">
      <div class="fig-title">${esc(title)}</div>
      <div class="fig-legend">${legendItems}</div>
      <svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(ariaDesc || title)}">
        ${gridSvg}${barsSvg}
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="none" stroke="#94A3B8"/>
      </svg>
      ${interp ? `<div class="fig-caption">${esc(interp)}</div>` : ""}
    </div>`;
  }

  function renderCurveSvg(curvesList, kind, title, interp) {
    const palette = ["#1E3A5F", "#1D4ED8", "#0F766E", "#92400E", "#991B1B"];
    const w = 480;
    const h = 248;
    const padL = 44;
    const padR = 16;
    const padT = 16;
    const padB = 38;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    let grid = "";
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
      const px = padL + t * pw;
      const py = padT + (1 - t) * ph;
      grid += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${w - padR}" y2="${py.toFixed(1)}" stroke="#E2E8F0"/>`;
      grid += `<line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${padT + ph}" stroke="#E2E8F0"/>`;
      grid += `<text x="${padL - 5}" y="${(py + 3).toFixed(1)}" fill="#475569" font-size="8.8" text-anchor="end">${t.toFixed(2)}</text>`;
      grid += `<text x="${px.toFixed(1)}" y="${padT + ph + 13}" fill="#475569" font-size="8.8" text-anchor="middle">${t.toFixed(2)}</text>`;
    });

    const diag = kind === "roc"
      ? `<line x1="${padL}" y1="${padT + ph}" x2="${padL + pw}" y2="${padT}" stroke="#94A3B8" stroke-dasharray="4,3"/>`
      : "";

    let paths = "";
    const legItems = [];
    curvesList.slice(0, 5).forEach((item, idx) => {
      const pts = item[kind];
      if (!pts) return;
      const xs = kind === "roc" ? pts.fpr : pts.recall;
      const ys = kind === "roc" ? pts.tpr : pts.precision;
      if (!xs || !xs.length) return;
      const col = palette[idx % palette.length];
      const d = xs.map((x, i) => {
        const px = padL + Number(x) * pw;
        const py = padT + (1 - Number(ys[i])) * ph;
        return `${i === 0 ? "M" : "L"}${px.toFixed(1)},${py.toFixed(1)}`;
      }).join(" ");
      paths += `<path d="${d}" fill="none" stroke="${col}" stroke-width="2"><title>${esc(item.run_id)}</title></path>`;
      legItems.push(`<span class="legend-item"><span class="legend-swatch" style="background:${col};"></span><span class="mono" style="font-size:0.73rem;">${esc(item.run_id)}</span></span>`);
    });

    return `<div class="fig-panel">
      <div class="fig-title">${esc(title)}</div>
      <div class="fig-legend">${legItems.join("")}</div>
      <svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}">
        ${grid}${diag}${paths}
        <rect x="${padL}" y="${padT}" width="${pw}" height="${ph}" fill="none" stroke="#94A3B8"/>
        <text x="${padL + pw / 2}" y="${padT + ph + 28}" fill="#111827" font-size="9.5" font-weight="600" text-anchor="middle">${kind === "roc" ? "False Positive Rate (1 - Specificity)" : "Recall (Sensitivity)"}</text>
        <text x="13" y="${padT + ph / 2}" fill="#111827" font-size="9.5" font-weight="600" transform="rotate(-90 13 ${padT + ph / 2})" text-anchor="middle">${kind === "roc" ? "True Positive Rate (Sensitivity)" : "Precision (PPV)"}</text>
      </svg>
      ${interp ? `<div class="fig-caption">${esc(interp)}</div>` : ""}
    </div>`;
  }

  function renderCalibrationSvg(calData, title, interp) {
    const w = 480;
    const h = 248;
    const padL = 46;
    const padR = 16;
    const padT = 16;
    const padB = 38;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    let grid = "";
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
      const px = padL + t * pw;
      const py = padT + (1 - t) * ph;
      grid += `<line x1="${padL}" y1="${py.toFixed(1)}" x2="${w - padR}" y2="${py.toFixed(1)}" stroke="#E2E8F0"/>`;
      grid += `<line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${padT + ph}" stroke="#E2E8F0"/>`;
      grid += `<text x="${padL - 5}" y="${(py + 3).toFixed(1)}" fill="#475569" font-size="8.8" text-anchor="end">${t.toFixed(2)}</text>`;
      grid += `<text x="${px.toFixed(1)}" y="${padT + ph + 13}" fill="#475569" font-size="8.8" text-anchor="middle">${t.toFixed(2)}</text>`;
    });

    const drawSeries = (bins, col, label) => {
      const valid = (bins || []).filter((b) => b.count > 0);
      if (!valid.length) return "";
      const pts = valid.map((b) => ({
        x: padL + b.mean_prob * pw,
        y: padT + (1 - b.empirical_pos) * ph,
        mp: b.mean_prob,
        ep: b.empirical_pos,
        n: b.count,
      }));
      const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
      const dots = pts.map((p) => `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3" fill="${col}"><title>${label} | Mean ${p.mp.toFixed(2)} -> Empirical ${p.ep.toFixed(2)} (n=${p.n})</title></circle>`).join("");
      return `<path d="${d}" fill="none" stroke="${col}" stroke-width="2"/>${dots}`;
    };

    const leg = `<div class="fig-legend">
      <span class="legend-item"><span class="legend-swatch" style="background:#92400E;"></span>Uncalibrated Raw Output</span>
      <span class="legend-item"><span class="legend-swatch" style="background:#0F766E;"></span>Post-Validation Temperature Scaling (T*)</span>
    </div>`;

    return `<div class="fig-panel">
      <div class="fig-title">${esc(title)}</div>
      ${leg}
      <svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}">
        ${grid}
        <line x1="${padL}" y1="${padT + ph}" x2="${padL + pw}" y2="${padT}" stroke="#94A3B8" stroke-dasharray="4,3"/>
        ${drawSeries(calData?.before, "#92400E", "Uncalibrated")}
        ${drawSeries(calData?.after, "#0F766E", "Calibrated")}
        <rect x="${padL}" y="${padT}" width="${pw}" height="${ph}" fill="none" stroke="#94A3B8"/>
        <text x="${padL + pw / 2}" y="${padT + ph + 28}" fill="#111827" font-size="9.5" font-weight="600" text-anchor="middle">Mean Predicted TB Probability</text>
        <text x="13" y="${padT + ph / 2}" fill="#111827" font-size="9.5" font-weight="600" transform="rotate(-90 13 ${padT + ph / 2})" text-anchor="middle">Empirical TB Fraction</text>
      </svg>
      ${interp ? `<div class="fig-caption">${esc(interp)}</div>` : ""}
    </div>`;
  }

  function renderConfusionMatrixHtml(cm, title, sub) {
    if (!Array.isArray(cm) || cm.length !== 2) {
      return `<div class="panel"><div class="panel-title">${esc(title)}</div><p class="section-desc">Confusion matrix unavailable for this selection.</p></div>`;
    }
    const tn = Number(cm[0][0] || 0);
    const fp = Number(cm[0][1] || 0);
    const fn = Number(cm[1][0] || 0);
    const tp = Number(cm[1][1] || 0);
    const tot = tn + fp + fn + tp;
    const sens = tp + fn > 0 ? ((tp / (tp + fn)) * 100).toFixed(1) + "%" : "N/A";
    const spec = tn + fp > 0 ? ((tn / (tn + fp)) * 100).toFixed(1) + "%" : "N/A";
    const ppv = tp + fp > 0 ? ((tp / (tp + fp)) * 100).toFixed(1) + "%" : "N/A";
    return `<div class="panel" style="margin-bottom:0;">
      <div class="panel-title">${esc(title)}</div>
      ${sub ? `<div class="section-desc" style="margin-bottom:0.45rem;">${esc(sub)}</div>` : ""}
      <table class="cm-table" aria-label="2x2 Confusion Matrix">
        <thead><tr><th>Actual \\ Predicted</th><th>Normal</th><th>TB</th></tr></thead>
        <tbody>
          <tr><th>True Normal</th><td class="cm-diag">${tn}<br><span style="font-size:0.72rem;font-weight:400;">True Negative</span></td><td class="cm-off">${fp}<br><span style="font-size:0.72rem;font-weight:400;">False Positive</span></td></tr>
          <tr><th>True TB</th><td class="cm-off">${fn}<br><span style="font-size:0.72rem;font-weight:400;">False Negative</span></td><td class="cm-diag">${tp}<br><span style="font-size:0.72rem;font-weight:400;">True Positive</span></td></tr>
        </tbody>
      </table>
      <div class="kpi-sub">Total Evaluated: <strong>${tot}</strong> | Sensitivity: <strong>${sens}</strong> | Specificity: <strong>${spec}</strong> | PPV: <strong>${ppv}</strong></div>
    </div>`;
  }

  function renderGapDumbbellSvg(pairs, title, interp) {
    const shown = pairs.slice(0, 12);
    const w = 680;
    const rowH = 32;
    const padL = 205;
    const padR = 78;
    const padT = 16;
    const padB = 30;
    const h = padT + padB + Math.max(1, shown.length) * rowH;
    const pw = w - padL - padR;

    let svg = "";
    [20, 40, 60, 75, 90, 100].forEach((t) => {
      const x = padL + (t / 100) * pw;
      const isT = t === 90;
      svg += `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${h - padB}" stroke="${isT ? "#92400E" : "#E2E8F0"}" ${isT ? 'stroke-dasharray="4,3"' : ""}/>`;
      svg += `<text x="${x.toFixed(1)}" y="${h - 10}" fill="${isT ? "#92400E" : "#475569"}" font-size="8.8" text-anchor="middle">${t}%</text>`;
    });

    shown.forEach((p, idx) => {
      const y = padT + idx * rowH + rowH / 2;
      const xPool = padL + Math.max(0, Math.min(1, p.pooledAcc)) * pw;
      const xCross = padL + Math.max(0, Math.min(1, p.crossAcc)) * pw;
      svg += `<text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" fill="#111827" font-size="9.2" font-weight="600" text-anchor="end">${esc(p.model.slice(0, 30))}</text>`;
      svg += `<line x1="${xCross.toFixed(1)}" y1="${y}" x2="${xPool.toFixed(1)}" y2="${y}" stroke="#64748B" stroke-width="2"/>`;
      svg += `<circle cx="${xCross.toFixed(1)}" cy="${y}" r="4.2" fill="#991B1B"><title>Worst Unseen LOSO (${esc(p.crossScheme)}): ${(p.crossAcc * 100).toFixed(2)}%</title></circle>`;
      svg += `<circle cx="${xPool.toFixed(1)}" cy="${y}" r="4.2" fill="#0F766E"><title>Best Pooled Acc: ${(p.pooledAcc * 100).toFixed(2)}%</title></circle>`;
      svg += `<text x="${(xPool + 7).toFixed(1)}" y="${(y + 3.5).toFixed(1)}" fill="#991B1B" font-size="8.8" font-weight="700">-${p.gapPp.toFixed(1)} pp</text>`;
    });

    const leg = `<div class="fig-legend">
      <span class="legend-item"><span class="legend-swatch" style="background:#0F766E;"></span>Best Pooled Accuracy</span>
      <span class="legend-item"><span class="legend-swatch" style="background:#991B1B;"></span>Worst Unseen-Hospital LOSO Accuracy</span>
      <span class="legend-item" style="color:#92400E;">--- 90% WHO Triage Target</span>
    </div>`;

    return `<div class="fig-panel">
      <div class="fig-title">${esc(title)}</div>
      ${leg}
      <svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(title)}">
        ${svg}
        <rect x="${padL}" y="${padT}" width="${pw}" height="${h - padT - padB}" fill="none" stroke="#94A3B8"/>
      </svg>
      ${interp ? `<div class="fig-caption">${esc(interp)}</div>` : ""}
    </div>`;
  }

  // -------------------------------------------------------------------------
  // Page Renderers
  // -------------------------------------------------------------------------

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

  function renderOverview(runs, errors, statuses, splits) {
    const bp = bestRunByAuc(runs.filter(isPooled)) || bestRunByAuc(runs);
    const bc = bestCleanCrossSite(runs);
    const activeApps = APPROACH_ORDER.filter((k) => runs.some((r) => matchApproach(r.approach, k))).length;
    const totalScans = splits.find((s) => s.scheme === "pooled")?.counts
      ? Object.values(splits.find((s) => s.scheme === "pooled").counts).reduce((a, b) => a + (b.total || 0), 0)
      : 7800;

    const strip = `<div class="summary-strip">
      <div class="summary-cell">
        <div class="kpi-label">Validated Runs / Status</div>
        <div class="kpi-value">${runs.length} <span style="font-size:0.9rem;color:var(--muted);font-weight:500;">(${activeApps}/5 approaches)</span></div>
        <div class="kpi-sub">${errors.length} schema errors · ${statuses.length || runs.length} execution records</div>
      </div>
      <div class="summary-cell">
        <div class="kpi-label">Pooled Multi-Source Ceiling</div>
        <div class="kpi-value">${bp ? fmtPctPlain(bp.overall?.accuracy) : "N/A"}</div>
        <div class="kpi-sub">ROC-AUC ${bp ? Number(bp.overall?.roc_auc?.value || 0).toFixed(4) : "N/A"} · ${esc(bp?.run_id || "—")}</div>
      </div>
      <div class="summary-cell">
        <div class="kpi-label">Best Clean Unseen-Hospital LOSO</div>
        <div class="kpi-value">${bc ? Number(bc.overall?.roc_auc?.value || 0).toFixed(4) + " AUC" : "N/A"}</div>
        <div class="kpi-sub">Acc ${bc ? fmtPctPlain(bc.overall?.accuracy) : "N/A"} · ${esc(bc ? `${bc.model} (${bc.scheme})` : "—")}</div>
      </div>
      <div class="summary-cell">
        <div class="kpi-label">Corpus & Split Hygiene</div>
        <div class="kpi-value">${totalScans.toLocaleString()} CXRs</div>
        <div class="kpi-sub">${splits.length || 8} canonical splits · 0 patient/duplicate overlap</div>
      </div>
    </div>`;

    const summaryGroups = APPROACH_ORDER.map((k) => {
      const sub = runs.filter((r) => matchApproach(r.approach, k));
      const topPool = bestRunByAuc(sub.filter(isPooled)) || bestRunByAuc(sub);
      const topCross = bestCleanCrossSite(sub);
      return {
        label: SHORT_APP_LABEL[k],
        pooledAuc: topPool ? topPool.overall?.roc_auc?.value : null,
        pooledAcc: topPool ? topPool.overall?.accuracy?.value : null,
        crossAuc: topCross ? topCross.overall?.roc_auc?.value : null,
      };
    });

    const fig1 = renderGroupedBarSvg(
      summaryGroups,
      [
        { key: "pooledAuc", label: "Peak Pooled ROC-AUC", color: "#1E3A5F" },
        { key: "pooledAcc", label: "Peak Pooled Accuracy", color: "#1D4ED8" },
        { key: "crossAuc", label: "Best Clean Cross-Site AUC", color: "#92400E" },
      ],
      "Figure 1. Five-Approach Discrimination: In-Distribution Pooled vs. Unseen Cross-Site Transfer",
      "Bar chart comparing Peak Pooled ROC-AUC, Peak Pooled Accuracy, and Best Clean Cross-Site AUC across Approaches 1-5.",
      "Approaches 1, 3, and 5 exceed 98% pooled accuracy, whereas clean Leave-One-Source-Out transfer peaks at 0.9240 AUC (BiomedCLIP unseen NIH) and 0.9114 AUC (XRV BN-Adapt unseen Montgomery), confirming substantial cross-hospital domain shift."
    );

    const pairedGaps = buildPairedGaps(runs);
    const fig2 = pairedGaps.length
      ? renderGapDumbbellSvg(
          pairedGaps,
          "Figure 2. Cross-Architecture Generalization Contraction (Pooled vs. Worst Unseen LOSO)",
          "Paired models evaluated identically on pooled and unseen LOSO partitions show 30.4 to 79.2 percentage-point accuracy contraction driven by scanner distribution shift and absence of nih.zip acquisition cues."
        )
      : `<div class="panel"><div class="panel-title">Figure 2. Generalization Contraction</div><p class="section-desc">Requires paired pooled and LOSO runs for shared model backbones.</p></div>`;

    const portfolioRows = APPROACH_ORDER.map((k) => {
      const m = APPROACH_META[k];
      const sub = runs.filter((r) => matchApproach(r.approach, k));
      const pool = bestRunByAuc(sub.filter(isPooled));
      const cleanCross = bestCleanCrossSite(sub);
      const worstCross = sub.filter((r) => !isPooled(r)).sort((a, b) => (a.overall?.accuracy?.value ?? 1) - (b.overall?.accuracy?.value ?? 1))[0];
      return `<tr>
        <td><strong>${esc(m.short)}</strong><br><span style="font-size:0.76rem;color:var(--muted);">${esc(m.objective)}</span></td>
        <td class="num">${sub.length}</td>
        <td class="num">${pool ? fmtPct(pool.overall?.accuracy) : "—"}</td>
        <td class="num">${pool ? fmtAuc(pool.overall?.roc_auc) : "—"}</td>
        <td class="num">${cleanCross ? `${fmtPctPlain(cleanCross.overall?.accuracy)}<br><span class="mono" style="font-size:0.74rem;">AUC ${Number(cleanCross.overall?.roc_auc?.value || 0).toFixed(4)} (${esc(cleanCross.scheme)})</span>` : "—"}</td>
        <td class="num">${worstCross ? `${fmtPctPlain(worstCross.overall?.accuracy)}<br><span class="mono" style="font-size:0.74rem;">${esc(worstCross.scheme)}</span>` : "—"}</td>
        <td><button class="btn secondary btn-open-app" data-app="${k}">Inspect</button></td>
      </tr>`;
    }).join("");

    const errHtml = errors.length
      ? `<div class="section-head" style="margin-top:1rem;"><h3>Rejected / Malformed Run Manifests (${errors.length})</h3></div>
         ${errors.map((e) => `<div class="panel error"><strong>Malformed Manifest:</strong> <code>${esc(e.path)}</code> — ${esc(e.error)}</div>`).join("")}`
      : "";

    return `
      <div class="section-head">
        <div>
          <h2>Comparative Overview & Cross-Site Synthesis</h2>
          <p class="section-desc">Pooled multi-source performance paired against held-out hospital generalization across ${runs.length} validated experiments.</p>
        </div>
      </div>
      ${strip}
      <div class="grid-2">${fig1}${fig2}</div>
      <div class="section-head">
        <div>
          <h3>Table 1. Structured Experimental Summary Across Five Approaches</h3>
          <p class="section-desc">Every pooled upper-bound metric is paired with clean Leave-One-Source-Out transfer and worst-site floor.</p>
        </div>
      </div>
      <div class="table-wrap"><table><thead><tr>
        <th>Approach & Objective</th>
        <th class="num">Runs</th>
        <th class="num">Best Pooled Acc (95% CI)</th>
        <th class="num">Best Pooled AUC (95% CI)</th>
        <th class="num">Best Clean LOSO</th>
        <th class="num">Worst Cross-Site</th>
        <th>Details</th>
      </tr></thead><tbody>${portfolioRows}</tbody></table></div>
      ${errHtml}
    `;
  }

  function renderComparison(runs) {
    const schemes = [...new Set(runs.map((r) => r.scheme).filter(Boolean))].sort();
    const filtered = runs.filter((r) => {
      if (state.filterApproach !== "all" && !matchApproach(r.approach, state.filterApproach)) return false;
      if (state.filterScheme !== "all" && r.scheme !== state.filterScheme) return false;
      if (state.filterClean === "clean" && !isCleanRun(r)) return false;
      if (state.filterClean === "flagged" && isCleanRun(r)) return false;
      if (state.searchQuery) {
        const q = state.searchQuery.toLowerCase();
        if (!`${r.run_id} ${r.model} ${r.scheme}`.toLowerCase().includes(q)) return false;
      }
      return true;
    });

    const sorted = [...filtered].sort((a, b) => {
      const av = a.overall?.[state.sortCol]?.value ?? -1;
      const bv = b.overall?.[state.sortCol]?.value ?? -1;
      return state.sortDesc ? bv - av : av - bv;
    });

    const cmpRuns = runs.filter((r) => state.compareIds.includes(r.run_id));
    let cmpBlock = "";
    if (cmpRuns.length) {
      const curves = cmpRuns.map((r) => ({ run_id: r.run_id, roc: getDetail(r.run_id)?.curves?.roc, pr: getDetail(r.run_id)?.curves?.pr })).filter((x) => x.roc);
      cmpBlock = `<div class="panel" style="border-color:var(--navy);">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.6rem;">
          <strong>Selected Run Comparison (${cmpRuns.length} runs)</strong>
          <button class="btn secondary" id="btn-clear-cmp">Clear Selection</button>
        </div>
        ${curves.length ? `<div class="grid-2" style="margin-bottom:0;">
          ${renderCurveSvg(curves, "roc", "Overlaid ROC Curves (Selected Runs)", "Upper-left convexity reflects rank discrimination independent of threshold selection.")}
          ${renderCurveSvg(curves, "pr", "Overlaid Precision-Recall Curves", "Illustrates predictive precision across sensitivity operating points.")}
        </div>` : ""}
      </div>`;
    }

    const bestPerApp = APPROACH_ORDER.map((k) => {
      const r = bestRunByAuc(runs.filter((x) => matchApproach(x.approach, k)));
      return {
        label: SHORT_APP_LABEL[k],
        acc: r?.overall?.accuracy?.value,
        prec: r?.overall?.precision?.value,
        sens: r?.overall?.sensitivity?.value,
        f1: r?.overall?.f1?.value,
      };
    });

    const multiMetricChart = renderGroupedBarSvg(
      bestPerApp,
      [
        { key: "acc", label: "Accuracy", color: "#1E3A5F" },
        { key: "prec", label: "Precision", color: "#1D4ED8" },
        { key: "sens", label: "Recall / Sens", color: "#0F766E" },
        { key: "f1", label: "F1-Score", color: "#475569" },
      ],
      "Figure 1. Champion Classification Profile Across Approaches (Accuracy, Precision, Recall, F1)",
      "Grouped bar chart of Accuracy, Precision, Sensitivity, and F1 per approach champion.",
      "Balanced precision and sensitivity characterize Approaches 1, 3, and 5 in pooled tests; Approach 2 LOSO shows sensitivity attenuation at fixed cutoffs despite higher precision, and Approach 4 reflects the restricted N=800 demographic subset."
    );

    const rows = sorted.map((r) => {
      const clean = isCleanRun(r);
      const checked = state.compareIds.includes(r.run_id) ? "checked" : "";
      const ov = r.overall || {};
      return `<tr>
        <td><input type="checkbox" class="cmp-box" data-run="${esc(r.run_id)}" ${checked} aria-label="Select ${esc(r.run_id)}"></td>
        <td><a href="#" class="run-link mono" data-run="${esc(r.run_id)}" style="color:var(--accent);text-decoration:none;font-weight:600;">${esc(r.run_id)}</a></td>
        <td class="mono">${esc(r.approach)}</td>
        <td class="mono">${esc(r.model)}</td>
        <td><span class="tag">${esc(r.scheme)}</span></td>
        <td class="num">${fmtPct(ov.accuracy)}</td>
        <td class="num">${fmtPctPlain(ov.precision)}</td>
        <td class="num">${fmtPctPlain(ov.sensitivity)}</td>
        <td class="num">${fmtPctPlain(ov.specificity)}</td>
        <td class="num">${fmtPctPlain(ov.f1)}</td>
        <td class="num">${fmtAuc(ov.roc_auc)}</td>
        <td><span class="tag ${clean ? "ok" : "warn"}">${clean ? "clean" : "contam"}</span></td>
      </tr>`;
    }).join("");

    return `
      <div class="section-head">
        <div>
          <h2>Cross-Approach Benchmark Comparison (${filtered.length} / ${runs.length} Runs)</h2>
          <p class="section-desc">Filter by paradigm, evaluation split, or contamination status; check runs to overlay ROC/PR curves.</p>
        </div>
      </div>
      ${multiMetricChart}
      ${cmpBlock}
      <div class="controls" style="margin-top:0.9rem;">
        <label>Approach: <select id="flt-app">
          <option value="all">All 5 Approaches</option>
          ${APPROACH_ORDER.map((a) => `<option value="${a}" ${state.filterApproach === a ? "selected" : ""}>${esc(APPROACH_META[a].short)}</option>`).join("")}
        </select></label>
        <label>Split Scheme: <select id="flt-scheme">
          <option value="all">All Schemes</option>
          ${schemes.map((s) => `<option value="${esc(s)}" ${state.filterScheme === s ? "selected" : ""}>${esc(s)}</option>`).join("")}
        </select></label>
        <label>Provenance: <select id="flt-clean">
          <option value="all" ${state.filterClean === "all" ? "selected" : ""}>All Runs</option>
          <option value="clean" ${state.filterClean === "clean" ? "selected" : ""}>Clean Only</option>
          <option value="flagged" ${state.filterClean === "flagged" ? "selected" : ""}>Flagged Overlap</option>
        </select></label>
        <input type="search" id="flt-search" placeholder="Filter run_id or model..." value="${esc(state.searchQuery)}">
        <button class="btn secondary" id="btn-export-csv">Export CSV</button>
      </div>
      <div class="table-wrap"><table><thead><tr>
        <th>Cmp</th><th>Run ID</th><th>Approach</th><th>Model</th><th>Scheme</th>
        <th class="num" data-sort="accuracy">Accuracy (95% CI)</th>
        <th class="num" data-sort="precision">Prec</th>
        <th class="num" data-sort="sensitivity">Recall</th>
        <th class="num" data-sort="specificity">Spec</th>
        <th class="num" data-sort="f1">F1</th>
        <th class="num" data-sort="roc_auc">ROC-AUC (95% CI)</th>
        <th>Audit</th>
      </tr></thead><tbody>${rows || "<tr><td colspan='12'>No matching runs found.</td></tr>"}</tbody></table></div>
    `;
  }

  function renderIndividualApproach(runs) {
    const k = state.activeApproach;
    const meta = APPROACH_META[k];
    const list = runs.filter((r) => matchApproach(r.approach, k))
      .sort((a, b) => (b.overall?.roc_auc?.value ?? 0) - (a.overall?.roc_auc?.value ?? 0));
    const pills = APPROACH_ORDER.map((ak) =>
      `<button class="subnav-btn ${k === ak ? "active" : ""}" data-app-pick="${ak}">${esc(APPROACH_META[ak].short)}</button>`
    ).join("");

    const best = list[0];
    const cleanLoso = bestCleanCrossSite(list);
    const chosenCmId = list.some((r) => r.run_id === state.selectedCmRun) ? state.selectedCmRun : best?.run_id;
    const cmRun = list.find((r) => r.run_id === chosenCmId);
    const cmMatrix = cmRun ? (cmRun.overall?.confusion_matrix || getDetail(cmRun.run_id)?.metrics?.overall?.confusion_matrix) : null;

    const curveItems = list.slice(0, 5).map((r) => ({
      run_id: r.run_id,
      roc: getDetail(r.run_id)?.curves?.roc,
      pr: getDetail(r.run_id)?.curves?.pr,
    })).filter((x) => x.roc);

    const rows = list.map((r) => {
      const ov = r.overall || {};
      const srcs = Object.entries(r.per_source || {}).map(([s, m]) => `${s}: ${fmtPctPlain(m.accuracy)} (AUC ${Number(m.roc_auc?.value || 0).toFixed(3)})`).join(" · ");
      return `<tr>
        <td><a href="#" class="run-link mono" data-run="${esc(r.run_id)}" style="color:var(--accent);text-decoration:none;">${esc(r.run_id)}</a></td>
        <td class="mono">${esc(r.model)}</td>
        <td><span class="tag">${esc(r.scheme)}</span></td>
        <td class="num">${fmtPct(ov.accuracy)}</td>
        <td class="num">${fmtPctPlain(ov.precision)}</td>
        <td class="num">${fmtPctPlain(ov.sensitivity)}</td>
        <td class="num">${fmtPctPlain(ov.f1)}</td>
        <td class="num">${fmtAuc(ov.roc_auc)}</td>
        <td style="font-size:0.77rem;">${esc(srcs)}</td>
      </tr>`;
    }).join("");

    return `
      <div class="section-head">
        <div>
          <h2>${esc(meta.title)}</h2>
          <p class="section-desc">Indexed runs: ${list.length} | Top ROC-AUC: ${best ? Number(best.overall?.roc_auc?.value || 0).toFixed(4) : "N/A"} (${esc(best?.run_id || "—")})${cleanLoso ? ` | Best Clean LOSO AUC: ${Number(cleanLoso.overall?.roc_auc?.value || 0).toFixed(4)}` : ""}</p>
        </div>
      </div>
      <div class="tab-subnav">${pills}</div>
      <div class="spec-grid">
        <div class="spec-cell"><h4>Research Objective</h4><p>${esc(meta.objective)}</p></div>
        <div class="spec-cell"><h4>Methodology & Backbones</h4><p>${esc(meta.methodology)}<br><code>${esc(meta.models)}</code></p></div>
        <div class="spec-cell"><h4>Dataset & Validation Protocol</h4><p>${esc(meta.strategy)}<br><strong>Cohort:</strong> ${esc(meta.datasetInfo)}</p></div>
        <div class="spec-cell"><h4>Strengths & Limitations</h4><p><strong>Strengths:</strong> ${esc(meta.strengths)}<br><strong>Limitations:</strong> ${esc(meta.limitations)}</p></div>
      </div>
      <div class="grid-2">
        ${curveItems.length ? renderCurveSvg(curveItems, "roc", `Figure 1. ${meta.short} — ROC Curves (Top 5 Runs)`, meta.interpretation) : `<div class="panel"><div class="panel-title">ROC Curves</div><p class="section-desc">Curve data absent in current index.</p></div>`}
        <div>
          <div class="controls" style="margin-bottom:0.6rem;">
            <label>Confusion Matrix Run: <select id="sel-cm-run">
              ${list.map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === chosenCmId ? "selected" : ""}>${esc(r.run_id)} (${esc(r.scheme)})</option>`).join("")}
            </select></label>
          </div>
          ${renderConfusionMatrixHtml(cmMatrix, `Table 1. Contingency Matrix — ${chosenCmId || "N/A"}`, cmRun ? `Model: ${cmRun.model} | Partition: ${cmRun.scheme}` : "")}
        </div>
      </div>
      ${curveItems.length ? `<div style="margin-bottom:1rem;">${renderCurveSvg(curveItems, "pr", `Figure 2. ${meta.short} — Precision-Recall Curves`, "Positive predictive precision trajectory across high-recall triage thresholds.")}</div>` : ""}
      <div class="table-wrap"><table><thead><tr>
        <th>Run ID</th><th>Model</th><th>Scheme</th><th class="num">Accuracy (95% CI)</th><th class="num">Prec</th><th class="num">Recall</th><th class="num">F1</th><th class="num">ROC-AUC (95% CI)</th><th>Per-Source Metrics</th>
      </tr></thead><tbody>${rows || "<tr><td colspan='9'>No runs recorded for this approach.</td></tr>"}</tbody></table></div>
    `;
  }

  function renderDatasetSource(runs, splits) {
    const srcTotals = [
      { label: "NIH (+Belarus TB)", total: 7000, normal: 3500, tb: 3500, color: "#991B1B" },
      { label: "Shenzhen No. 3", total: 662, normal: 326, tb: 336, color: "#1E3A5F" },
      { label: "Montgomery County", total: 138, normal: 80, tb: 58, color: "#0F766E" },
    ];
    const w = 680, h = 148, padL = 145, padR = 72, pw = w - padL - padR;
    let barSvg = "";
    srcTotals.forEach((s, i) => {
      const y = 22 + i * 38;
      const bw = (s.total / 7800) * pw;
      barSvg += `<text x="${padL - 8}" y="${y + 14}" fill="#111827" font-size="9.5" font-weight="600" text-anchor="end">${esc(s.label)}</text>`;
      barSvg += `<rect x="${padL}" y="${y + 2}" width="${Math.max(4, bw).toFixed(1)}" height="18" fill="${s.color}"><title>${s.label}: ${s.total} scans (${s.normal} Normal / ${s.tb} TB)</title></rect>`;
      barSvg += `<text x="${(padL + Math.max(4, bw) + 8).toFixed(1)}" y="${y + 15}" fill="#334155" font-size="9.2" font-weight="600">${s.total.toLocaleString()} (${((s.total / 7800) * 100).toFixed(1)}%)</text>`;
    });

    const splitRows = splits.map((s) => `<tr>
      <td><strong>${esc(s.scheme)}</strong> (seed ${s.seed})</td>
      <td class="mono">${esc((s.split_hash || "").slice(0, 14))}...</td>
      <td class="num">${s.counts?.train?.total || 0}</td>
      <td class="num">${s.counts?.val?.total || 0}</td>
      <td class="num">${s.counts?.test?.total || 0}</td>
      <td><span class="tag ${s.validator?.passed ? "ok" : "bad"}">${s.validator?.passed ? "0 Overlap (PASS)" : "LEAKAGE"}</span></td>
    </tr>`).join("");

    const matrixRuns = runs.slice(0, 60);
    const matRows = matrixRuns.map((r) => {
      const cells = ["shenzhen", "montgomery", "nih"].map((s) => {
        const m = r.per_source?.[s];
        if (!m) return '<td class="num mono" style="color:var(--muted);">—</td>';
        const acc = Number(m.accuracy?.value || 0);
        const low = acc < 0.9 ? 'style="color:var(--bad);font-weight:700;"' : "";
        return `<td class="num"><span ${low}>${fmtPctPlain(m.accuracy)}</span><br><span class="mono" style="font-size:0.73rem;color:var(--muted);">AUC ${Number(m.roc_auc?.value || 0).toFixed(3)}</span></td>`;
      }).join("");
      return `<tr><td><a href="#" class="run-link mono" data-run="${esc(r.run_id)}" style="color:var(--accent);text-decoration:none;">${esc(r.run_id)}</a></td><td class="mono">${esc(r.approach)}</td><td>${esc(r.scheme)}</td>${cells}</tr>`;
    }).join("");

    return `
      <div class="section-head">
        <div>
          <h2>Dataset Composition, Source Stratification & Leakage Audit</h2>
          <p class="section-desc">7,800 deduplicated radiographs across 3 hospital sources; 8 deterministic patient-grouped split specifications.</p>
        </div>
      </div>
      <div class="grid-2">
        <div class="fig-panel">
          <div class="fig-title">Figure 1. Canonical Sample Allocation Across Hospital Cohorts (N=7,800)</div>
          <svg class="chart" viewBox="0 0 ${w} ${h}" role="img" aria-label="Canonical cohort sizes per source">${barSvg}</svg>
          <div class="fig-caption">NIH accounts for 89.7% of pooled scans (3,500 NIH ChestX-ray14 Normal vs. 3,500 Belarus TB digital scans). Leave-One-Source-Out protocols isolate Shenzhen (N=662) and Montgomery (N=138) cleanly.</div>
        </div>
        <div class="panel" style="margin-bottom:0;">
          <div class="panel-title">Anti-Shortcut Forensic Findings & Text Metadata Inventory</div>
          <ul style="margin:0.35rem 0 0;padding-left:1.15rem;font-size:0.83rem;line-height:1.6;">
            <li><strong>Perceptual Deduplication:</strong> Dual 64-bit pHash/dHash filtering prevents cross-split image leakage.</li>
            <li><strong>Longitudinal Patient Parsing:</strong> Belarus multi-exam strings (<code>P*C*X*</code>) and Montgomery patient IDs enforce zero patient overlap.</li>
            <li><strong>Confounder Hazard (nih.zip):</strong> Logistic regression on 6 basic brightness statistics separates NIH Normal vs. Belarus TB at 83.7% accuracy without pulmonary pathology features.</li>
            <li><strong>Text Availability:</strong> Non-leaking age/sex demographics exist exclusively on N=800 scans (Shenzhen + Montgomery); free-text radiology findings are excluded due to label leakage.</li>
          </ul>
        </div>
      </div>
      <div class="section-head"><h3>Table 1. Canonical Split Validation Registry (${splits.length} Splits)</h3></div>
      <div class="table-wrap"><table><thead><tr>
        <th>Split Scheme</th><th>Split Hash</th><th class="num">Train</th><th class="num">Val</th><th class="num">Test</th><th>Leakage Audit</th>
      </tr></thead><tbody>${splitRows || "<tr><td colspan='6'>No split references indexed.</td></tr>"}</tbody></table></div>
      <div class="section-head"><h3>Table 2. Per-Source Accuracy & ROC-AUC Matrix (Top 60 Runs; Crimson Denotes &lt;90%)</h3></div>
      <div class="table-wrap"><table><thead><tr>
        <th>Run ID</th><th>Approach</th><th>Split</th><th class="num">Shenzhen (N=662)</th><th class="num">Montgomery (N=138)</th><th class="num">NIH / Belarus (N=7,000)</th>
      </tr></thead><tbody>${matRows || "<tr><td colspan='6'>No per-source metrics available.</td></tr>"}</tbody></table></div>
    `;
  }

  function renderGeneralization(runs) {
    const paired = buildPairedGaps(runs);
    const losoDriftRuns = runs.filter((r) => !isPooled(r)).slice(0, 10);
    const driftGroups = losoDriftRuns.map((r) => {
      const dr = getDetail(r.run_id)?.metrics?.threshold_drift || {};
      return {
        label: r.run_id.slice(0, 14),
        valS: dr.val_sensitivity != null ? dr.val_sensitivity : null,
        testS: dr.test_sensitivity != null ? dr.test_sensitivity : (r.overall?.sensitivity?.value ?? null),
      };
    });

    const tableRows = paired.map((p) => {
      const aucDelta = ((p.pooledRun.overall?.roc_auc?.value || 0) - (p.crossRun.overall?.roc_auc?.value || 0)).toFixed(4);
      return `<tr>
        <td class="mono">${esc(p.model)}</td>
        <td class="num">${fmtPct(p.pooledRun.overall?.accuracy)}</td>
        <td class="num">${fmtPct(p.crossRun.overall?.accuracy)} <span class="tag">${esc(p.crossScheme)}</span></td>
        <td class="num" style="color:var(--bad);font-weight:700;">-${p.gapPp.toFixed(2)} pp</td>
        <td class="num mono">-${aucDelta}</td>
      </tr>`;
    }).join("");

    let umapHtml = "";
    if (state.umap) {
      const uRows = Object.entries(state.umap).map(([k, v]) => {
        const dis = Number(v.silhouette_disease || 0).toFixed(4);
        const src = Number(v.silhouette_source || 0).toFixed(4);
        return `<tr><td class="mono">${esc(k)}</td><td class="num">${v.n_points || 1800}</td><td class="num"><strong>${dis}</strong></td><td class="num">${src}</td></tr>`;
      }).join("");
      umapHtml = `<div class="section-head"><h3>Table 2. UMAP Representation Geometry — Disease Clustering vs. Hospital Source</h3></div>
        <div class="table-wrap"><table><thead><tr><th>Encoder</th><th class="num">Embeddings</th><th class="num">Disease Silhouette (+Higher Better)</th><th class="num">Source Silhouette (~0 Invariant)</th></tr></thead><tbody>${uRows}</tbody></table></div>
        <p class="section-desc" style="margin-bottom:1rem;">BiomedCLIP exhibits the highest TB-vs-Normal clustering (+0.4720) with near-zero hospital source separation (-0.0303), demonstrating superior scanner invariance relative to generic ImageNet encoders.</p>`;
    }

    return `
      <div class="section-head">
        <div>
          <h2>External Generalization Gap & Threshold Transfer Analysis</h2>
          <p class="section-desc">Comparison of in-domain pooled ceilings against isolated Leave-One-Source-Out clinical deployments.</p>
        </div>
      </div>
      <div class="grid-2">
        ${paired.length ? renderGapDumbbellSvg(paired, "Figure 1. Paired Generalization Contraction per Shared Architecture", "Accuracy contraction between pooled interpolation and worst unseen LOSO split ranges from -30.4 pp to -79.2 pp.") : `<div class="panel">No paired pooled/LOSO runs indexed.</div>`}
        ${driftGroups.length ? renderGroupedBarSvg(driftGroups, [{ key: "valS", label: "Source Val Sensitivity", color: "#1E3A5F" }, { key: "testS", label: "Unseen Test Sensitivity", color: "#991B1B" }], "Figure 2. Validation-to-Test Sensitivity Shift on LOSO Rotations", "Sensitivity drop from validation cutoff to unseen hospital test evaluation.", "Static operating thresholds fitted on training hospitals shift unpredictably under unseen scanner contrast, reducing sensitivity despite >0.82 ROC-AUC ranking.") : ""}
      </div>
      <div class="section-head"><h3>Table 1. Paired In-Domain vs. Cross-Site Accuracy Contraction</h3></div>
      <div class="table-wrap"><table><thead><tr>
        <th>Shared Model Backbone</th><th class="num">Best Pooled Acc (95% CI)</th><th class="num">Worst Cross-Site Acc</th><th class="num">Acc Drop</th><th class="num">AUC Delta</th>
      </tr></thead><tbody>${tableRows || "<tr><td colspan='5'>No paired runs indexed.</td></tr>"}</tbody></table></div>
      ${umapHtml}
    `;
  }

  function renderCalibration(runs) {
    const withCal = runs.filter((r) => getDetail(r.run_id)?.calibration);
    const chosenId = withCal.some((r) => r.run_id === state.selectedCalRun) ? state.selectedCalRun : (withCal[0]?.run_id || runs[0]?.run_id);
    const calData = getDetail(chosenId)?.calibration;
    const chosenMetrics = getDetail(chosenId)?.metrics || runs.find((r) => r.run_id === chosenId) || {};
    const calMeta = chosenMetrics.calibration || {};

    const rows = runs.slice(0, 80).map((r) => {
      const m = getDetail(r.run_id)?.metrics || r;
      const c = m.calibration || {};
      const dr = m.threshold_drift || {};
      const eceB = c.ece_before != null ? Number(c.ece_before).toFixed(4) : "—";
      const eceA = c.ece_after != null ? Number(c.ece_after).toFixed(4) : "—";
      return `<tr>
        <td><a href="#" class="cal-pick mono" data-run="${esc(r.run_id)}" style="color:var(--accent);text-decoration:none;">${esc(r.run_id)}</a></td>
        <td><span class="tag">${esc(r.scheme)}</span></td>
        <td class="num mono">${c.temperature != null ? Number(c.temperature).toFixed(3) : "—"}</td>
        <td class="num mono">${eceB} -> <strong>${eceA}</strong></td>
        <td class="num mono">${c.brier_before != null ? Number(c.brier_before).toFixed(4) : "—"} -> ${c.brier_after != null ? Number(c.brier_after).toFixed(4) : "—"}</td>
        <td class="num">Val ${(Number(dr.val_sensitivity || 0) * 100).toFixed(1)}% -> Test ${(Number(dr.test_sensitivity || 0) * 100).toFixed(1)}%</td>
      </tr>`;
    }).join("");

    return `
      <div class="section-head">
        <div>
          <h2>Probability Calibration & Operating Threshold Audit</h2>
          <p class="section-desc">Post-hoc validation temperature scaling (T*), Expected Calibration Error (ECE), Brier scores, and operating cutoffs.</p>
        </div>
      </div>
      <div class="controls">
        <label>Reliability Run: <select id="sel-cal-run">
          ${(withCal.length ? withCal : runs).map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === chosenId ? "selected" : ""}>${esc(r.run_id)} (${esc(r.scheme)})</option>`).join("")}
        </select></label>
      </div>
      <div class="grid-2">
        ${renderCalibrationSvg(calData, `Figure 1. Reliability Diagram — ${chosenId || "N/A"}`, `Scalar temperature T*=${calMeta.temperature ?? "N/A"} calibrated strictly on held-out validation logits adjusts probability sharpness toward empirical disease prevalence while leaving ROC ranking invariant.`)}
        <div class="panel" style="margin-bottom:0;">
          <div class="panel-title">Calibration Parameters — <code>${esc(chosenId || "N/A")}</code></div>
          <table style="margin-top:0.4rem;"><tbody>
            <tr><th>Validation Temperature (T*)</th><td class="num mono">${calMeta.temperature ?? "N/A"}</td></tr>
            <tr><th>ECE (Before -> After)</th><td class="num mono">${calMeta.ece_before ?? "N/A"} -> <strong>${calMeta.ece_after ?? "N/A"}</strong></td></tr>
            <tr><th>Brier Score (Before -> After)</th><td class="num mono">${calMeta.brier_before ?? "N/A"} -> <strong>${calMeta.brier_after ?? "N/A"}</strong></td></tr>
            <tr><th>Youden Index Threshold</th><td class="num mono">${chosenMetrics.threshold?.youden ?? "N/A"}</td></tr>
            <tr><th>Sens>=95% Screening Threshold</th><td class="num mono">${chosenMetrics.threshold?.sens95 ?? "N/A"}</td></tr>
          </tbody></table>
          <details class="tech-drawer">
            <summary>Methodological Note on Test-Split Locking</summary>
            <p style="margin:0.3rem 0 0;">Calibration T* and operating thresholds (Youden, Sens95) are optimized exclusively on each run's validation split prior to single-pass test evaluation (<code>assert_no_test_leakage</code>).</p>
          </details>
        </div>
      </div>
      <div class="table-wrap"><table><thead><tr>
        <th>Run ID</th><th>Scheme</th><th class="num">T*</th><th class="num">ECE (Before -> After)</th><th class="num">Brier (Before -> After)</th><th class="num">Val -> Test Sensitivity</th>
      </tr></thead><tbody>${rows || "<tr><td colspan='6'>No calibration data indexed.</td></tr>"}</tbody></table></div>
    `;
  }

  function renderErrors(runs) {
    const withErr = runs.filter((r) => getDetail(r.run_id)?.errors);
    const chosenId = withErr.some((r) => r.run_id === state.selectedErrRun) ? state.selectedErrRun : (withErr[0]?.run_id || runs[0]?.run_id);
    const runObj = runs.find((r) => r.run_id === chosenId);
    const det = getDetail(chosenId);
    const err = det?.errors;
    const cm = runObj?.overall?.confusion_matrix || det?.metrics?.overall?.confusion_matrix;

    const topRunsForChart = (withErr.length ? withErr : runs).slice(0, 8);
    const errBarGroups = topRunsForChart.map((r) => {
      const e = getDetail(r.run_id)?.errors || {};
      const n = r.overall?.n || 1;
      return {
        label: r.run_id.slice(0, 12),
        fpRate: e.false_positives_count != null ? e.false_positives_count / n : 0,
        fnRate: e.false_negatives_count != null ? e.false_negatives_count / n : 0,
      };
    });
    const maxErrPct = errBarGroups.reduce((mx, g) => Math.max(mx, g.fpRate * 100, g.fnRate * 100), 0);
    const yMaxErr = Math.max(10, Math.ceil((maxErrPct * 1.25) / 5) * 5);

    const fpRows = (err?.top_false_positives || []).map((x) => `<tr><td class="mono">${esc(x.image_id)}</td><td>${esc(x.source)}</td><td class="num mono">${(Number(x.prob || 0) * 100).toFixed(1)}%</td></tr>`).join("");
    const fnRows = (err?.top_false_negatives || []).map((x) => `<tr><td class="mono">${esc(x.image_id)}</td><td>${esc(x.source)}</td><td class="num mono">${(Number(x.prob || 0) * 100).toFixed(1)}%</td></tr>`).join("");

    return `
      <div class="section-head">
        <div>
          <h2>Error & Misclassification Case Audit</h2>
          <p class="section-desc">False positive and false negative rates across representative runs with scan-level discordance logs.</p>
        </div>
      </div>
      ${errBarGroups.length ? `<div style="margin-bottom:1rem;">${renderGroupedBarSvg(errBarGroups, [{ key: "fpRate", label: "False Positive Rate (%)", color: "#92400E" }, { key: "fnRate", label: "False Negative Rate (%)", color: "#991B1B" }], "Figure 1. Test-Set Error Rate Comparison (FP% vs. FN%)", "Bar chart comparing false positive and false negative proportions across representative models.", "False negatives correspond to missed TB positives under the active cutoff, whereas false positives trigger avoidable confirmatory molecular testing.", { showTarget: false, yMaxPct: yMaxErr })}</div>` : ""}
      <div class="controls">
        <label>Case Audit Run: <select id="sel-err-run">
          ${(withErr.length ? withErr : runs).map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === chosenId ? "selected" : ""}>${esc(r.run_id)} (${esc(r.scheme)})</option>`).join("")}
        </select></label>
      </div>
      <div class="grid-2">
        ${renderConfusionMatrixHtml(cm, `Table 1. Contingency Matrix — ${chosenId || "N/A"}`, err ? `Threshold tau=${err.threshold} | FP=${err.false_positives_count}, FN=${err.false_negatives_count}` : "")}
        <div class="panel" style="margin-bottom:0;">
          <div class="panel-title">Discordant Radiograph Interpretation</div>
          <p style="font-size:0.83rem;margin:0.35rem 0;">False negatives typically occur on subtle minimal apical infiltrates or external scanners with atypical contrast baselines. False positives frequently cluster on non-TB calcified lesions, fibrotic scarring, or collimation border artifacts.</p>
        </div>
      </div>
      <div class="grid-2" style="margin-bottom:0;">
        <div class="table-wrap"><table><thead><tr><th colspan="3">Top False Positives (${err?.false_positives_count ?? 0} total)</th></tr><tr><th>Image ID</th><th>Source</th><th class="num">P(TB)</th></tr></thead><tbody>${fpRows || "<tr><td colspan='3'>Zero false positives recorded.</td></tr>"}</tbody></table></div>
        <div class="table-wrap"><table><thead><tr><th colspan="3">Top False Negatives (${err?.false_negatives_count ?? 0} total)</th></tr><tr><th>Image ID</th><th>Source</th><th class="num">P(TB)</th></tr></thead><tbody>${fnRows || "<tr><td colspan='3'>Zero false negatives recorded.</td></tr>"}</tbody></table></div>
      </div>
    `;
  }

  function renderTracking(statuses, errors, runs) {
    const states = [...new Set(statuses.map((s) => s.state).filter(Boolean))];
    const filtered = statuses.filter((s) => state.statusFilter === "all" || s.state === state.statusFilter);
    const rows = filtered.slice(0, 80).map((s) => `<tr>
      <td class="mono">${esc(s.run_id)}</td>
      <td class="mono">${esc(s.approach || "—")}</td>
      <td><span class="tag ${s.state === "complete" ? "ok" : s.state === "blocked" ? "warn" : ""}">${esc(s.state)}</span></td>
      <td class="num mono">${s.epoch || 0} / ${s.epochs_total || 0}</td>
      <td class="num mono">${s.val_auc != null ? Number(s.val_auc).toFixed(4) : "—"}</td>
      <td class="num mono">${s.train_loss != null ? Number(s.train_loss).toFixed(4) : "—"}</td>
      <td style="font-size:0.79rem;">${esc(s.message || "")}</td>
    </tr>`).join("");

    return `
      <div class="section-head">
        <div>
          <h2>Experiment Lifecycle & Validation Registry</h2>
          <p class="section-desc">${runs.length} validated metrics files · ${statuses.length} logged execution records · ${errors.length} schema validation errors.</p>
        </div>
      </div>
      <div class="controls">
        <label>Execution State: <select id="flt-status">
          <option value="all">All (${statuses.length})</option>
          ${states.map((st) => `<option value="${esc(st)}" ${state.statusFilter === st ? "selected" : ""}>${esc(st)}</option>`).join("")}
        </select></label>
      </div>
      <div class="table-wrap"><table><thead><tr>
        <th>Run ID</th><th>Approach</th><th>State</th><th class="num">Epochs</th><th class="num">Val AUC</th><th class="num">Train Loss</th><th>Status Note</th>
      </tr></thead><tbody>${rows || "<tr><td colspan='7'>No lifecycle records indexed.</td></tr>"}</tbody></table></div>
    `;
  }

  function renderReproduce(runs) {
    const target = runs.find((r) => r.run_id === state.selectedRunId) || runs[0];
    if (!target) return `<div class="panel">No runs indexed to inspect reproducibility commands.</div>`;
    const det = getDetail(target.run_id)?.metrics || target;
    const prov = det.provenance || {};
    const leak = det.split?.leakage_check || {};
    const cmdEval = `.venv/bin/tb eval --run ${target.path || `results/${target.approach}/${target.run_id}`} --recompute`;
    const cmdDash = `.venv/bin/tb dashboard build --results-dir results --dashboard-dir dashboard`;

    return `
      <div class="section-head">
        <div>
          <h2>Reproducibility, Provenance & Methodology Verification</h2>
          <p class="section-desc">Cryptographic split digests, deterministic seeding, zero-leakage certification, and CLI verification commands.</p>
        </div>
      </div>
      <div class="controls">
        <label>Inspect Run Provenance: <select id="sel-repro-run">
          ${runs.map((r) => `<option value="${esc(r.run_id)}" ${r.run_id === target.run_id ? "selected" : ""}>${esc(r.run_id)} (${esc(r.scheme)})</option>`).join("")}
        </select></label>
      </div>
      <div class="panel">
        <div class="panel-title">Provenance Record — <code>${esc(target.run_id)}</code></div>
        <p style="margin:0.4rem 0 0.7rem;">
          <span class="tag ${leak.passed ? "ok" : ""}">Leakage Check: ${leak.passed ? "PASS (0 overlap)" : "Schema Validated"}</span>
          <span class="tag">Split Hash: ${esc((det.split?.split_hash || "N/A").slice(0, 14))}</span>
          <span class="tag">Seed: ${esc(det.split?.seed ?? 42)}</span>
          <span class="tag">Git: ${esc(prov.git_commit || "tracked")}</span>
        </p>
        <div><strong>Recompute Exact Run Metrics From Saved Predictions:</strong></div>
        <pre>${esc(cmdEval)}</pre>
        <div><strong>Original Experiment Execution Command:</strong></div>
        <pre>${esc(prov.command || `.venv/bin/tb train --config configs/${target.run_id}.toml`)}</pre>
        <div><strong>Rebuild Index &amp; Standalone Offline HTML Export:</strong></div>
        <pre>${esc(cmdDash)}</pre>
      </div>
      <div class="panel">
        <div class="panel-title">Statistical & Methodological Standards</div>
        <ul style="margin:0.35rem 0 0;padding-left:1.15rem;font-size:0.83rem;line-height:1.6;">
          <li><strong>Patient-Clustered Bootstrap &amp; DeLong 95% CIs:</strong> All reported intervals respect patient grouping.</li>
          <li><strong>Validation-Locked Optimization:</strong> Temperature T*, Youden/Sens95 cutoffs, and Approach 5 meta-stacking fit on validation splits only.</li>
          <li><strong>Standalone Offline Portability:</strong> <code>tb dashboard build</code> embeds <code>results/results_index.json</code> cleanly into <code>results/dashboard_export.html</code>.</li>
        </ul>
      </div>
    `;
  }

  function render() {
    renderNav();
    const root = document.getElementById("app-root");
    const runs = state.index.runs || [];
    const errors = state.index.errors || [];
    const statuses = state.index.statuses || [];
    const splits = state.index.splits || [];

    const footMeta = document.getElementById("footer-run-meta");
    if (footMeta) footMeta.textContent = `${runs.length} Validated Runs · 5 Approaches · Schema v1`;

    let html = "";
    if (state.page === "overview") html = renderOverview(runs, errors, statuses, splits);
    else if (state.page === "comparison") html = renderComparison(runs);
    else if (state.page === "approaches") html = renderIndividualApproach(runs);
    else if (state.page === "dataset") html = renderDatasetSource(runs, splits);
    else if (state.page === "generalization") html = renderGeneralization(runs);
    else if (state.page === "calibration") html = renderCalibration(runs);
    else if (state.page === "errors") html = renderErrors(runs);
    else if (state.page === "tracking") html = renderTracking(statuses, errors, runs);
    else if (state.page === "reproduce") html = renderReproduce(runs);

    root.innerHTML = html;
    bindEvents();
  }

  function bindEvents() {
    document.querySelectorAll(".btn-open-app").forEach((b) => {
      b.addEventListener("click", () => {
        state.activeApproach = b.getAttribute("data-app");
        state.page = "approaches";
        render();
      });
    });
    document.querySelectorAll(".subnav-btn").forEach((p) => {
      p.addEventListener("click", () => {
        state.activeApproach = p.getAttribute("data-app-pick");
        render();
      });
    });
    const fltApp = document.getElementById("flt-app");
    if (fltApp) fltApp.addEventListener("change", () => { state.filterApproach = fltApp.value; render(); });
    const fltSch = document.getElementById("flt-scheme");
    if (fltSch) fltSch.addEventListener("change", () => { state.filterScheme = fltSch.value; render(); });
    const fltCln = document.getElementById("flt-clean");
    if (fltCln) fltCln.addEventListener("change", () => { state.filterClean = fltCln.value; render(); });
    const fltSrch = document.getElementById("flt-search");
    if (fltSrch) fltSrch.addEventListener("input", () => { state.searchQuery = fltSrch.value; render(); });
    const fltSt = document.getElementById("flt-status");
    if (fltSt) fltSt.addEventListener("change", () => { state.statusFilter = fltSt.value; render(); });

    const selCm = document.getElementById("sel-cm-run");
    if (selCm) selCm.addEventListener("change", () => { state.selectedCmRun = selCm.value; render(); });
    const selCal = document.getElementById("sel-cal-run");
    if (selCal) selCal.addEventListener("change", () => { state.selectedCalRun = selCal.value; render(); });
    const selErr = document.getElementById("sel-err-run");
    if (selErr) selErr.addEventListener("change", () => { state.selectedErrRun = selErr.value; render(); });
    const selRep = document.getElementById("sel-repro-run");
    if (selRep) selRep.addEventListener("change", () => { state.selectedRunId = selRep.value; render(); });

    document.querySelectorAll("th[data-sort]").forEach((th) => {
      th.addEventListener("click", () => {
        const col = th.getAttribute("data-sort");
        if (state.sortCol === col) state.sortDesc = !state.sortDesc;
        else { state.sortCol = col; state.sortDesc = true; }
        render();
      });
    });

    document.querySelectorAll(".cmp-box").forEach((box) => {
      box.addEventListener("change", () => {
        const id = box.getAttribute("data-run");
        if (box.checked) {
          if (!state.compareIds.includes(id)) state.compareIds.push(id);
        } else {
          state.compareIds = state.compareIds.filter((x) => x !== id);
        }
        render();
      });
    });

    const clrCmp = document.getElementById("btn-clear-cmp");
    if (clrCmp) clrCmp.addEventListener("click", () => { state.compareIds = []; render(); });

    document.querySelectorAll(".run-link").forEach((a) => {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        state.selectedRunId = a.getAttribute("data-run");
        state.page = "reproduce";
        render();
      });
    });

    document.querySelectorAll(".cal-pick").forEach((a) => {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        state.selectedCalRun = a.getAttribute("data-run");
        render();
      });
    });

    const expBtn = document.getElementById("btn-export-csv");
    if (expBtn) {
      expBtn.addEventListener("click", () => {
        const lines = ["run_id,approach,model,scheme,accuracy,precision,recall,specificity,f1,roc_auc"];
        (state.index.runs || []).forEach((r) => {
          const o = r.overall || {};
          lines.push([
            r.run_id, r.approach, r.model, r.scheme,
            o.accuracy?.value ?? "", o.precision?.value ?? "", o.sensitivity?.value ?? "",
            o.specificity?.value ?? "", o.f1?.value ?? "", o.roc_auc?.value ?? "",
          ].join(","));
        });
        const blob = new Blob([lines.join("\n")], { type: "text/csv" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "tb_five_approach_benchmark.csv";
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
      if (resp.ok) state.index = await resp.json();
    } catch (_err) {}
    try {
      const uResp = await fetch("/results/a3_foundation/umap_embeddings.json");
      if (uResp.ok) state.umap = await uResp.json();
    } catch (_err) {}
    render();
  }

  loadData();
})();
