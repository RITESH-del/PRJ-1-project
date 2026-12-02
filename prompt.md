TB Detection — Antigravity Master Execution Brief
Dec 1, 2026 · @Ishaan
1. Mission, success criteria and honesty rules
Mission: build the most accurate and most generalizable tuberculosis (TB) chest X-ray classifier possible on Shenzhen, Montgomery, NIH ChestX-ray14 and the private dataset, by running five independent approaches through one shared, leak-free evaluation harness, and show every result on a single dashboard.
How to read this document: it is written for Antigravity. The Orchestrator agent reads it end to end, then dispatches the sub-agents in Section 12 phase by phase (Section 13). Every phase ends at a gate; no phase starts until the previous gate passes.
Success criteria
#
Criterion
Target
1
Pooled multi-source test accuracy (Approach 1)
at least 95%, with ROC-AUC reported
2
Leave-one-source-out accuracy and AUC on each unseen source (Approach 2)
report honestly; goal is to beat the 76.74% / 0.8307 baseline on unseen Shenzhen
3
Per-source breakdown for every approach
mandatory; no pooled-only numbers
4
Five approaches, all runnable from one CLI and one config format
all five complete
5
Dashboard showing every approach, per-source results, calibration and live run status
complete and usable offline
6
Reproducibility
any result regenerates from a config file and a seed
Honesty rules (non-negotiable for every agent)
1.  Pooled and cross-site numbers are different claims. They are always shown side by side and labeled. A pooled 95%+ is never presented as generalization.
2.  No leakage. Splits are by patient, never by image. Before any training run, the split validator must report 0% patient overlap and 0 duplicate or near-duplicate images across train, validation and test.
3.  No fabricated data. Never invent report text, labels, patient IDs or metrics. If the private data has no report text, Approach 4 uses only real structured fields that exist, or is marked blocked.
4.  Thresholds are tuned on validation data only, never on test data, and never copied from a paper.
5.  Report what you got. If an approach underperforms, the result stays in the table. Failed experiments are logged, not deleted.
6.  Verify external claims. Model names, repos, licenses, weights and accuracy figures in this document come from earlier research and may be wrong or out of date. The Foundation-Model agent must confirm each one (repo exists, weights downloadable, license allows use) before building on it, and record what it found.
7.  Private data stays private. Private images, labels and metadata are never committed to Git, uploaded, or logged in plain text. Only aggregate metrics leave the GPU server.
8.  Research use only. This is a research system, not a diagnostic device. The dashboard and final report carry that statement.
2. Current repo state and known gaps
The project already has a working fine-tuning CLI and two headline results. Roughly three weeks of work (dated Nov 1 to Nov 23) exists only on the GPU server or a local machine, not in GitHub.
Repo: RITESH-del/PRJ-1-project (CLI package tb-detection-model, last pushed commit Nov 1). The Code Auditor must treat the GPU-server copy as the source of truth where it differs from GitHub, and must confirm every statement below against the real files.
What is known
• Dataset building from ZIP archives for NIH ChestX-ray14, Montgomery and Shenzhen, with patient-level splitting and archive flags for train, validation and test.
• Fine-tuning through a generic Hugging Face AutoModelForImageClassification path, configured by TOML. Variants seen: DINOv2 ViT-S/14 (frozen, top-2 blocks, top-4 blocks, 518-pixel input) and DenseNet121. ConvNeXt-Tiny runs exist in the report but not in the repo.
• Cross-hospital split: train on NIH + Montgomery, validate and test on held-out Shenzhen.
Results on record
Benchmark
Model
Accuracy
ROC-AUC
Where it lives
Cross-hospital (unseen Shenzhen)
DINOv2 at 518 px
76.74%
0.8307
committed in repo
Multi-site pooled (N = 1,170 test)
DINOv2
98.46%
0.999
PDF report only; no scripts, configs or checkpoints in repo
Multi-site pooled
ConvNeXt-Tiny
in report
in report
PDF report only
The 98.46% pooled figure and the 76.74% cross-hospital figure measure different things. The gap between them is the central finding to explain, not hide.
Gaps this brief closes
1.  Pooled-benchmark code, configs and ConvNeXt runs are not version-controlled.
2.  Only one of three leave-one-source-out rotations has been run.
3.  The private dataset is not yet a tested source in any experiment.
4.  No chest-X-ray-specific pretrained backbone has been tried (DINOv2 is general-domain self-supervised).
5.  No ensemble, no foundation vision-language model, no report-text supervision.
6.  No unified dashboard or single results table across approaches.
Open items the user must supply
Item
Needed by
Why
Path or mount of the private dataset on the GPU server
Phase 1
data loading
Whether the private set has patient IDs
Phase 1
patient-level splitting; if absent, the agent must flag the risk and propose a safe grouping
Whether the private set has report text or structured fields
Phase 5 (Approach 4)
decides if Approach 4 runs
GPU model, VRAM count and any job time limit
Phase 0
batch sizes, resolution and model choices
Hugging Face and Google access for MedSigLIP terms
Phase 4
gated weights
3. Global engineering standards and target repo layout
Every agent follows these standards. The QA agent rejects any pull request that breaks them.
Standards
• Language and tooling: Python 3.10 or newer, PyTorch, Hugging Face transformers, timm, torchxrayvision, scikit-learn, pandas. Pin versions in pyproject.toml and a lock file.
• Config-driven: every run is one TOML (or YAML) file. No hard-coded paths, seeds, hyperparameters or dataset names in code.
• Reproducible: fixed seeds for Python, NumPy and PyTorch; deterministic dataloader workers; the full resolved config, git commit hash, package versions and split hash are saved with every run.
• Typed and linted: type hints on public functions, ruff and black clean, mypy on core modules.
• Tested: pytest with unit tests for split logic, leakage validator, metrics, transforms and the ensemble combiner. Minimum 80% coverage on core/ modules.
• Logged: structured JSON logs per run; one metrics.json, one predictions.csv (image id, source, patient id, label, probability), one config.resolved.toml per run.
• Safe to resume: training checkpoints every epoch and resumes from the last one after a server job is killed.
• Small commits: one logical change per commit, conventional commit messages, work on feature branches, merge only after QA sign-off.
• Documented: a README with install, data layout, one-command quickstart for each approach, and a results table that is generated, not hand-typed.
Target repository layout
The Code Auditor adapts this to the real structure; names below are targets, not a claim about what exists today.
PRJ-1-project/
  pyproject.toml
  README.md
  configs/
    base.toml
    approach1_pooled/        *.toml per model
    approach2_loso/          one TOML per held-out source per model
    approach3_foundation/
    approach4_privileged/
    approach5_ensemble/
  src/tb_detection/
    core/                    shared code used by every approach
      data/                  archive readers, manifests, patient-level splitter, leakage validator, dedup
      transforms/            CLAHE, resize, normalize, scanner-style augmentation
      models/                registry: HF, timm, torchxrayvision, Ark, CheXFound, MedSigLIP, CheXficient
      train/                 trainer, schedulers, early stopping, checkpoint and resume
      eval/                  metrics, per-source breakdown, calibration, threshold selection, bootstrap CIs
      tracking/              run registry, results.json writer
    approaches/
      a1_pooled/  a2_loso/  a3_foundation/  a4_privileged/  a5_ensemble/
    cli.py                   tb data | train | eval | ensemble | report | dashboard
  dashboard/                 static app that reads results/
  results/                   one folder per run, plus results_index.json
  tests/
  docs/                      audit report, decisions log, final report
Datasets and label conventions
Source
Role
Notes the Data agent must verify
Shenzhen
TB and normal
patient ID parsing from filenames; image count and class balance
Montgomery
TB and normal
same checks; tiny dataset, so confidence intervals must be wide
NIH ChestX-ray14
non-TB negatives and other findings
how the earlier pipeline maps NIH labels to the TB-versus-not task; record this mapping exactly
Private
TB and normal
format, patient IDs, labels, any report text or structured fields
The label mapping for every source is written once in configs/base.toml and a document in docs/, then reused by all five approaches.
4. Phase 0: code audit and refactor checklist
Owner: Code Auditor, then Refactor Engineer. Output: docs/audit_report.md, a refactored core/, and a green test suite. Nothing in Phases 1 to 5 starts until this gate passes.
Step 0.1: recover the missing work
On the GPU server, find every script, config, checkpoint, report and notebook produced after Nov 1, including the multi-site pooled benchmark and the ConvNeXt-Tiny runs. Commit code and configs to a branch recover/nov-work. Commit only metrics and reports for results; large checkpoints go to a path recorded in docs/artifacts.md, not to Git. Reproduce the 98.46% pooled figure and the 76.74% cross-hospital figure from the recovered configs. If either number cannot be reproduced within 0.5 percentage points, record it as a finding.
Step 0.2: audit checklist
The Code Auditor inspects every item and records pass, fail or not applicable, with file and line references.
Area
What to check
Data leakage
split by patient ID; ID parsing correct per source; no patient in two splits; no duplicate or near-duplicate images across splits (perceptual hash); the same patient's images from different dates grouped together
Label logic
NIH-to-TB label mapping is correct and documented; no class inversion; class balance logged per split and per source
Preprocessing
train and eval transforms differ only by augmentation; normalization statistics match the backbone's pretraining; grayscale to 3-channel handling is consistent; resolution matches the model's expected input
Training loop
validation used only for model selection and early stopping; the test set is touched once per run; learning-rate schedule and warmup; layer-wise learning-rate decay for ViTs; mixed precision is correct; gradient clipping; class imbalance handled (weighted loss or sampling)
Metrics
accuracy, ROC-AUC, PR-AUC, sensitivity, specificity, F1 and MCC computed from saved probabilities; threshold chosen on validation only; confidence intervals by bootstrap over patients
Reproducibility
seeds set everywhere; config saved with each run; deterministic flags documented with their cost
Code quality
duplicated logic, dead code, hard-coded paths, missing type hints, missing tests, silent exception handling
Performance
dataloader bottlenecks, unnecessary image re-decoding (cache preprocessed tensors or use a fast decode path), GPU utilization
Security and privacy
private data paths excluded by .gitignore; no patient identifiers in logs
Step 0.3: refactor
The Refactor Engineer fixes every failed item, in this order: leakage and label bugs first, then training and metrics, then structure. Rules:
• Move shared logic into src/tb_detection/core/ (Section 3). Approaches contain only what is unique to them.
• Keep the existing CLI commands working, or provide a documented migration, so the earlier results stay reproducible.
• Add a regression test that fails on each bug found.
• Record every change and its reason in docs/decisions.md.
Gate 0
• Audit report exists and every failed item is fixed or explicitly deferred with a reason.
• Both earlier results reproduce, or the gap is documented.
• pytest, ruff and mypy pass; coverage on core/ is at least 80%.
• The leakage validator reports 0 overlap on the recovered splits.
5. Phase 1: shared foundation
Owner: Data Engineer, Eval Engineer. Output: one data layer, one split library, one preprocessing module and one evaluation harness that all five approaches import. Build this once; duplicated versions across approaches would make results incomparable.
1.1 Data layer
• Read each source into a manifest (manifest.parquet): image_id, source, patient_id, label, original_label, path, width, height, split_group. All later steps use the manifest, never raw folders.
• Parse patient IDs per source. If the private set has none, the Data Engineer stops and raises it as an open item; the fallback is to group by the strongest available key (study ID, acquisition date plus site) and mark the results as lower confidence.
• Compute a perceptual hash for every image and write near-duplicate clusters to dedup_report.csv. Duplicates are forced into the same split.
1.2 Split library
One function builds all splits, from a seed and a config, and writes a split file with its own hash so any run can prove which split it used.
Split scheme
Used by
Definition
pooled
Approach 1, 3, 4, 5
patient-level, stratified by label and by source, 70 / 15 / 15; five seeds or five folds for variance
loso_<source>
Approach 2
train and validation from the other sources (validation is a patient-level slice of the training sources); the whole held-out source is the test set
loso_all
Approach 2
every rotation over Shenzhen, Montgomery, private, and NIH where it makes sense
The leakage validator runs automatically before every training run and fails the run on any patient overlap or duplicate overlap across splits.
1.3 Preprocessing and augmentation
• Base pipeline: grayscale to 3-channel, lung-aware resize to the model's input size (224, 448, 518 or 512 as the model requires), model-specific normalization.
• CLAHE as a switchable step.
• Scanner-style augmentation as a switchable group: random gamma and contrast, brightness shifts, gaussian noise and blur, simulated resolution loss, random crop and scale, small rotation. No horizontal flips unless the audit shows they are safe for the labeling (heart position matters for some tasks).
• Optional lung-mask cropping with a pretrained segmentation model, as an ablation only. Montgomery ships lung masks that can be used to check segmentation quality.
1.4 Evaluation harness
One function, evaluate(run), used by every approach. It reads saved probabilities and the split file and writes metrics.json.
• Overall and per-source: accuracy, balanced accuracy, ROC-AUC, PR-AUC, sensitivity, specificity, precision, F1, MCC.
• Operating points: threshold at Youden's J and at 95% sensitivity, both selected on validation data only, then applied to test.
• Calibration: expected calibration error, reliability curve, Brier score, plus temperature scaling fitted on validation.
• Uncertainty: 95% bootstrap confidence intervals resampled by patient. Montgomery is small, so its intervals will be wide; that is expected and must be shown.
• Error analysis: list of the top false positives and false negatives with source and probability, and Grad-CAM overlays for a fixed sample of each.
• Output contract: the exact JSON schema is in Section 14. The dashboard reads only this schema.
Gate 1
• Manifest, split files and dedup report exist for all sources, including private.
• Leakage validator passes on every split scheme.
• A smoke-test run (tiny model, 1 epoch, small subset) trains, evaluates and writes a valid metrics.json end to end.
• Unit tests cover the splitter, validator, metrics and calibration code.
6. Approach 1: pooled multi-source fine-tuning
Question it answers: how accurate can a single model be when trained and tested on a patient-level split of all sources pooled together? This is the 95%+ target and the baseline every other approach is compared against.
Owner: Training Engineer A. Split: pooled, five seeds. Prerequisite: Gate 1.
Model grid
Run
Backbone
Pretraining
Input
Why
1a
DenseNet121
TorchXRayVision (chest X-ray)
224
cheap, strong chest-specific baseline
1b
DINOv2 ViT-S/14
self-supervised, general
518
reproduces the existing 98.46% result under the new harness
1c
DINOv2 ViT-B/14
self-supervised, general
518
larger capacity if VRAM allows
1d
ConvNeXt-Tiny
ImageNet
224
reproduces the existing report result
1e
ConvNeXt-Small or EfficientNetV2-S
ImageNet
384
stronger convolutional reference
1f
Swin-Tiny or Swin-Base
ImageNet
224
hierarchical transformer reference
The Foundation-Model agent adds chest-X-ray-pretrained encoders in Approach 3; this approach keeps the established backbones so the comparison is clean.
Training recipe (applies to every run unless an ablation changes it)
• AdamW, cosine schedule with 5% warmup, weight decay 0.05, gradient clipping at 1.0, mixed precision (bf16 where supported).
• Layer-wise learning-rate decay of about 0.75 for transformers; head learning rate 10 times the backbone rate; start from 1e-4 for the head and 1e-5 to 5e-5 for the backbone, then tune on validation.
• Fine-tuning depth ablation: frozen, last 2 blocks, last 4 blocks, full.
• Loss: cross-entropy with class weights, then compare against focal loss and label smoothing of 0.05.
• Sampling: source-balanced and class-balanced mini-batches, so the large source does not dominate.
• Augmentation ablation: none, CLAHE only, scanner-style only, both.
• Early stopping on validation ROC-AUC, patience 8; keep the best checkpoint by validation AUC.
• Hyperparameter search: Optuna, 20 to 30 trials per model family on validation only, then retrain the best configuration across five seeds.
• Test-time augmentation: evaluate with and without; report both.
Deliverables
• results/a1_pooled/<run_id>/ for every run with the files in Section 14.
• A ranked table: model by augmentation by depth, with mean and standard deviation over five seeds.
• The per-source accuracy table. Any source below 90% accuracy is flagged on the dashboard even when the pooled number is above 95%.
Gate 2a
• Best Approach 1 configuration reaches at least 95% pooled test accuracy, or the report states what was tried and the best figure reached.
• The existing DINOv2 and ConvNeXt results are reproduced within confidence intervals under the new harness, or the difference is explained.
• All numbers regenerate from configs with one command.
7. Approach 2: leave-one-source-out cross-site generalization
Question it answers: how well does a model perform on a hospital or scanner it has never seen? This is the honest generalization number. Expect it to be well below Approach 1; the size of the gap is the finding.
Owner: Training Engineer B. Prerequisite: Gate 1. Runs in parallel with Approach 1.
Rotations
Held-out test source
Train and validation sources
Status today
Shenzhen
NIH + Montgomery + private
partly done (NIH + Montgomery only): 76.74% / 0.8307
Montgomery
NIH + Shenzhen + private
not run
Private
NIH + Shenzhen + Montgomery
not run; the most important rotation for the project's real goal
NIH
Shenzhen + Montgomery + private
run only if the NIH-to-TB label mapping makes the test meaningful; the Data Engineer decides and documents it
Validation for each rotation is a patient-level slice of the training sources, never the held-out source. Model and threshold selection must not look at the held-out source.
Techniques to compare (each against the plain fine-tune baseline)
1.  Chest-X-ray pretraining: TorchXRayVision DenseNet121 and the Approach 3 foundation encoders, fine-tuned on the training sources. Earlier research reported this as the largest single external-AUC gain.
2.  CLAHE and scanner-style augmentation, as in Section 5.
3.  Per-image intensity standardization (histogram matching or percentile clipping) to reduce scanner contrast differences.
4.  Domain-adversarial training (DANN) with source as the domain label.
5.  Group DRO or source-balanced sampling to protect the worst-performing source.
6.  Style randomization (frequency-domain or random-convolution augmentation).
7.  Test-time batch-norm adaptation for CNNs, applied only with unlabeled target images, with the choice reported clearly.
8.  Linear probe on frozen foundation features, which often generalizes better than full fine-tuning.
Run each technique on the two strongest backbones only, to keep compute bounded; the Orchestrator may widen the set if time allows.
Reporting
• A source-by-technique matrix of accuracy and ROC-AUC with confidence intervals.
• Worst-source score (the lowest accuracy across rotations) and mean across rotations as the two headline numbers.
• Calibration on the unseen source before and after temperature scaling fitted on the training-side validation set. Report how far the threshold chosen on validation drifts on the unseen source.
• A short explanation of the pooled-to-cross-site gap: which source is hardest, what error patterns appear, and what the Grad-CAM overlays show (for example, attention on scanner markers or text labels).
Gate 2b
• All rotations that are valid are complete and use the same models and seeds as Approach 1 where applicable.
• The matrix and worst-source figures are in results/a2_loso/ and visible on the dashboard.
• At least one technique beats the plain baseline on the worst source, or the report states that none did.
8. Approach 3: chest X-ray foundation models
Question it answers: do encoders pretrained on large chest X-ray collections beat general-domain backbones, both pooled and cross-site, and how much of that comes from the embeddings alone?
Owner: Foundation-Model Engineer. Prerequisite: Gate 1. Runs after Approach 1 has its first working loop, in parallel with Approach 4.
Step 3.0: verify before building
The candidate list below came from earlier web research and has not been checked. For each candidate the agent records, in docs/foundation_models.md: repository URL, license, weights location and access terms, expected input size and normalization, parameter count, and whether the weights were pretrained on any dataset used here (Shenzhen especially). A candidate with unclear license or unavailable weights is dropped and the reason logged.
Candidates
Candidate
Type
Notes to verify
TorchXRayVision DenseNet121
CNN, chest X-ray supervised
pip package; confirm which weight set (for example all, nih, chexpert) and the label overlap with test data
Ark+ (jlianglab/Ark)
open chest X-ray foundation model
reported to include Shenzhen in pretraining; if confirmed, Shenzhen results with this model must be flagged as contaminated
CheXFound (RPIDIAL/CheXFound)
ViT-L, self-supervised on about 987K chest X-rays
check pretraining sources for overlap with test data
CheXficient (cwangrun/CheXficient)
data-efficient vision-language
reported pretraining exposure to VinDr-CXR; check Montgomery and Shenzhen exposure
MedSigLIP (Google HAI-DEF)
400M vision and 400M text encoder, 448 px
gated access; needs terms acceptance and a Hugging Face token from the user
BiomedCLIP
general biomedical vision-language
baseline for domain-specific versus general medical
DINOv2 and OpenCLIP
general-domain references
the control group
Contamination rule: if a foundation model saw a test source during pretraining, that source's results for that model carry a visible contamination flag on the dashboard and are excluded from the model's cross-site ranking.
Evaluation protocol
For each verified model, run all of the following on both the pooled split and every leave-one-source-out rotation:
1.  Zero-shot with text prompts, for vision-language models only. Try several prompt templates and report the spread, since results are prompt-sensitive.
2.  Linear probe: freeze the backbone, train only a logistic-regression or small linear head on extracted embeddings. Cache embeddings once to make this fast.
3.  Partial fine-tune: last 2 and last 4 blocks, with layer-wise learning-rate decay.
4.  Full fine-tune at the model's native resolution.
5.  Parameter-efficient fine-tune (LoRA) for the largest models if full fine-tuning does not fit in memory.
Analysis to produce
• Zero-shot versus linear probe versus fine-tune for each model: how much accuracy comes from the embedding alone.
• Threshold stability: the audit in earlier research found that a threshold tuned for 95% sensitivity on one dataset often fails on others. Measure sensitivity and specificity drift at the validation-selected threshold on each unseen source.
• Embedding visualization (UMAP) colored by source and by label, to show whether embeddings cluster by scanner or by disease.
Gate 3
• At least three verified chest X-ray or medical foundation models evaluated with all applicable protocol steps.
• Contamination flags and access issues documented.
• Best foundation model compared with the best Approach 1 and Approach 2 models on the same splits.
9. Approach 4: privileged report-text supervision
Question it answers: does training with structured clinical text, used only at training time and dropped at inference, improve cross-site generalization of an image-only model?
Owner: Multimodal Engineer. Prerequisite: Gate 1 and the data-availability check below.
Step 4.0: data-availability check (decides whether this approach runs)
The Data Engineer inventories what real text or structured fields exist per source: Shenzhen and Montgomery ship short clinical metadata files (age, sex, findings notes); NIH has finding labels and basic demographics; the private set is unknown. Write the result to docs/text_availability.md as a table of source, field, coverage percent.
Outcome
Action
Real text or structured fields cover at least two sources
run Approach 4 on those sources; train only on images that have the text
Coverage is partial
run on the covered subset and report the subset size; never impute missing text
No usable text anywhere
mark Approach 4 blocked on the dashboard with the reason; do not fabricate report text
Templated text built from real structured fields (for example "male, 45, right upper lobe opacity, TB positive") is allowed because every word comes from a real field. Text generated by a language model from the label alone is not allowed, since it leaks the label.
Method
The reference is the structured-report supervision work from the antani-lab group, reported to release code. The Multimodal Engineer verifies that repository exists and its license permits reuse, and otherwise implements the method from the paper description.
1.  Image encoder (best backbone from Approaches 1 and 3) plus a frozen text encoder (for example a clinical or biomedical BERT or the text tower of a verified vision-language model).
2.  Training loss: classification loss on the image branch, plus an alignment loss (contrastive or cosine) between image embedding and text embedding of the same case, with weight tuned on validation.
3.  Inference uses the image branch only. The text branch and its loss are removed, and the saved model must run without any text input.
4.  Ablations: alignment weight (0, 0.1, 0.5, 1.0); text field subsets; text dropout; freeze versus unfreeze text encoder.
Evaluation
• Same splits, seeds and harness as Approach 1 and 2: pooled, plus leave-one-source-out for every rotation where the held-out source has no text needed at test time (image-only inference makes this valid).
• Compare against the same image backbone trained without text. The difference between the two is the effect of text supervision; report it with confidence intervals.
• Leakage check: confirm no text field encodes the label directly (for example a field that literally says TB). Remove any field that does and document it.
Gate 4
• Either complete results with the with-text versus without-text comparison, or a blocked status with the documented reason.
• Inference path verified as image-only by a test that runs the exported model with no text inputs.
10. Approach 5: ensemble and stacking
Question it answers: how much accuracy and robustness does combining diverse models add on top of the best single model, in pooled and cross-site settings?
Owner: Ensemble Engineer. Prerequisite: Gates 2a, 2b and 3 (and Gate 4 if Approach 4 produced models). Runs last because it consumes saved predictions.
Principle
Ensembles are built from the saved predictions.csv files of earlier runs on identical splits, so no retraining is needed and every ensemble is exactly reproducible. Every member model must have been trained on the same training sources and evaluated on the same test sources for a given comparison.
Members and combiners
Ensemble
Members
Combiner
E1 simple average
best model from each family: chest X-ray CNN, DINOv2, ConvNeXt or Swin, best foundation model
mean of probabilities
E2 weighted average
same as E1
weights fitted on validation by maximizing AUC, constrained non-negative
E3 rank average
same as E1
mean of within-source ranks; reduces calibration differences between models
E4 stacking
same as E1 plus linear-probe heads
logistic regression on validation-set probabilities; nested cross-validation to avoid optimistic estimates
E5 embedding ensemble
frozen embeddings from two or three foundation models, concatenated
gradient-boosted trees (XGBoost or LightGBM) with strong regularization
E6 diverse-technique ensemble
members from different Approach 2 techniques
best of the combiners above
Rules
• Combiner weights and stacking models are fitted on validation data only. For leave-one-source-out, validation comes from the training-side sources, so the held-out source is never seen.
• Member selection is greedy forward selection on validation, with a cap of five members, to avoid overfitting the ensemble to validation.
• Report diversity: pairwise prediction correlation and disagreement rate between members, to show why the ensemble helps or does not.
• Re-calibrate the final ensemble with temperature scaling on validation and report calibration before and after.
• Compare with the single best model by paired bootstrap on patients; claim an improvement only if the confidence interval excludes zero.
Deliverables
• results/a5_ensemble/ with predictions, metrics and a member-weights file per ensemble and per split.
• A final leaderboard across all five approaches (Section 14) with the pooled score and the worst-source cross-site score side by side.
• A written recommendation: which single model and which ensemble to deploy, under what threshold, and with what caveats.
Gate 5
• All six ensembles evaluated on the pooled split and on every valid rotation.
• Improvement over the best single model is stated with a confidence interval, including when the answer is no improvement.
11. Dashboard specification
Owner: Dashboard Engineer. Starts: as soon as the results schema in Section 14 is frozen (end of Phase 1), using mock data, then switches to real results as they arrive. Goal: one place where the user can see and independently verify all five approaches.
Architecture
• A static web app (Vite with React or plain TypeScript, and a charting library such as Plotly or ECharts) that reads only files under results/. No server logic, no database. It must work offline.
• tb dashboard build regenerates results/results_index.json by scanning every run folder, validating each metrics.json against the schema, and rejecting malformed runs with a visible error rather than hiding them.
• tb dashboard serve serves the app on the GPU server; the user opens it through an SSH port forward. A single-file HTML export is also produced for sharing aggregate results.
• Live status: every training run writes status.json (state, epoch, last validation AUC, loss, ETA, GPU memory) every 30 seconds; the dashboard polls it every 10 seconds.
• Private data never appears: no private image thumbnails or identifiers. Grad-CAM galleries show public-source images only; private cases show aggregate counts.
Pages
Page
Contents
Overview
five approach cards with status (not started, running, complete, blocked), best pooled accuracy and AUC, best worst-source cross-site accuracy, and a one-line interpretation; a persistent banner stating that pooled and cross-site numbers are different claims
Leaderboard
every run in one sortable, filterable table (approach, model, pretraining, augmentation, split, seeds); pooled score and worst-source score side by side; contamination and reproduction flags
Approach 1 pages to 5
one page per approach: run table, ablation charts, per-source bars, ROC and PR curves, confusion matrices, calibration plots, and the approach-specific analysis from its section
Source matrix
rows are test sources (Shenzhen, Montgomery, private, NIH), columns are approaches or models, cells are accuracy and AUC with confidence intervals; this is the table that decides the winner
Generalization gap
for each model, pooled accuracy versus leave-one-source-out accuracy, with the gap annotated
Calibration and thresholds
reliability curves, expected calibration error, and threshold drift: sensitivity and specificity at the validation-selected threshold on each unseen source
Error analysis
false positive and false negative tables, Grad-CAM gallery (public sources only), and a failure-mode summary
Data and splits health
per-source counts and class balance, split sizes, leakage validator results, near-duplicate report, patient counts
Runs and live status
running and queued jobs with progress, loss and AUC curves, resource use, and a log tail
Reproduce
for any selected run: config, git commit, seed, split hash, package versions and the exact command that regenerates it
Verification features (so the user can check every approach)
• Verify panel on every run: leakage validator passed, split hash matches the split file, metrics recomputed from predictions.csv match metrics.json within 1e-6, config hash recorded.
• Recompute button's backing command: the page shows tb eval --run <run_id> --recompute; the Dashboard Engineer adds a CI check that runs it for every run.
• Claim checker: a panel that flags any headline number lacking its paired cross-site number, or any approach showing only pooled metrics.
• Compare mode: select two or more runs to overlay curves and see paired-bootstrap differences with confidence intervals.
• Export: CSV of the leaderboard and PNG or SVG of every chart for the final report.
Acceptance tests
• Loads from a folder containing mock results for all five approaches, and then from real results, with no code change.
• Malformed or missing metrics.json shows a clear error card, not a blank page.
• Passes a Lighthouse accessibility score of at least 90; charts have text alternatives; colors are color-blind safe.
• Playwright smoke tests visit every page and check that key elements render.
12. Sub-agent roles, ownership and prompts
Thirteen agents work under one Orchestrator. Each agent owns specific paths, works on its own Git branch, and communicates with others only through files: the contract files in Section 14 and a handoff note in docs/handoffs/. Agents never edit another agent's files; they open a request in docs/requests/ instead.
Roster
Agent
Section
Branch
Owns
Prerequisite
Done when
Orchestrator
all
main (merges only)
task board, GPU budget, merges, gate decisions
none
Section 14 definition of done is met
Code Auditor
4
audit/phase0
docs/audit_report.md, recovered work branch
none
Step 0.1 and 0.2 complete, report written
Refactor Engineer
4
refactor/core
src/tb_detection/core/ (structure), docs/decisions.md
Code Auditor handoff
Gate 0 passes
Data Engineer
5
feat/data
core/data/, core/transforms/, manifests, splits, docs/text_availability.md
Gate 0
Gate 1 data items pass
Eval Engineer
5
feat/eval
core/eval/, core/tracking/, results schema
Gate 0
Gate 1 eval items pass and schema is frozen
Training Engineer A
6
feat/a1-pooled
approaches/a1_pooled/, configs/approach1_pooled/
Gate 1
Gate 2a passes
Training Engineer B
7
feat/a2-loso
approaches/a2_loso/, configs/approach2_loso/
Gate 1
Gate 2b passes
Foundation-Model Engineer
8
feat/a3-foundation
approaches/a3_foundation/, core/models/ registry additions, docs/foundation_models.md
Gate 1
Gate 3 passes
Multimodal Engineer
9
feat/a4-privileged
approaches/a4_privileged/
Gate 1 and Data Engineer text report
Gate 4 passes (results or blocked)
Ensemble Engineer
10
feat/a5-ensemble
approaches/a5_ensemble/, leaderboard builder
Gates 2a, 2b, 3
Gate 5 passes
Dashboard Engineer
11
feat/dashboard
dashboard/, tb dashboard commands
schema frozen
all acceptance tests pass on real results
QA Verifier
all
qa/verify
tests/, CI, independent reproduction scripts
runs at every gate
signs off each gate in docs/gates/
Report Writer
14
docs/final-report
docs/final_report.md, README results table
Gate 5
report published
Prompt template
The Orchestrator fills this in for each agent from the roster and pastes it as that agent's task.
You are the {ROLE} agent on the TB chest X-ray detection project.
Read the master brief: Section 1 (honesty rules), Section 3 (standards),
Section {N} (your work) and Section 14 (results contract).
Work only on branch {BRANCH}. Edit only: {OWNS}.
Do not start until {PREREQUISITE} is confirmed by reading docs/handoffs/ and docs/gates/.
Goal: complete everything in your section; you are done when: {DONE_WHEN}.
Before finishing: run pytest, ruff and mypy; fix failures.
Write docs/handoffs/{ROLE}.md with: what changed, commands to reproduce,
result paths, open issues, and any assumption you made.
Rules: never fabricate data, labels, text or metrics. Never commit private data.
If blocked, write the blocker in your handoff file and stop; do not guess.
If you need a change in another agent's files, open docs/requests/{TO}-{TOPIC}.md.
Orchestrator duties
• Keep a task board (docs/task_board.md) with every task, owner, status and gate.
• Run agents in parallel wherever the phase plan in Section 13 allows; hold an agent whose prerequisite gate has not passed.
• Own the GPU budget: at most the number of concurrent jobs the VRAM supports, queued through one job queue (a lock directory or a scheduler such as Slurm if the college server provides one). No agent launches training outside the queue. Training is preemption-safe, so a killed job resumes.
• Merge a branch only after the QA Verifier signs off and the branch rebases cleanly on main.
• Resolve conflicting requests and record every decision in docs/decisions.md.
• Stop the project and ask the user when an open item from Section 2 blocks a gate.
QA Verifier duties (independent of the builders)
• At every gate, re-run the leakage validator and a randomly chosen run from each approach from its saved config, and compare the metric to the recorded one. A mismatch of more than 0.5 percentage points blocks the gate.
• Recompute every metrics.json from predictions.csv.
• Check the honesty rules: no pooled-only headline, no threshold chosen on test data, no private data in Git, contamination flags present where Section 8 requires them.
• Write docs/gates/gate_<n>.md with pass or fail per criterion and the evidence.


TB Detection: Antigravity Master Execution Brief, Part 2
Sections 13 to 16 · Dec 1, 2026 · Continues Sections 1 to 12 of the Master Execution Brief. Append this after Section 12, or upload both together. Section numbers, gate names and role names match Part 1.
13. Phase plan, gates and scheduling
The Orchestrator uses this section to decide who runs when. Phase numbers are labels that match the open-items table in Section 2. Phases 2 and 3 run in parallel, and Phases 4 and 5 run in parallel. A gate is passed only when the QA Verifier writes docs/gates/gate_<n>.md with every criterion marked pass.
13.1 Phase table
Phase
Name
Agents
Prerequisite
Gate
Runs in parallel with
0
Audit, recovery, refactor
Code Auditor, then Refactor Engineer, QA Verifier
Open items 1 to 3 below answered
Gate 0
none
1
Shared foundation
Data Engineer, Eval Engineer, QA Verifier
Gate 0
Gate 1
none
1b
Dashboard skeleton on mock data
Dashboard Engineer
Results schema frozen (Section 14)
none; acceptance tests at the end
Phases 2 to 6
2
Approach 1: pooled
Training Engineer A
Gate 1
Gate 2a
Phase 3
3
Approach 2: leave-one-source-out
Training Engineer B
Gate 1
Gate 2b
Phase 2
4
Approach 3: foundation models
Foundation-Model Engineer
Gate 1 and a first working Approach 1 loop
Gate 3
Phase 5
5
Approach 4: privileged text
Multimodal Engineer, Data Engineer (text inventory)
Gate 1 and docs/text_availability.md
Gate 4
Phase 4
6
Approach 5: ensemble
Ensemble Engineer
Gates 2a, 2b, 3 (and 4 if models exist)
Gate 5
none
7
Dashboard completion, final report
Dashboard Engineer, Report Writer, QA Verifier
Gate 5
Final gate
none
13.2 Order of work inside each phase
1.  Phase 0: recover the Nov 1 to Nov 23 work, reproduce both headline results, run the audit checklist, refactor, add regression tests.
2.  Phase 1: manifests, patient parsing, perceptual-hash dedup, split library, leakage validator, transforms, evaluation harness, smoke test. The Eval Engineer freezes the results schema at the end of this phase.
3.  Phase 2 and 3: start with the cheapest runs (1a, 1d, and the Shenzhen rotation) to validate the pipeline, then widen. Hyperparameter search runs on one seed. Only the best configuration per model family is repeated over five seeds.
4.  Phase 4: run Step 3.0 verification for every candidate before any training. Cache embeddings once and reuse them for zero-shot and linear-probe runs.
5.  Phase 5: run the text-availability check first. If the result is blocked, the Multimodal Engineer writes the blocked status and the Orchestrator frees that GPU budget.
6.  Phase 6: no training. Build ensembles only from saved predictions.csv files.
7.  Phase 7: the Dashboard Engineer switches from mock data to real results with no code change. The Report Writer generates the results table from results_index.json, never by hand.
13.3 GPU budget and queue rules
• All training goes through one job queue. If the college server offers Slurm, use it. Otherwise use a lock-directory queue implemented in core/tracking/.
• Concurrency is set by the Orchestrator from the VRAM figure supplied by the user. Default: one job per GPU.
• Priority order when the queue is full: smoke tests, then Approach 1 and 2 baseline runs, then Approach 3 verification and linear probes, then ablations, then hyperparameter searches, then five-seed repeats, then optional techniques.
• Every job is time-boxed. The Orchestrator sets a per-run wall-clock cap in the config. A job that exceeds it is stopped, its checkpoint is kept, and the run is marked timeout in the results, not deleted.
• If the server enforces a job time limit, all trainers must checkpoint every epoch and resume from the last checkpoint (Section 3).
• Compute-saving rules: Optuna trials use at most 30 percent of the normal epochs with early pruning. The Orchestrator may drop the two largest model variants (1c, 1e) if the budget is short, and must log that decision in docs/decisions.md.
13.4 Gate procedure
1.  The owning agent writes its handoff file in docs/handoffs/ and opens its branch for review.
2.  The QA Verifier runs the gate checks from Section 12 and the gate-specific criteria from Sections 4 to 10.
3.  The QA Verifier writes docs/gates/gate_<n>.md with pass or fail per criterion and the evidence (command, output, file path).
4.  On pass, the Orchestrator rebases and merges the branch to main, updates docs/task_board.md and releases dependent agents.
5.  On fail, the owning agent fixes the listed items. After two failed attempts at the same gate, the Orchestrator stops and asks the user with a short summary of what is failing and the options.
13.5 Stop-and-ask conditions
The Orchestrator pauses all affected work and asks the user when:
• an open item from Section 2 is unanswered and blocks the next gate;
• the private dataset has no patient identifiers (the grouping fallback needs the user's approval);
• either earlier headline result cannot be reproduced within 0.5 percentage points and the cause is not found after one investigation cycle;
• a foundation model needs gated access that only the user can accept;
• a leakage validator failure cannot be traced to a fixable cause;
• two agents request conflicting changes and the decision affects scope.
While paused, unaffected phases keep running.
13.6 Task board format
docs/task_board.md is a table maintained only by the Orchestrator.
Task id
Description
Owner
Branch
Status
Gate
Blocked by
Updated
Status values: not_started, running, in_review, done, blocked, failed_logged.
14. Results contract and definition of done
This contract is frozen by the Eval Engineer at the end of Phase 1. After freezing, only the Orchestrator may approve a change, and any change must bump schema_version and ship a migration for existing runs. The dashboard, the ensemble builder, the QA Verifier and the Report Writer read only these files.
14.1 Run folder layout
results/<approach>/<run_id>/
  config.resolved.toml
  metrics.json
  predictions.csv
  split_ref.json
  status.json
  env.json
  logs/train.jsonl
  curves.json
  calibration.json
  errors.json
  gradcam/            public-source images only
  checkpoints/        listed in docs/artifacts.md, never in Git
run_id format: <approach>__<model>__<pretrain>__<aug>__<depth>__<split>__s<seed>, for example a1__densenet121__xrv__clahe_scanner__full__pooled__s2.
14.2 metrics.json schema (version 1)
{
  "schema_version": 1,
  "run_id": "string",
  "approach": "a1|a2|a3|a4|a5",
  "model": "string",
  "pretraining": "string",
  "augmentation": "none|clahe|scanner|clahe_scanner",
  "finetune_depth": "frozen|last2|last4|full|lora|linear_probe|zero_shot",
  "split": {
    "scheme": "pooled|loso_shenzhen|loso_montgomery|loso_private|loso_nih",
    "split_hash": "string",
    "seed": 0,
    "leakage_check": {"patient_overlap": 0, "duplicate_overlap": 0, "passed": true}
  },
  "test_sources": ["shenzhen"],
  "train_sources": ["nih", "montgomery", "private"],
  "threshold": {
    "youden": 0.0,
    "sens95": 0.0,
    "selected_on": "validation",
    "used": "youden|sens95"
  },
  "overall": {
    "n": 0, "n_patients": 0,
    "accuracy": {"value": 0.0, "ci95": [0.0, 0.0]},
    "balanced_accuracy": {"value": 0.0, "ci95": [0.0, 0.0]},
    "roc_auc": {"value": 0.0, "ci95": [0.0, 0.0]},
    "pr_auc": {"value": 0.0, "ci95": [0.0, 0.0]},
    "sensitivity": {"value": 0.0, "ci95": [0.0, 0.0]},
    "specificity": {"value": 0.0, "ci95": [0.0, 0.0]},
    "precision": {"value": 0.0, "ci95": [0.0, 0.0]},
    "f1": {"value": 0.0, "ci95": [0.0, 0.0]},
    "mcc": {"value": 0.0, "ci95": [0.0, 0.0]}
  },
  "per_source": {
    "shenzhen": { "same fields as overall": "..." }
  },
  "calibration": {
    "ece_before": 0.0, "ece_after": 0.0,
    "brier_before": 0.0, "brier_after": 0.0,
    "temperature": 1.0,
    "fitted_on": "validation"
  },
  "threshold_drift": {
    "val_sensitivity": 0.0, "val_specificity": 0.0,
    "test_sensitivity": 0.0, "test_specificity": 0.0
  },
  "flags": {
    "contaminated_sources": [],
    "reproduction_status": "original|reproduced|not_reproduced",
    "timeout": false,
    "low_confidence_grouping": false
  },
  "provenance": {
    "git_commit": "string",
    "config_hash": "string",
    "created_utc": "ISO-8601",
    "command": "string"
  }
}
Rules: every numeric metric carries a bootstrap CI resampled by patient. per_source is mandatory. A metrics file without per_source, without split.leakage_check or without provenance is rejected by tb dashboard build.
14.3 predictions.csv
Columns, in this order: image_id, source, patient_id, split, label, prob_raw, prob_calibrated, fold_or_seed. The split column takes train, val or test. Private rows use a salted hash in patient_id and no file path. Metrics must be recomputable from this file alone within 1e-6.
14.4 split_ref.json
{
  "scheme": "string",
  "seed": 0,
  "split_hash": "sha256 of the sorted list of (image_id, split)",
  "manifest_hash": "string",
  "counts": {"train": {}, "val": {}, "test": {}},
  "patients": {"train": 0, "val": 0, "test": 0},
  "validator": {"patient_overlap": 0, "duplicate_overlap": 0, "passed": true}
}
14.5 status.json (written every 30 seconds while running)
{
  "run_id": "string",
  "state": "queued|running|complete|failed|timeout|blocked",
  "epoch": 0, "epochs_total": 0,
  "val_auc": 0.0, "train_loss": 0.0,
  "eta_seconds": 0,
  "gpu_mem_mb": 0,
  "updated_utc": "ISO-8601",
  "message": "string"
}
Blocked approaches write a status.json with state: blocked and a message that states the reason.
14.6 results_index.json and leaderboard
tb dashboard build scans every run folder, validates each metrics.json, and writes results/results_index.json with one entry per run (id, approach, model, scheme, headline metrics, flags, paths) plus an errors list for rejected runs. The leaderboard is derived from this index with two headline columns shown together:
• pooled score: best pooled test accuracy and ROC-AUC, mean and standard deviation over seeds;
• cross-site score: the worst accuracy across valid leave-one-source-out rotations, and the mean across rotations.
Rows for models with contaminated sources keep their numbers but show the contamination flag and are excluded from the cross-site ranking (Section 8).
14.7 CLI contract
All commands read a config file and a seed, and write only inside results/ and docs/.
Command
Purpose
tb data build --config <toml>
build manifest, dedup report and a split file
tb data validate --split <split_ref.json>
run the leakage validator, exit non-zero on any overlap
tb train --config <toml>
train one run, with checkpoint and resume
tb eval --run <run_id> [--recompute]
write or recompute metrics from predictions
tb embed --config <toml>
cache embeddings for linear probes and zero-shot
tb ensemble --config <toml>
build one ensemble from saved predictions
tb report --out docs/final_report.md
generate the results tables and figures
tb dashboard build / tb dashboard serve
index results, serve the app
tb queue submit/status/cancel
interact with the job queue
14.8 Definition of done for the whole project
The Orchestrator declares the project complete only when every line is true, and the QA Verifier signs the final gate in docs/gates/gate_final.md.
1.  All gates 0, 1, 2a, 2b, 3, 4 (results or blocked with reason) and 5 are signed.
2.  Approach 1 has a ranked table over five seeds, with a statement of whether the pooled 95 percent target was met.
3.  Approach 2 has every valid rotation complete, with worst-source and mean scores, and a written explanation of the gap to pooled results.
4.  Approach 3 evaluated at least three verified foundation models with zero-shot (where applicable), linear probe, partial fine-tune and full fine-tune, with contamination flags.
5.  Approach 4 has a with-text versus without-text comparison or a documented blocked status.
6.  Approach 5 has all six ensembles evaluated, with paired-bootstrap comparison against the best single model.
7.  Every approach reports per-source metrics. No headline number appears without its paired cross-site number.
8.  The dashboard shows all five approaches on real results, passes the acceptance tests in Section 11, and the Verify panel is green for every run.
9.  Every result regenerates from a config and a seed with one command, and the QA reproduction check is within 0.5 percentage points.
10.  README.md has install, data layout and one-command quickstarts for each approach, with a generated results table.
11.  No private data in Git history, logs, dashboard or exports. The QA Verifier runs a repository scan to confirm.
12.  The final report and dashboard both carry the research-use-only statement.
15. Risks, assumptions and kickoff inputs
15.1 Risk register
The Orchestrator reviews this table at every gate and adds new rows as risks appear.
Risk
Likelihood
Impact
Mitigation
Owner
Recovered work cannot reproduce 98.46 percent or 76.74 percent
Medium
High
Record as a finding, diff configs and splits against the PDF report, check for an earlier leakage bug, rerun on fixed splits
Code Auditor
The 98.46 percent pooled result was inflated by image-level leakage or near-duplicates
Medium
High
Perceptual-hash dedup, patient-level validation, rerun under the new harness and report the new number whatever it is
Data Engineer
Private set has no patient IDs
Unknown
High
Stop and ask the user. Fallback grouping by study or acquisition key, results marked low confidence
Data Engineer
Pooled accuracy is carried by one easy source
High
Medium
Per-source table, dashboard flag for any source below 90 percent
Eval Engineer
Montgomery is tiny, so its metrics are noisy
Certain
Medium
Patient-level bootstrap CIs always shown, no ranking decisions made on Montgomery alone
Eval Engineer
Foundation model saw a test source during pretraining
High for Shenzhen
High
Contamination flag, exclusion from cross-site ranking
Foundation-Model Engineer
Gated weights or a repo are unavailable, or a license forbids use
Medium
Medium
Drop the candidate, log the reason, use the next candidate
Foundation-Model Engineer
The research figures in this brief are outdated or wrong
Medium
Medium
Honesty rule 6: verify before building
Foundation-Model Engineer
GPU time runs out
Medium
High
Queue priority order in 13.3, drop the largest variants, log decisions
Orchestrator
Scanner markers or text labels drive predictions (shortcut learning)
Medium
High
Grad-CAM review, optional lung-mask cropping ablation, source-balanced sampling
Training Engineer B
Threshold chosen on validation fails on unseen source
High
Medium
Report threshold drift, recalibrate only with validation data from the training side
Eval Engineer
Ensemble overfits the validation set
Medium
Medium
Cap of five members, nested CV for stacking, paired bootstrap before claiming a gain
Ensemble Engineer
Private data leaks into Git, logs or dashboard
Low
Severe
.gitignore, repository scan in QA, hashed IDs, aggregate-only exports
QA Verifier
Agents edit each other's files and create merge conflicts
Medium
Low
Path ownership, requests in docs/requests/, Orchestrator-only merges
Orchestrator
15.2 Working assumptions (change only with user approval)
• The task is binary: TB versus not TB. The NIH-to-TB mapping is defined once by the Data Engineer and approved by the user.
• Accuracy at the Youden threshold is the headline accuracy. Sensitivity at 95 percent sensitivity is reported alongside it.
• Five seeds is the standard for final configurations. Fewer seeds are used only during search.
• The college GPU server has no outbound internet by default. If so, the user pre-downloads weights and the Foundation-Model Engineer lists the exact files needed.
15.3 Kickoff questions for the user
The Orchestrator asks these in one message before dispatching any agent, and records the answers in docs/decisions.md.
1.  Where is the private dataset on the GPU server, and in what format?
2.  Does it contain patient IDs? If not, what study, date or site keys exist?
3.  Does it contain report text or structured fields such as age, sex or findings?
4.  What GPU model and how many, how much VRAM, and what is the job time limit?
5.  Is a job scheduler such as Slurm available, and does the server have internet access?
6.  Where are the Nov 1 to Nov 23 files (scripts, configs, checkpoints, notebooks) stored?
7.  Can the user accept the MedSigLIP terms on Hugging Face and supply a token?
8.  Are there deadlines, for example a report or review date?
16. Final report, Orchestrator kickoff prompt and handoffs
16.1 Final report outline (docs/final_report.md)
Written by the Report Writer from results_index.json. No hand-typed numbers.
1.  Summary: the pooled result and the cross-site result side by side, and the main conclusion.
2.  Data: sources, counts, class balance, patient counts, dedup findings, label mapping, text availability.
3.  Method: shared harness, splits, leakage controls, preprocessing, metrics, threshold and calibration policy.
4.  Approach 1 results: ranked table, ablations, per-source breakdown.
5.  Approach 2 results: source-by-technique matrix, worst-source score, the gap explanation, Grad-CAM findings.
6.  Approach 3 results: model verification table, zero-shot versus probe versus fine-tune, contamination, threshold stability, UMAP.
7.  Approach 4 results: with-text versus without-text comparison, or the blocked reason.
8.  Approach 5 results: ensembles, diversity, paired-bootstrap comparisons.
9.  Cross-approach leaderboard and the recommendation: which model and which ensemble, what threshold, what caveats.
10.  Limitations and failed experiments, including every run that underperformed.
11.  Reproduction guide: commands, config paths, split hashes, environment.
12.  Statement: research use only, not a diagnostic device.
16.2 Handoff note template (docs/handoffs/<ROLE>.md)
# Handoff: <ROLE>
Date:
Branch and last commit:
What changed:
Commands to reproduce:
Result paths:
Tests run (pytest, ruff, mypy) and outcome:
Assumptions made:
Open issues and blockers:
Requests to other agents (links to docs/requests/):
16.3 Request note template (docs/requests/<TO>-<TOPIC>.md)
# Request to <TO> from <FROM>
What is needed:
Why it is needed:
Files affected:
Urgency and which gate it blocks:
16.4 Gate note template (docs/gates/gate_<n>.md)
# Gate <n>
Date and verifier:
| Criterion | Result (pass/fail) | Evidence (command, output, path) |
Reproduction check: run id, recorded metric, reproduced metric, difference
Honesty rules check: pooled-only headline, test-set thresholds, private data in Git, contamination flags
Decision: pass or fail, and required fixes
16.5 Orchestrator kickoff prompt
Paste this as the first message to the Orchestrator agent after uploading Parts 1 and 2.
You are the Orchestrator for the TB chest X-ray detection project.
Read the full Master Execution Brief (Sections 1 to 16) before doing anything.

1. Ask the user the kickoff questions in Section 15.3 in one message and wait.
2. Create docs/task_board.md, docs/decisions.md and the folders docs/handoffs,
   docs/requests and docs/gates.
3. Dispatch agents using the prompt template in Section 12, phase by phase,
   following the plan in Section 13. Do not start a phase before its gate
   has passed. Run parallel phases in parallel.
4. Own the GPU queue and budget (Section 13.3). No training outside the queue.
5. At each gate, ask the QA Verifier to sign off before merging.
6. Stop and ask the user for the conditions in Section 13.5.
7. Never fabricate data, labels, text or metrics. Never commit private data.
8. Report progress to the user after every gate in five lines or fewer:
   gate result, best pooled score, best worst-source cross-site score,
   blockers, next phase.
Begin with the kickoff questions.
16.6 Dispatch checklist per agent
Before sending a task to any agent, the Orchestrator confirms:
• the prerequisite gate file exists and says pass;
• the agent's branch name and owned paths are filled in from the roster in Section 12;
• the agent has the exact config paths and result paths it needs from the earlier handoffs;
• the expected GPU usage is registered with the queue;
• the stop-and-ask conditions relevant to this agent are included in the task text.