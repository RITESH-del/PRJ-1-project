# TB Detection Master Execution Task Board

Maintained strictly by the Orchestrator. Status values: `not_started`, `running`, `in_review`, `done`, `blocked`, `failed_logged`.

| Task id | Description | Owner | Branch | Status | Gate | Blocked by | Updated |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `T0.1` | Phase 0 Step 0.1 & 0.2: Recover Nov 1–23 work to `recover/nov-work`, catalog checkpoints in `docs/artifacts.md`, reproduce 98.46% pooled & 76.74% cross-hospital results, write `docs/audit_report.md` | Code Auditor | `audit/phase0` | `done` | `Gate 0` | None | 2026-12-01 |
| `T0.2` | Phase 0 Step 0.3: Refactor shared code into `src/tb_detection/core/`, fix failed audit items, add regression tests, update `docs/decisions.md` | Refactor Engineer | `refactor/core` | `done` | `Gate 0` | `T0.1` | 2026-12-01 |
| `T0.3` | Gate 0 verification: leakage check, reproduction check (+/- 0.5 pp), pytest/ruff/mypy, >=80% core coverage | QA Verifier | `qa/verify` | `done` | `Gate 0` | `T0.2` | 2026-12-01 |
| `T1.1` | Phase 1: Manifest (`manifest.parquet`), per-source patient ID parsing, pHash dedup (`dedup_report.csv`), splits, transforms, `docs/text_availability.md` | Data Engineer | `feat/data` | `done` | `Gate 1` | `Gate 0` | 2026-12-01 |
| `T1.2` | Phase 1: Shared evaluation harness (`evaluate(run)`), per-source metrics, operating points, calibration, bootstrap CIs, freeze Section 14 schema | Eval Engineer | `feat/eval` | `done` | `Gate 1` | `Gate 0` | 2026-12-01 |
| `T1.3` | Gate 1 verification: manifests, leakage validator on all split schemes, end-to-end smoke test, unit tests | QA Verifier | `qa/verify` | `done` | `Gate 1` | `T1.1`, `T1.2` | 2026-12-01 |
| `T1b.1` | Phase 1b: Build static dashboard skeleton on mock data (`dashboard/`, `tb dashboard build/serve`, verification panels) | Dashboard Engineer | `feat/dashboard` | `running` | `Final gate` | `T1.2` (schema frozen) | 2026-12-01 |
| `T2.1` | Phase 2: Approach 1 pooled multi-source fine-tuning grid (`1a`–`1f`), ablations, Optuna search, 5-seed runs (`results/a1_pooled/`) | Training Engineer A | `feat/a1-pooled` | `running` | `Gate 2a` | `Gate 1` | 2026-12-01 |
| `T2.2` | Gate 2a verification: reproduce metrics, >=95% pooled check, config regeneration | QA Verifier | `qa/verify` | `not_started` | `Gate 2a` | `T2.1` | 2026-12-01 |
| `T3.1` | Phase 3: Approach 2 leave-one-source-out rotations (Shenzhen, Montgomery, NIH) + domain adaptation techniques (`results/a2_loso/`) | Training Engineer B | `feat/a2-loso` | `running` | `Gate 2b` | `Gate 1` | 2026-12-01 |
| `T3.2` | Gate 2b verification: all valid rotations, worst-source & calibration drift checks | QA Verifier | `qa/verify` | `not_started` | `Gate 2b` | `T3.1` | 2026-12-01 |
| `T4.1` | Phase 4: Verify foundation model candidates (`docs/foundation_models.md`), contamination checks, zero-shot / probe / fine-tune / LoRA (`results/a3_foundation/`) | Foundation-Model Engineer | `feat/a3-foundation` | `not_started` | `Gate 3` | `Gate 1`, first `T2.1` loop | 2026-12-01 |
| `T4.2` | Gate 3 verification: >=3 verified foundation models, contamination flags, fairness check | QA Verifier | `qa/verify` | `not_started` | `Gate 3` | `T4.1` | 2026-12-01 |
| `T5.1` | Phase 5: Approach 4 privileged report-text supervision on Shenzhen + Montgomery structured metadata (or blocked status per `docs/text_availability.md`) | Multimodal Engineer | `feat/a4-privileged` | `not_started` | `Gate 4` | `Gate 1`, `T1.1` (`docs/text_availability.md`) | 2026-12-01 |
| `T5.2` | Gate 4 verification: with-text vs without-text CI comparison & image-only inference check | QA Verifier | `qa/verify` | `not_started` | `Gate 4` | `T5.1` | 2026-12-01 |
| `T6.1` | Phase 6: Approach 5 ensembles `E1`–`E6` from saved `predictions.csv`, diversity, temperature scaling, paired bootstrap (`results/a5_ensemble/`) | Ensemble Engineer | `feat/a5-ensemble` | `not_started` | `Gate 5` | `Gate 2a`, `Gate 2b`, `Gate 3`, `Gate 4` | 2026-12-01 |
| `T6.2` | Gate 5 verification: all 6 ensembles evaluated, bootstrap CIs verified | QA Verifier | `qa/verify` | `not_started` | `Gate 5` | `T6.1` | 2026-12-01 |
| `T7.1` | Phase 7: Switch dashboard to real `results_index.json`, run Lighthouse & Playwright acceptance tests | Dashboard Engineer | `feat/dashboard` | `not_started` | `Final gate` | `Gate 5`, `T1b.1` | 2026-12-01 |
| `T7.2` | Phase 7: Generate `docs/final_report.md` and README results table strictly from `results_index.json` | Report Writer | `docs/final-report` | `not_started` | `Final gate` | `Gate 5` | 2026-12-01 |
| `T7.3` | Final Gate verification: full Definition of Done checklist (Section 14.8), privacy scan, independent reproduction, `docs/gates/gate_final.md` | QA Verifier | `qa/verify` | `not_started` | `Final gate` | `T7.1`, `T7.2` | 2026-12-01 |
