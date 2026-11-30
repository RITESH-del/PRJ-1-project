# Clinical Text & Structured Field Availability Inventory

Audited directly from `data/raw/` (no fabricated text).

| Source | Field | Covered / Total | Coverage % | Leaks Label? | Policy for Approach 4 |
| :--- | :--- | ---: | ---: | :---: | :--- |
| `shenzhen` | `sex` | 662/662 | 100.00% | No | Safe non-label demographic attribute |
| `shenzhen` | `age` | 662/662 | 100.00% | No | Safe non-label demographic attribute |
| `shenzhen` | `findings` | 662/662 | 100.00% | YES | DIRECT LABEL LEAK (661/662 rows match TB/normal); EXCLUDED from Approach 4 |
| `montgomery` | `age` | 138/138 | 100.00% | No | Safe non-label demographic attribute |
| `montgomery` | `gender` | 138/138 | 100.00% | No | Safe non-label demographic attribute |
| `montgomery` | `findings` | 138/138 | 100.00% | YES | DIRECT LABEL LEAK (116/138 rows match TB/normal); EXCLUDED from Approach 4 |
| `montgomery` | `findings_tb` | 138/138 | 100.00% | YES | DIRECT LABEL LEAK (138/138 rows match TB/normal); EXCLUDED from Approach 4 |
| `nih` | `(none)` | 0/7000 | 0.00% | N/A | No CSV/text in `nih.zip`; excluded from Approach 4 (never imputed) |

## Approach 4 Eligibility & Leakage Audit (Section 9 Step 4.0)
- **Eligible sources:** `shenzhen` (662) and `montgomery` (138) = **800 total scans** across 2 sources.
- **Excluded leaking fields:** `findings_tb` (100% literal `TB`/`normal`), `findings` in Shenzhen (`STB`/`TB`/`normal` on 661/662 rows), and `findings` in Montgomery (contains explicit `active TB`, `TB`, `normal`, `smear positive` diagnosis tokens).
- **Usable non-leaking structured fields:** `age` and `sex`/`gender` (100% coverage on both `shenzhen` and `montgomery`). Approach 4 constructs factual templates from real demographic attributes only (e.g., `"patient age 45, sex Male, chest radiograph"`), and compares against the identical image-only backbone trained on the exact same 800-scan subset.
- **Longitudinal same-patient links detected in Montgomery:** 5 study IDs linked (`MCUCXR_0113`+`0117`; `MCUCXR_0162`+`0166`+`0170`), merged into single `split_group`s.
