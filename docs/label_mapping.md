# Dataset Sources, Label Mapping & Confounder Documentation

**Last Updated:** 2026-12-01  
**Canonical Mapping:** `Normal = 0`, `TB = 1` (see `configs/base.toml`)

---

## 1. Source Inventory & Label Mapping Rules

Every source dataset is mapped deterministically to the binary target (`TB` vs `Normal`) using directory names first, followed by filename view/label suffixes (`_1` -> `TB`, `_0` -> `Normal`).

| Source Archive | Hospital / Cohort | Image Count | Filename Pattern | Patient ID Extraction | Namespace (`hospital`) | Label Mapping |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| `nih.zip` (`Healthy/`) | NIH ChestX-ray14 (USA) | 3,500 | `00000xxx_xxx.png` | `^(?P<patient>\d{8})_\d+$` -> `00000xxx` | `nih` | Directory `Healthy/` -> `Normal` (`0`) |
| `nih.zip` (`TB/`) | Belarus / NIAID TB Portal | 3,500 | `PxxxxCxXx.png` | `^(?P<patient>P\d+)C\d+X\d+$` -> `Pxxxx` | `belarus` | Directory `TB/` -> `TB` (`1`) |
| `shenzen.zip` | Shenzhen No. 3 People's Hospital (China) | 662 | `CHNCXR_XXXX_{0,1}.png` | `^(?P<patient>CHNCXR_\d+)_\d+$` -> `CHNCXR_XXXX` | `shenzhen` | Suffix `_0` -> `Normal` (`0`), `_1` -> `TB` (`1`) |
| `mont_139.zip` | Montgomery County DHHS (USA) | 138 | `MCUCXR_XXXX_{0,1}.png` | `^(?P<patient>MCUCXR_\d+)_\d+$` -> `MCUCXR_XXXX` | `montgomery` | Suffix `_0` -> `Normal` (`0`), `_1` -> `TB` (`1`) |

### Notes on Other Raw Archives
- `shen_663.zip` and `partitioned_dataset-20260924T170618Z-1-00{1,2}.zip` mirror the 662 unique Shenzhen radiographs (SHA-256 deduplication removes exact byte duplicates when scanning all archives).
- `Montgomary TB dataset -20260924T165801Z-1-001.zip` and `partitioned_dataset(montgomery)-20260924T171948Z-1-001.zip` mirror the 138 unique Montgomery radiographs.
- No separate private dataset exists on disk (`docs/decisions.md` Decision 002).

---

## 2. Critical Confounder Hazard in `nih.zip`

`data/raw/nih.zip` (`TB_Healthy_Classification_Dataset_new`) is a **synthetically assembled archive** combining two completely distinct clinical acquisition sources:
- **100% of `Normal` images (3,500 / 3,500)** originate from **NIH ChestX-ray14** (`00000xxx_xxx.png`, digitized film scans).
- **100% of `TB` images (3,500 / 3,500)** originate from the **Belarus / NIAID TB Portal** (`PxxxxC1X1.png`, digital radiography).

### Scientific Consequence
1. Within `nih.zip`, the diagnostic label (`Normal` vs `TB`) is **100% confounded** with hospital, X-ray detector/scanner domain, image dynamic range, and border padding.
2. In pooled multi-site splits (`N = 7,800`), `nih.zip` comprises **89.7%** of all samples (`7,000 / 7,800`). A model can achieve >98% pooled accuracy on `nih.zip` primarily by separating NIH scanner signatures from Belarus scanner signatures rather than learning pulmonary tuberculosis pathology.
3. **Mandatory Safeguards:**
   - Patient grouping separates `nih:00000xxx` from `belarus:Pxxxx`, and groups all multi-exam Belarus radiographs (`P<patient>C<case>X<xray>`) under a single patient key `belarus:P<patient>`.
   - Every manifest records both `source` (archive stem) and `hospital` (`nih`, `belarus`, `shenzhen`, `montgomery`), and dataset builds log per-source class balance explicitly.
   - Pooled metrics must **never** be presented as cross-hospital generalization; Leave-One-Source-Out (LOSO) evaluation on held-out Shenzhen and Montgomery is mandatory.

---

## 3. Belarus Multi-Exam Patient Grouping Bug (Historical Note)

Prior to Phase 0 refactoring (`refactor/core`), `_patient_id()` only stripped trailing `_\d+$`. Because Belarus filenames follow `P<patient>C<case>X<xray>.png` (no underscore before `C` or `X`), multi-exam patients (e.g., `P10193C1X2.png` and `P10193C1X3.png`, or `P10548C2X1.png` and `P10548C3X2.png`) were assigned distinct patient IDs and leaked across `train`/`val`/`test` splits (`75` patients in `data/processed_multisite`, `72` in `data/processed_hospitals/nih`, `63` in `data/processed_nih_mont_to_shenzhen`). This is permanently fixed in `tb_detection.core.data.patient` and enforced by `tb_detection.core.data.validate`.
