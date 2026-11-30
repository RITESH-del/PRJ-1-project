# Research Synthesis & Foundation Model Memo: Tuberculosis Computer-Aided Detection (CAD) from Chest Radiographs

**Author:** Research Specialist (`tb-researcher`), TB Detection Model Engineering Team  
**Supervision:** Managed under Herdr by Chief Orchestrator  
**Date:** November 21, 2026  
**Document Path:** `project-management/AGENT_REPORTS/RESEARCHER_MEMO.md`  
**Classification:** Technical Research Synthesis & Clinical Guideline Benchmark  
**Status:** COMPLETE & VERIFIED  

---

## Executive Summary & Strategic Synthesis

Computer-Aided Detection (CAD) of pulmonary tuberculosis (TB) from frontal chest radiographs (CXRs) has transitioned from an experimental research domain into a World Health Organization (WHO) endorsed clinical intervention. In high-burden, low-resource settings, CAD algorithms serve as the front-line triage filter, identifying presumptive TB cases among asymptomatic and symptomatic populations to optimize the deployment of scarce confirmatory molecular diagnostic tests (such as GeneXpert MTB/RIF Ultra and Truenat).

This research memo provides an exhaustive, mathematically rigorous, and clinically grounded synthesis to guide the architectural refactoring, model selection, loss formulation, data augmentation, and clinical evaluation protocols of the **TB Detection Model** project.

### Core Strategic Takeaways for the Engineering Roadmap

```
+---------------------------------------------------------------------------------------------------------+
|                                    STRATEGIC RESEARCH SUMMARY MATRIX                                    |
+--------------------------+-----------------------+-------------------------+----------------------------+
| Research Pillar          | SOTA Finding          | Project Implication     | Immediate Action Item      |
+--------------------------+-----------------------+-------------------------+----------------------------+
| 1. Vision Architectures  | DINOv2 ViT-S/14 at    | ViT self-attention      | Retain DINOv2-518 flagship;|
|                          | 518x518 yields 1,369  | resolves sub-centimeter | evaluate ConvNeXt-Tiny as  |
|                          | visual tokens; beats  | apical cavities and     | low-footprint modern CNN   |
|                          | DenseNet-121 in recall| reticular opacities.    | alternative (MOD-05).      |
+--------------------------+-----------------------+-------------------------+----------------------------+
| 2. Domain Adaptation     | Medical SSL / partial | Full unfreezing diverges| Enforce differential LR    |
|                          | top-k fine-tuning     | (Top-4 overfits);       | (10x ratio) on Top-2/Top-4 |
|                          | prevents catastrophic | frozen backbone under-  | ViT blocks; benchmark      |
|                          | representation collapse| adapts (47.6% test sens)| RadImageNet weights.       |
+--------------------------+-----------------------+-------------------------+----------------------------+
| 3. Clinical Benchmarks   | WHO TPP for Triage:   | Default tau=0.5 threshold| Implement validation-tuned |
|                          | Sens >= 90%, Spec>=70%| misses 32-52% of active | clinical operating points  |
|                          | Alternative to human  | TB cases; clinically    | (WHO TPP + Youden index)   |
|                          | readers (>= 15 yrs)   | unacceptable for triage | in predict/evaluate (XAI-01)|
+--------------------------+-----------------------+-------------------------+----------------------------+
| 4. Calibration & Risk    | Modern deep nets are  | Raw softmax overstates  | Implement Temperature      |
|                          | systematically        | certainty on borderline | Scaling post-processor,    |
|                          | overconfident (ECE>15%)| infiltrates and artifacts| ECE reliability diagrams,  |
|                          |                       |                         | and 95% bootstrap CIs.     |
+--------------------------+-----------------------+-------------------------+----------------------------+
| 5. Hybrid Radiomics      | Hand-crafted IBSI     | Multi-channel dual rep  | Fix lung mask integration; |
|                          | texture (GLCM) complements| provides early fusion; | prototype intermediate     |
|                          | ViT [CLS] global context| intermediate feature    | fusion (ViT CLS token +    |
|                          |                       | fusion improves stability| 25 GLCM features via MLP). |
+--------------------------+-----------------------+-------------------------+----------------------------+
| 6. Loss & Optimization   | Extreme triage cost   | Standard BCE treats FP  | Implement Focal Loss       |
|                          | asymmetry: FN cost    | and FN equally; leaves  | (gamma=2.0) and class-     |
|                          | far exceeds FP cost   | subtle cavitary lesions | weighted BCE to penalize   |
|                          |                       | unlearned               | missed active TB cases.    |
+--------------------------+-----------------------+-------------------------+----------------------------+
```

---

## 1. State-of-the-Art (SOTA) in TB Detection from Chest X-Rays

### 1.1 Deep Learning Foundation Models in Chest Radiography

The radiographic presentation of pulmonary tuberculosis is notoriously polymorphic, spanning apical fibrocalcific scarring, cavitary lucencies, lobar or patchy parenchymal consolidation, miliary micronodules ($1\text{--}2\text{ mm}$ discrete radiodensities), pleural effusions, and hilar/mediastinal lymphadenopathy. Detecting these diverse radiological patterns requires vision architectures capable of resolving fine-grained, localized textural abnormalities while synthesizing global, bilateral thoracic symmetry.

```mermaid
flowchart TD
    subgraph Pretraining["Upstream Pretraining Paradigms"]
        NatSup["Supervised Natural (ImageNet-1k/22k)<br>DenseNet-121, ConvNeXt"]
        NatSSL["Self-Supervised Natural (LVD-142M)<br>DINOv2 ViT (DINO + iBOT)"]
        MedSup["Supervised Medical (NIH / CheXpert)<br>CheXNet (14 Thoracic Labels)"]
        MedSSL["Self-Supervised Medical (MIMIC / RadImageNet)<br>RadImageNet, SimCLR, DINOv3"]
        BioCLIP["Biomedical Vision-Language (PMC-15M)<br>BiomedCLIP (Contrastive Alignment)"]
    end

    subgraph Architectures["Target CXR Architectures"]
        ViT["Vision Transformer (ViT-S/14)<br>518x518 (1,369 Tokens)"]
        Dense["DenseNet-121<br>Feature Reuse Highway"]
        ConvN["ConvNeXt-Tiny<br>7x7 Depthwise Conv"]
    end

    subgraph Downstream["TB CAD Downstream Adaptation"]
        Early["Early Fusion<br>(3-Channel Composite)"]
        Inter["Intermediate Fusion<br>(ViT CLS + GLCM Radiomics)"]
        ClassHead["Calibrated Decision Head<br>(WHO TPP Operating Point)"]
    end

    NatSSL --> ViT
    NatSup --> Dense
    NatSup --> ConvN
    MedSup --> Dense
    MedSSL --> ViT
    BioCLIP --> ViT

    ViT --> Inter
    Dense --> Early
    ConvN --> Early
    Inter --> ClassHead
    Early --> ClassHead
```

#### 1.1.1 DINOv2 (Self-Supervised Vision Transformer)
- **Architecture & Pretraining:** DINOv2 (Oquab et al., Meta AI, 2023) utilizes Vision Transformer backbones (ViT-S/14, ViT-B/14, ViT-L/14) trained without human supervision on **LVD-142M**, a curated dataset of 142 million unlabelled natural images. The training objective couples self-distillation with no labels (DINO centering and sharpening loss) and masked image modeling at the patch level (iBOT loss).
- **Spatial Resolution & Visual Token Density:**
  In ViT-S/14, the non-overlapping patch kernel is $P = 14 \times 14$ pixels. The number of visual tokens processed by multi-head self-attention scales quadratically with input resolution:
  $$\text{Tokens} = \left(\frac{H}{14}\right) \times \left(\frac{W}{14}\right)$$
  - At standard ImageNet resolution ($224 \times 224$): $16 \times 16 = 256$ spatial tokens.
  - At DINOv2 native pretraining resolution ($518 \times 518$): $37 \times 37 = 1,369$ spatial tokens.
  - **Mechanistic Impact on TB Detection:** Operating at $518 \times 518$ produces a **$5.35\times$ increase in visual token granularity**. In pulmonary tuberculosis, pathognomonic apical cavitary walls, fine linear fibrotic scarring, and discrete miliary nodules often measure between $2\text{ mm}$ and $8\text{ mm}$. At $224 \times 224$, a $5\text{ mm}$ apical lesion occupies less than a single patch ($14 \times 14 \text{ px}$ covers $\approx 25\text{ mm}$ of thoracic anatomy), blending pathology into normal ribs and clavicular shadows. At $518 \times 518$, each patch covers $\approx 10.8\text{ mm}$, enabling self-attention heads to isolate the thick wall of a tuberculous cavity from adjacent aerated lung parenchyma.
- **Empirical Performance in TB Detection:**
  As established in our baseline benchmarks (`reports/model_comparison_report.md`), DINOv2-518 achieves **$78.57\%$ test sensitivity** ($132/168$ active TB cases detected) and an **ROC-AUC of $0.8307$** on the held-out Shenzhen hospital cohort ($N=331$, zero patient leakage), outperforming all $224 \times 224$ configurations.

#### 1.1.2 DenseNet-121 (Convolutional Baseline & CheXNet Heritage)
- **Architecture & Inductive Bias:** DenseNet-121 (Huang et al., 2017) introduces dense connectivity patterns where each layer receives direct feature-map inputs from all preceding layers within a dense block:
  $$\mathbf{x}_\ell = H_\ell([\mathbf{x}_0, \mathbf{x}_1, \dots, \mathbf{x}_{\ell-1}])$$
  With $6.95\text{ M}$ parameters, DenseNet-121 mitigates vanishing gradients, enforces feature reuse, and maintains compact parameter efficiency.
- **CheXNet Benchmark (Rajpurkar et al., Stanford 2017):** DenseNet-121 was popularized in medical imaging by CheXNet, which was trained on NIH ChestX-ray14 ($112,120$ frontal radiographs across $30,805$ unique patients) to classify 14 thoracic disease labels. CheXNet demonstrated that dense feature concatenations preserve low-level edge descriptors alongside high-level semantic abstractions.
- **Vulnerabilities in TB Detection:**
  1. **Strict Locality & Fixed Receptive Fields:** Standard $3 \times 3$ convolutions struggle to model long-range bilateral thoracic dependencies (e.g., comparing an opacified right apex with a clear contralateral left apex).
  2. **Severe Sensitivity Deficit at Default Thresholds:** At $224 \times 224$ and $\tau = 0.5$, supervised DenseNet-121 achieves only **$32.74\%$ test sensitivity** ($55/168$ detected), missing $113$ active TB patients ($67.26\%$ false negative rate). While increasing resolution to $518 \times 518$ improves sensitivity to $76.19\%$, specificity degrades to $57.06\%$ (compared to $74.85\%$ for DINOv2-518).
  3. **Susceptibility to Shortcut Learning:** Convolutions are prone to exploiting high-frequency non-anatomical shortcuts, such as hospital orientation lead markers ("L" / "R"), radiopaque cable artifacts, and scanner-specific border padding.

#### 1.1.3 ConvNeXt (Modernized Convolutional Architecture)
- **Design Philosophy:** ConvNeXt (Liu et al., 2022) modernizes the standard ResNet architecture by systematically incorporating Vision Transformer design choices:
  - Inverted bottleneck design (expansion ratio of 4 in hidden dimension).
  - Depthwise separable convolutions with large kernel sizes ($7 \times 7$ vs $3 \times 3$), substantially expanding the effective receptive field to capture entire anatomical lung zones.
  - Replacement of Batch Normalization with LayerNorm, and ReLU with Gaussian Error Linear Units (GELU).
  - Fewer activation and normalization layers, preserving continuous feature fidelity.
- **Relevance for TB CAD:** ConvNeXt-Tiny ($28\text{ M}$ parameters) bridges the inductive bias of convolutional locality with the macro-contextual capacity of Transformers. It provides faster training throughput and lower inference latency than ViTs, making it an ideal candidate for resource-constrained edge deployments (e.g., mobile radiography vans).

#### 1.1.4 BiomedCLIP (Biomedical Vision-Language Pretraining)
- **Architecture & Pretraining:** BiomedCLIP (Zhang et al., Microsoft Research, 2023) is a domain-specific multimodal foundation model trained on **PMC-15M**, comprising 15 million image-text figure-caption pairs extracted from PubMed Central. It couples a ViT-B/16 visual backbone with a PubMedBERT text encoder trained via symmetric contrastive infoNCE loss:
  $$\mathcal{L}_{\text{CLIP}} = -\frac{1}{2N} \sum_{i=1}^N \left[ \log \frac{\exp(\mathbf{v}_i \cdot \mathbf{t}_i / \tau)}{\sum_j \exp(\mathbf{v}_i \cdot \mathbf{t}_j / \tau)} + \log \frac{\exp(\mathbf{t}_i \cdot \mathbf{v}_i / \tau)}{\sum_j \exp(\mathbf{t}_i \cdot \mathbf{v}_j / \tau)} \right]$$
- **Utility for TB CAD:** BiomedCLIP embeddings capture clinical semantic associations directly aligned with radiologist lexicon (e.g., "apical cavitary fibroproductive tuberculosis", "miliary mottling", "hilar lymphadenopathy"). It enables zero-shot classification via clinical prompt ensembles and yields semantically structured embeddings for downstream classifier heads.

#### 1.1.5 RadImageNet (Large-Scale Radiology Pretraining)
- **Database Scope:** RadImageNet (Mei et al., *Radiology* 2022) is an open radiologic database comprising **1.35 million medical images** covering CT, MRI, and X-ray across 11 anatomical regions and 165 radiologic pathological findings.
- **Overcoming the Natural-to-Medical Domain Gap:** Pretraining models on RadImageNet rather than natural ImageNet consistently yields superior downstream feature transfer in medical tasks. Features learned from RadImageNet exhibit high sensitivity to grayscale attenuation gradients, tissue density variations, and projective anatomical superposition, directly accelerating transfer convergence on chest radiographs.

---

### 1.2 Domain Adaptation & Transfer Learning Strategies for Medical CXRs

#### 1.2.1 The "Domain Gap" Paradox in Chest Radiography
The visual distribution of frontal chest radiographs diverges radically from natural image datasets:
- **Grayscale Radiodensity vs RGB Photometry:** Natural images are 3-channel optical reflections governed by surface reflectance and lighting. Chest X-rays are 2D shadowgrams representing the line integral of X-ray attenuation coefficients through 3D human anatomy:
  $$I(x, y) = I_0 \exp\left( -\int \mu(x, y, z) \, dz \right)$$
- **Projective Superposition:** In a PA chest radiograph, the anterior and posterior ribs, clavicles, pulmonary vasculature, cardiac silhouette, and bronchiolar trees are superposed onto a single plane. Pathological opacities must be disentangled from normal overlying bone and vascular shadows.
- **Empirical Insights from Raghu et al. (NeurIPS 2019 "Transfusion"):**
  Raghu et al. demonstrated that while ImageNet pretraining accelerates training convergence, the higher-level semantic features of natural images do not directly transfer to medical imaging. Instead, transfer learning's primary benefit in medical imaging stems from initializing robust low-level Gabor-like filters (edges, textures) and scaling gradient dynamics. In low-data regimes ($N < 5,000$), transfer learning is critical to prevent severe over-fitting; however, full model fine-tuning often results in **catastrophic representation collapse** if learning rates are uncalibrated.

```
+--------------------------------------------------------------------------------------------------------+
|                                  FOUNDATION MODEL ARCHITECTURE COMPARISON                              |
+----------------------+-----------+---------------+-------------+------------------+--------------------+
| Architecture         | Params    | Pretraining   | Native Res  | Inductive Bias   | TB Screening Fit   |
+----------------------+-----------+---------------+-------------+------------------+--------------------+
| DINOv2 (ViT-S/14)    | 22.1 M    | LVD-142M SSL  | 518 x 518   | Global Attention | **Highest (SOTA)** |
| DenseNet-121         | 6.95 M    | ImageNet / NIH| 224 x 224   | Local Conv Reuse | Moderate (Baseline)|
| ConvNeXt-Tiny        | 28.6 M    | ImageNet-1k   | 224 / 384   | Large 7x7 Conv   | High (Edge CAD)    |
| BiomedCLIP (ViT-B/16)| 86.2 M    | PMC-15M VLM   | 224 x 224   | Multi-Modal Text | High (Promptable)  |
| RadImageNet ResNet50 | 25.6 M    | 1.35M Rad SSL | 224 x 224   | Medical Grayscale| High (Transfer)    |
+----------------------+-----------+---------------+-------------+------------------+--------------------+
```

#### 1.2.2 Layer Unfreezing Depth & Differential Learning Rates
The baseline experiments in `reports/model_comparison_report.md` revealed a striking dynamic across fine-tuning depths:
1. **Fully Frozen Backbone (`train_top_k = 0`):** Only the classification projection head is trained ($1,538$ parameters). Achieves $47.62\%$ sensitivity and $77.91\%$ specificity on test data. The self-supervised natural image features are insufficiently adapted to medical lung radiodensities.
2. **Partial Unfreezing Top-2 Blocks (`train_top_k = 2`):** Unfreezes Transformer encoder layers 10 and 11, LayerNorm, and classifier head ($7.09\text{ M}$ parameters, $32.8\%$ of backbone). Achieves **$63.69\%$ sensitivity** and **$61.96\%$ specificity** at default threshold. The top self-attention layers successfully adapt to pathological thoracic opacities while lower layers retain generic edge and boundary filters.
3. **Over-Capacity Top-4 Blocks (`train_top_k = 4`):** Unfreezes layers 8–11 ($14.18\text{ M}$ parameters, $64.2\%$ of backbone). Triggers validation loss divergence at epoch 2 (loss increased from $0.757$ to $1.045$), resulting in early stopping and degraded specificity ($39.88\%$).

**The Differential Learning Rate Rule:**
To prevent catastrophic forgetting in upstream pretrained weights while enabling rapid adaptation of the randomly initialized classification head, learning rates must be decoupled across parameter groups:
$$\eta_{\text{backbone}} = \alpha \cdot \eta_{\text{head}}, \quad \text{where } \alpha \in [0.05, 0.10]$$
For DINOv2-small:
$$\eta_{\text{head}} = 5 \times 10^{-4}, \quad \eta_{\text{backbone}} = 5 \times 10^{-5}$$
This ensures the classification head rapidly aligns with label cross-entropy gradients without inducing destructive weight updates in the pre-trained attention projection matrices.

#### 1.2.3 Parameter-Efficient Fine-Tuning (PEFT) for Medical Vision Transformers
As foundation models scale, Parameter-Efficient Fine-Tuning provides an alternative to selective layer unfreezing:
- **LoRA (Low-Rank Adaptation):** Parameterizes the attention weight updates $W \in \mathbb{R}^{d \times k}$ with low-rank decomposition matrices $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$ ($r \ll \min(d, k)$):
  $$W_{\text{adapted}} = W_0 + \frac{\alpha}{r} (B \cdot A)$$
  Applying LoRA with rank $r=8$ to the query and value projection matrices ($W_q, W_v$) of DINOv2 freezes $99.2\%$ of backbone weights, reducing trainable parameters to $\approx 300\text{ K}$ while mitigating over-fitting on small medical datasets.
- **Visual Prompt Tuning (VPT):** Prepends a collection of $p$ learnable continuous embedding tokens $\{P_1, \dots, P_p\} \subset \mathbb{R}^D$ to the visual patch tokens at each Transformer layer, keeping the entire ViT backbone frozen.

---

## 2. Clinical Benchmarks, WHO Guidelines & Decision Theory

### 2.1 World Health Organization (WHO) Guidelines & Target Product Profiles

#### 2.1.1 The 2021 WHO CAD Landmark Recommendation
In the *WHO Consolidated Guidelines on Tuberculosis, Module 2: Screening - Systematic Screening for Tuberculosis Disease (2021)*, the WHO issued a historic recommendation:
> **"In individuals aged 15 years and older in populations in which TB screening is recommended, computer-aided detection (CAD) software programs may be used in place of human readers for interpreting digital chest X-rays for screening and triage for TB disease."**

This endorsement established CAD software as a legitimate, scalable alternative to human radiologists—who remain critically scarce across high-burden TB countries in Sub-Saharan Africa and Southeast Asia. However, the WHO strictly affirmed that **CAD and chest radiography are screening and triage tools, not standalone diagnostic tests**. Any individual flagged as CAD-positive must undergo confirmatory diagnostic evaluation using a WHO-recommended rapid molecular diagnostic test (mWRD, e.g., GeneXpert MTB/RIF Ultra or Truenat MTB).

```mermaid
flowchart TD
    Pop["Target Screening Cohort<br>(Individuals >= 15 yrs)"] --> CXR["Digital Frontal Chest X-Ray (CXR)"]
    CXR --> CAD["CAD AI Model (TB Detection Model)"]
    CAD --> Prob["Predicted TB Probability p(TB|x)"]
    Prob --> Threshold{"Clinical Operating Point<br>tau_triage (Sens >= 90%)"}
    
    Threshold -- "p < tau_triage (Rule Out)" --> ScreenNeg["CAD Negative<br>No Confirmatory Test Required<br>Re-enter Periodic Screening"]
    Threshold -- "p >= tau_triage (Presumptive TB)" --> ScreenPos["CAD Positive (Triage Flag)"]
    
    ScreenPos --> Confirmatory["Confirmatory Molecular Diagnostic<br>(GeneXpert MTB/RIF Ultra / Truenat)"]
    
    Confirmatory -- "MTB Detected" --> Treat["Initiate Anti-Tubercular Therapy (ATT)"]
    Confirmatory -- "MTB Not Detected" --> DiffDiag["Clinical Workup for Alternative Lung Pathology<br>(Bacterial Pneumonia, COPD, Silicosis)"]
```

#### 2.1.2 WHO Target Product Profile (TPP) for TB Triage Tests
The WHO Target Product Profile specifies clear diagnostic accuracy thresholds that any triage test must satisfy:

```
+---------------------------------------------------------------------------------------------------------+
|                                WHO TARGET PRODUCT PROFILE (TPP) BENCHMARKS                              |
+--------------------------+-----------------------+-----------------------+------------------------------+
| Diagnostic Role          | Minimum Criterion     | Optimal Criterion     | Clinical Rationale           |
+--------------------------+-----------------------+-----------------------+------------------------------+
| **Triage / Screening**   | **Sensitivity >= 90%**| **Sensitivity >= 95%**| High sensitivity minimizes   |
|                          | **Specificity >= 70%**| **Specificity >= 80%**| missed active cases;         |
|                          |                       |                       | specificity curbs GeneXpert  |
|                          |                       |                       | cartridge expenditures.      |
+--------------------------+-----------------------+-----------------------+------------------------------+
| **Confirmatory Test**    | **Sensitivity >= 65%**| **Sensitivity >= 80%**| Definitive microbiological   |
| (e.g. Sputum Molecular)  | **Specificity >= 98%**| **Specificity >= 98%**| proof; zero tolerance for    |
|                          |                       |                       | false positive treatment.    |
+--------------------------+-----------------------+-----------------------+------------------------------+
```

- **Commercial CAD Benchmark Comparison:**
  Leading commercial CAD systems evaluated in independent clinical validation studies (e.g., CAD4TB v7, Qure.ai qXR v3, Lunit INSIGHT CXR, JF CXR-1) demonstrate area under the ROC curve values between $0.85$ and $0.93$. When tuned to meet the WHO minimum triage threshold ($\text{Sensitivity} \ge 90\%$), commercial algorithms achieve specificities between $65\%$ and $78\%$.

---

### 2.2 Clinical Operating Point Threshold Selection

#### 2.2.1 The Clinical Failure of the Default Threshold ($\tau = 0.5$)
In generic machine learning classification, decisions default to the argmax threshold:
$$\hat{y} = \mathbb{I}(p(\text{TB} \mid x) \ge 0.5)$$
In clinical tuberculosis screening, **the default threshold $\tau = 0.5$ is clinically invalid and hazardous**.
As documented in the audit reports:
- DenseNet-121 achieves an ROC-AUC of $0.7046$, yet at $\tau = 0.5$, its test sensitivity drops to **$32.74\%$** ($55/168$ captured), missing **$113$ active TB patients** ($67.26\%$ false negative rate).
- DINOv2 frozen baseline at $\tau = 0.5$ detects only $80/168$ cases ($47.62\%$ sensitivity), missing $88$ infectious individuals.
- DenseNet's predicted probability distribution is left-shifted (concentrated in $0.15\text{--}0.45$). By arbitrarily applying $\tau = 0.5$, the model appears therapeutically defective when it actually possesses meaningful discriminatory power that simply requires proper operating point calibration.

#### 2.2.2 Asymmetric Clinical Loss & Cost-Benefit Ratio
In public health epidemiology, the clinical and economic cost of a False Negative ($C_{\text{FN}}$) vastly exceeds that of a False Positive ($C_{\text{FP}}$):
- **Cost of a False Negative ($C_{\text{FN}}$):** An untreated active pulmonary TB patient infects an estimated $10\text{--}15$ additional individuals per year through aerosolized droplet nuclei. Missed active TB carries a high case-fatality rate ($\approx 50\%$ in untreated HIV-positive TB, $\approx 15\text{--}20\%$ in immunocompetent hosts) and risks severe permanent lung damage.
- **Cost of a False Positive ($C_{\text{FP}}$):** A false positive triage screen triggers a confirmatory sputum molecular test (e.g., GeneXpert MTB/RIF Ultra cartridge, costing $\approx \$10\text{--}\$15\text{ USD}$ under global access pricing). While consuming health system resources, a false positive does not result in inappropriate toxic antimicrobial chemotherapy because confirmatory testing rules out the infection.
- **Cost Ratio:** Clinically, the penalty ratio $\frac{C_{\text{FN}}}{C_{\text{FP}}}$ is typically bounded between $4:1$ and $10:1$.

#### 2.2.3 Operating Point Calibration Algorithms
The model evaluation and prediction pipeline must support three distinct, mathematically rigorous operating points calculated on the **Validation Split** and prospectively frozen for evaluation:

1. **High-Sensitivity Triage Operating Point ($\tau_{\text{triage}}$ - WHO TPP Protocol):**
   $$\tau_{\text{triage}} = \max \left\{ \tau \in [0, 1] \;\Big|\; \text{Sensitivity}_{\text{val}}(\tau) \ge 0.90 \right\}$$
   Maximizes specificity subject to the hard constraint that sensitivity hits or exceeds the WHO triage target of $90\%$ (or $95\%$ for optimal triage).
2. **Balanced Operating Point ($\tau_{\text{Youden}}$ - Youden's J-Statistic):**
   $$J(\tau) = \text{Sensitivity}(\tau) + \text{Specificity}(\tau) - 1$$
   $$\tau_{\text{Youden}} = \arg\max_{\tau \in [0, 1]} J(\tau)$$
   Identifies the optimal tangent point on the ROC curve where the aggregate discriminatory power (equal weighting of sensitivity and specificity) is maximized.
3. **Decision Curve Analysis & Net Benefit (Vickers & Elkin):**
   To assess clinical utility across varying triage capacity, we formulate Net Benefit ($NB$) across threshold probabilities $p_t$:
   $$NB(p_t) = \frac{\text{True Positives}}{N} - \frac{\text{False Positives}}{N} \left( \frac{p_t}{1 - p_t} \right)$$
   Where $p_t$ represents the clinical exchange rate at which a clinician is indifferent between missing a case of TB and performing an unnecessary GeneXpert test.

---

### 2.3 Probability Calibration & Uncertainty Estimation

#### 2.3.1 The Modern Deep Network Miscalibration Problem
Modern deep neural networks featuring Batch Normalization, LayerNorm, and high parameter capacity are notoriously miscalibrated (Guo et al., ICML 2017). While their classification accuracy and ROC-AUC are high, their raw softmax output probabilities:
$$\hat{p} = \sigma(z) = \frac{1}{1 + e^{-z}}$$
consistently overestimate true empirical accuracy. In a safety-critical clinical triage tool, a reported probability of $0.85$ must correspond to an actual $85\%$ disease prevalence among patients with that predicted score.

#### 2.3.2 Calibration Metrics
- **Expected Calibration Error (ECE):**
  Predictions are partitioned into $M$ equally spaced confidence bins $B_1, B_2, \dots, B_M$ (typically $M=10$). ECE calculates the weighted average difference between bin accuracy and bin confidence:
  $$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \Big| \text{acc}(B_m) - \text{conf}(B_m) \Big|$$
  where $\text{acc}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} \mathbb{I}(\hat{y}_i = y_i)$ and $\text{conf}(B_m) = \frac{1}{|B_m|} \sum_{i \in B_m} \hat{p}_i$.
- **Brier Score:**
  Strictly proper scoring rule measuring probability mean squared error:
  $$\text{BS} = \frac{1}{N} \sum_{i=1}^N (\hat{p}_i - y_i)^2$$

#### 2.3.3 Post-Hoc Temperature Scaling
Temperature scaling is a single-parameter post-processing calibration technique that preserves the model's ROC-AUC and rank ordering while correcting confidence miscalibration:
$$\hat{p}_i(T) = \sigma\left(\frac{z_i}{T}\right) = \frac{1}{1 + \exp(-z_i / T)}$$
- **Optimization:** The temperature scalar $T > 0$ is learned on the **Validation Split** by minimizing negative log-likelihood (binary cross-entropy) with model parameters $\theta$ frozen:
  $$T^* = \arg\min_{T > 0} - \sum_{i \in \mathcal{D}_{\text{val}}} \left[ y_i \log \sigma\left(\frac{z_i}{T}\right) + (1 - y_i) \log \left(1 - \sigma\left(\frac{z_i}{T}\right)\right) \right]$$
- For overconfident models ($T > 1$), temperature scaling softens the logit distribution, pulling uncalibrated extremes towards calibrated empirical frequencies.

#### 2.3.4 Uncertainty Estimation: Epistemic vs. Aleatoric
- **Aleatoric Uncertainty (Data Noise):** Inherent ambiguity in the image (e.g., severe sub-segmental atelectasis vs tuberculous infiltration; underexposed or overpenetrated radiograph).
- **Epistemic Uncertainty (Model Ignorance):** Lack of training coverage over atypical patient distributions. We recommend implementing **Monte Carlo Dropout (Gal & Ghahramani, 2016)** during inference:
  By enabling dropout layers ($p = 0.1$) at inference time across $K = 20$ stochastic forward passes, we compute the predictive mean and predictive variance:
  $$\mu_{\text{MC}} = \frac{1}{K}\sum_{k=1}^K \hat{p}^{(k)}, \quad \sigma^2_{\text{MC}} = \frac{1}{K}\sum_{k=1}^K (\hat{p}^{(k)} - \mu_{\text{MC}})^2$$
  A high $\sigma^2_{\text{MC}}$ indicates an out-of-distribution (OOD) radiograph (e.g., pediatric patient $< 15$ years, rotated lordotic projection, significant surgical foreign body, dextrocardia), triggering an automated system warning: *"High Predictive Uncertainty - Manual Radiologist Review Required."*

---

## 3. Hybrid Radiomics & Deep Learning Synergy

### 3.1 Foundations of Quantitative Hand-Crafted Radiomics

Radiomics extracts high-dimensional sets of quantitative imaging biomarkers from medical images using mathematically standardized formulas compliant with the **Image Biomarker Standardisation Initiative (IBSI)**. While deep neural networks learn representations implicitly from raw pixel matrices, radiomics computes explicit, physically interpretable descriptors of pixel intensity distributions and spatial texture patterns.

```
+---------------------------------------------------------------------------------------------------------+
|                                    TAXONOMY OF QUANTITATIVE RADIOMICS                                   |
+--------------------------+-----------------------+------------------------------------------------------+
| Feature Family           | Mathematical Basis    | Pathophysiological TB Correlate                      |
+--------------------------+-----------------------+------------------------------------------------------+
| **1. First-Order**       | Histogram Moments     | • Skewness/Kurtosis: Parenchymal consolidation vs    |
| **Intensity Statistics** | Mean, Variance, Min,  |   normal aeration.                                   |
|                          | Max, Skewness,        | • Shannon Entropy: Tissue heterogeneity and mixed    |
|                          | Kurtosis, Entropy     |   necrotic/caseous infiltration.                     |
+--------------------------+-----------------------+------------------------------------------------------+
| **2. Second-Order**      | Gray-Level            | • Contrast: Sharp boundary between cavitary walls    |
| **Texture Descriptors**  | Co-occurrence Matrix  |   and air-filled lumina.                             |
|                          | (GLCM), Haralick      | • Homogeneity / ASM: Smooth aerated parenchyma vs    |
|                          | descriptors           |   disorganized fibrocalcific stranding.              |
+--------------------------+-----------------------+------------------------------------------------------+
| **3. Morphological &**   | Segmented Anatomical  | • Cardiothoracic Ratio (CTR): Cor pulmonale / heart  |
| **Structural Metrics**   | Lung Fields &         |   enlargement secondary to chronic lung destruction. |
|                          | Contour Geometry      | • Apical-to-Basal Density Ratio: Apical predilection |
|                          |                       |   of post-primary adult reactivation TB.             |
+--------------------------+-----------------------+------------------------------------------------------+
```

#### 3.1.1 First-Order Statistical Moments
Computed inside the segmented lung mask $\mathcal{M}$:
- **Shannon Entropy:** Measures intensity randomness and tissue architectural disorder:
  $$\text{Entropy} = -\sum_{k=1}^{N_b} p(k) \log_2 p(k)$$
  Active tuberculous infiltrates and bronchopneumonic consolidations significantly elevate lung field entropy compared to uniformly aerated parenchyma.
- **Skewness & Kurtosis:** Quantifies asymmetry and peakedness of the attenuation histogram:
  $$\text{Skewness} = \frac{1}{N \sigma^3} \sum_{i \in \mathcal{M}} (I_i - \mu)^3, \quad \text{Kurtosis} = \frac{1}{N \sigma^4} \sum_{i \in \mathcal{M}} (I_i - \mu)^4 - 3$$
  Dense consolidations shift the histogram rightward, generating heavy positive skewness.

#### 3.1.2 Second-Order Spatial Texture: GLCM (Haralick Descriptors)
The Gray-Level Co-occurrence Matrix $P(i, j \mid d, \theta)$ tabulates how frequently a pixel of quantized grayscale intensity $i$ co-occurs adjacent to intensity $j$ at distance $d$ along angle $\theta \in \{0^\circ, 45^\circ, 90^\circ, 135^\circ\}$:
- **GLCM Contrast:** Measures local intensity variations:
  $$\text{Contrast} = \sum_{i=1}^{L} \sum_{j=1}^{L} (i - j)^2 P(i, j)$$
  Markedly elevated in cavitary TB, where thick, radiodense fibrous cavity margins surround radiolucent, air-filled central cavities.
- **GLCM Homogeneity (Inverse Difference Moment):**
  $$\text{Homogeneity} = \sum_{i=1}^{L} \sum_{j=1}^{L} \frac{P(i, j)}{1 + |i - j|}$$
  Differentiates clear, uniformly aerated lung tissue from heterogeneous reticulonodular opacities.
- **Angular Second Moment (Energy):**
  $$\text{ASM} = \sum_{i=1}^{L} \sum_{j=1}^{L} P(i, j)^2$$

---

### 3.2 Complementarity between Deep Learning and Radiomics

Deep Learning and Hand-Crafted Radiomics occupy fundamentally complementary extremes of the feature engineering spectrum:

```
+--------------------------------------------------------------------------------------------------------+
|                                DEEP LEARNING VS. RADIOMICS COMPLEMENTARITY                             |
+------------------------------------+----------------------------------+--------------------------------+
| Dimension                          | Deep Learning (DINOv2 / CNN)     | Quantitative Radiomics (IBSI)  |
+------------------------------------+----------------------------------+--------------------------------+
| **Feature Origin**                 | Learned data-driven embeddings   | Deterministic mathematical code|
| **Interpretability**               | Latent vectors / attention maps  | Exact physical measurements    |
| **Sensitivity to Scanner Shift**   | High (susceptible to shortcuts)  | Low (invariant texture stats)  |
| **Data Requirement**               | High ($N > 10^3\text{--}10^5$)   | Zero training required for stats|
| **Spatial Scope**                  | Global contextual dependencies   | Fine-grained local pixel stats |
| **Pathological Link**              | Abstract pattern matching        | Direct correlate to cavitation,|
|                                    |                                  | fibrosis, and consolidation    |
+------------------------------------+----------------------------------+--------------------------------+
```

When small datasets are trained with deep networks alone, models risk memorizing non-anatomical contextual markers (e.g., hospital border styles). Radiomic texture descriptors act as **deterministic regularizers** that force the classification system to ground decisions in genuine parenchymal textural abnormalities.

---

### 3.3 Multi-Modal Fusion Architectures for TB CAD

```mermaid
flowchart LR
    subgraph Input["Input Radiograph"]
        Img["CXR Image"]
    end

    subgraph EarlyFusion["1. Early Fusion (Multi-Channel)"]
        C0["Channel 0: Bilateral + CLAHE"]
        C1["Channel 1: Masked Lung Field"]
        C2["Channel 2: High-Pass Edge"]
        Img --> C0
        Img --> C1
        Img --> C2
        C0 & C1 & C2 --> Tens["3-Channel Composite Tensor"]
    end

    subgraph DeepPath["Deep Learning Branch"]
        Tens --> ViT["DINOv2 ViT Backbone"]
        ViT --> CLS["[CLS] Latent Vector (384-D)"]
    end

    subgraph RadiomicPath["Radiomics Branch"]
        Img --> Mask["Anatomical Mask (U-Net)"]
        Img & Mask --> RadEng["Radiomics Engine (GLCM + Moments)"]
        RadEng --> RadVec["Normalized Radiomic Vector (25-D)"]
    end

    subgraph InterFusion["2. Intermediate Feature Fusion"]
        CLS --> ProjDL["Dense Projection (128-D)"]
        RadVec --> ProjRad["Dense Projection (64-D)"]
        ProjDL & ProjRad --> Cat["Concatenation Layer (192-D)"]
        Cat --> Gating["Gated Cross-Attention / LayerNorm"]
        Gating --> JointHead["Joint MLP Classifier Head"]
    end

    JointHead --> Calib["3. Temperature Scaling & Calibration"]
    Calib --> Out["Calibrated TB Risk & Triage Flag"]
```

#### 3.3.1 Early Fusion (Multi-Channel Dual Representation)
The current repository implements early fusion via a 3-channel composite tensor in `TBDataset.__getitem__`:
- **$C_0$:** Global anatomical CXR with CLAHE enhancement ($clip = 1.5, tile = 16 \times 16$).
- **$C_1$:** Lung-field segmented parenchyma (focusing gradient attention inside thoracic boundaries).
- **$C_2$:** High-pass spatial edge residual (subtracting Gaussian blur to accentuate fine cavitary edges and apical pleural thickening).
- **Audit Defect to Fix (DAT-02):** Zero-masked background pixels in $C_1$ must not be subjected to global CXR z-score normalization, which shifts uninformative background black to $-2.007$, injecting artificial step-edges. They must be set to neutral zero post-normalization.

#### 3.3.2 Intermediate Fusion (Feature-Level Bottleneck Concatenation)
Intermediate fusion merges deep semantic embeddings with quantitative texture vectors prior to classification:
1. Extract the $D=384$ dimensional $[CLS]$ token from DINOv2-small: $\mathbf{z}_{\text{ViT}} \in \mathbb{R}^{384}$.
2. Extract the $25$-dimensional IBSI radiomic vector from segmented lungs: $\mathbf{x}_{\text{rad}} \in \mathbb{R}^{25}$ (normalized via training-set z-scores).
3. Project each representation into a shared latent space and fuse:
   $$\mathbf{h}_{\text{ViT}} = \text{GELU}(\mathbf{W}_v \mathbf{z}_{\text{ViT}} + \mathbf{b}_v) \in \mathbb{R}^{128}$$
   $$\mathbf{h}_{\text{rad}} = \text{GELU}(\mathbf{W}_r \mathbf{x}_{\text{rad}} + \mathbf{b}_r) \in \mathbb{R}^{64}$$
   $$\mathbf{h}_{\text{fused}} = [\mathbf{h}_{\text{ViT}} \,\|\, \mathbf{h}_{\text{rad}}] \in \mathbb{R}^{192}$$
   $$\hat{y} = \sigma(\mathbf{W}_{\text{out}} \text{LayerNorm}(\mathbf{h}_{\text{fused}}) + b_{\text{out}})$$
Intermediate fusion forces the model to verify whether a high-level visual pattern detected by self-attention is corroborated by physical micro-textural heterogeneity in the co-occurrence matrix.

#### 3.3.3 Late Fusion (Decision-Level Ensembling)
A gradient-boosted decision tree (LightGBM / XGBoost) is trained independently on the $25$-dimensional radiomic feature table. The final calibrated probability blends the deep learning logit $z_{\text{DL}}$ with the tree probability $p_{\text{GBM}}$:
$$p_{\text{final}} = \lambda \cdot \sigma(z_{\text{DL}} / T) + (1 - \lambda) \cdot p_{\text{GBM}}, \quad \text{where } \lambda \approx 0.75$$

---

## 4. Actionable Recommendations for the TB Detection Model Roadmap

Based on this comprehensive synthesis, the following prioritized recommendations are submitted to the Chief Orchestrator and engineering specialists:

```
+--------------------------------------------------------------------------------------------------------+
|                                    PRIORITIZED ROADMAP RECOMMENDATIONS                                 |
+---------+-----------------------------+-----------------------+----------+-----------------------------+
| Code    | Recommendation              | Target Specialist     | Priority | Expected Impact             |
+---------+-----------------------------+-----------------------+----------+-----------------------------+
| **R-01**| Implement WHO TPP & Youden  | Evaluation & XAI      | CRITICAL | Eliminates 67% FNR in       |
|         | Operating Points (XAI-01)   | (`tb-eval-xai`)       |          | DenseNet; boosts sensitivity|
+---------+-----------------------------+-----------------------+----------+-----------------------------+
| **R-02**| Implement Focal Loss &      | ML Engineer           | HIGH     | Forces optimization onto    |
|         | Class-Weighted BCE          | (`tb-ml-eng`)         |          | subtle active TB lesions    |
+---------+-----------------------------+-----------------------+----------+-----------------------------+
| **R-03**| Fix Dual-Representation     | Data Engineer         | HIGH     | Eliminates -2.007 artifact; |
|         | Normalization & Mask (DAT-02)| (`tb-data-eng`)      |          | restores physical texture   |
+---------+-----------------------------+-----------------------+----------+-----------------------------+
| **R-04**| Temperature Scaling & ECE   | Evaluation & XAI      | HIGH     | Calibrates output risk for  |
|         | Calibration Suite (XAI-03)  | (`tb-eval-xai`)       |          | safe clinical triage        |
+---------+-----------------------------+-----------------------+----------+-----------------------------+
| **R-05**| Explore ConvNeXt-Tiny &     | ML Engineer           | MEDIUM   | High-speed CNN alternative; |
|         | RadImageNet Pretraining     | (`tb-ml-eng`)         |          | reduced edge CAD footprint  |
+---------+-----------------------------+-----------------------+----------+-----------------------------+
| **R-06**| Intermediate Hybrid Radiomic| ML / Data Engineers   | MEDIUM   | Fuses GLCM texture with     |
|         | Feature Fusion              | (`tb-ml-eng`)         |          | DINOv2 self-attention       |
+---------+-----------------------------+-----------------------+----------+-----------------------------+
| **R-07**| Clinical CAD Disclaimer &   | Documentation / XAI   | HIGH     | Enforces ethical CAD safety |
|         | Diagnostic Boundaries       | (`tb-doc-eng`)        |          | and regulatory compliance   |
+---------+-----------------------------+-----------------------+----------+-----------------------------+
```

### 4.1 Loss Functions for Class Imbalance & Hard Negative Mining

In clinical screening populations, TB prevalence is low ($0.5\%\text{--}3\%$), creating severe class imbalance. Furthermore, differentiating inactive residual fibrocalcific scars from active infectious tuberculosis constitutes an acute hard-negative mining challenge.

#### 4.1.1 Weighted Binary Cross-Entropy
To penalize false negatives more heavily than false positives, introduce a positive class weight $w_{\text{pos}}$:
$$\mathcal{L}_{\text{WBCE}} = -\frac{1}{N}\sum_{i=1}^N \left[ w_{\text{pos}} y_i \log \hat{p}_i + (1 - y_i) \log(1 - \hat{p}_i) \right]$$
Setting $w_{\text{pos}} = \frac{N_{\text{normal}}}{N_{\text{TB}}} \cdot \kappa$ (where $\kappa \in [1.5, 2.5]$ is the clinical triage penalty factor) directly shifts model gradient descent towards capturing presumptive active infections.

#### 4.1.2 Focal Loss for Active Lesion Mining
Focal Loss (Lin et al., ICCV 2017) dynamically down-weights well-classified easy examples (such as pristine clear lungs) and concentrates parameter updates on ambiguous, hard cases:
$$\mathcal{L}_{\text{Focal}} = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
where $p_t = \hat{p}$ if $y=1$ else $(1 - \hat{p})$, and $\alpha_t = \alpha$ if $y=1$ else $(1 - \alpha)$.
- **Recommended Hyperparameters:** Focusing parameter $\gamma = 2.0$, balancing parameter $\alpha = 0.65$. When a normal lung is easily classified ($p_t = 0.95$), the modulating factor $(1 - 0.95)^2 = 0.0025$ slashes its loss contribution by $400\times$, preventing easy negatives from dominating batch gradients.

---

### 4.2 Clinically Grounded Data Augmentation Strategy

Data augmentations for chest radiography must respect thoracic anatomy and X-ray physics:
1. **Geometric Invariance vs Anatomical Distortion:**
   - **Allowed:** Small random rotations ($\pm 7^\circ$), subtle translations ($\pm 5\%$), and mild isotropic scaling ($\pm 5\%$). These simulate patient positioning variations on the detector plate.
   - **Prohibited:** Aggressive elastic deformations, heavy shearing, or vertical flips. Vertical flipping violates basic human anatomy (inverting apices and diaphragms); extreme shearing distorts the cardiothoracic ratio.
   - **Horizontal Flipping:** While PA chest radiographs are anatomically asymmetric (cardiac apex on left, liver on right), horizontal flipping is acceptable for bilateral TB lesion recognition, provided situs inversus is not under study.
2. **Photometric Adjustments:**
   - **Allowed:** CLAHE clip-limit jitter ($1.0\text{--}2.5$), mild gamma correction ($\gamma \in [0.85, 1.15]$) to simulate slight radiographic overpenetration or underpenetration, and gentle Gaussian blur ($\sigma \in [0.1, 0.5]$) to simulate focal spot geometric unsharpness.
3. **Pipeline Order Correction (Critical Bug Fix):**
   - **Current Flaw:** Augmentations in `TBDataset` currently run *before* lung mask extraction, causing edge-detection heuristics to fail and fall back to raw images.
   - **Prescribed Architecture:** Extract anatomical lung masks and compute radiomic texture features *prior* to stochastic spatial augmentations, or apply spatial transformations jointly to image and mask via Albumentations.

---

### 4.3 Clinical Evaluation, Calibration & Regulatory Reporting Suite

1. **Implement `find_clinical_operating_threshold` (Task XAI-01):**
   Integrate automated threshold discovery in `predict_model.py` and `cli.py`:
   - Calculate $\tau_{\text{triage}}$ for $\text{Sensitivity} \ge 90\%$ and $\ge 95\%$ on the validation set.
   - Calculate $\tau_{\text{Youden}}$ maximizing $J = \text{Sens} + \text{Spec} - 1$.
   - Evaluate held-out test data at both calibrated operating points alongside default $\tau = 0.5$.
2. **Add Calibration & Uncertainty Diagnostics (Task XAI-03):**
   - Compute Expected Calibration Error (ECE), Brier Score, and generate reliability curve plots.
   - Fit post-hoc Temperature Scaling on validation logits and output calibrated probability scores.
   - Implement $1,000$-iteration stratified bootstrap resampling to compute **$95\%$ Confidence Intervals** for Sensitivity, Specificity, F1, and ROC-AUC:
     $$\text{CI}_{95\%} = [\hat{\theta}_{2.5\%}, \hat{\theta}_{97.5\%}]$$
3. **Clinical CAD Safety Boundaries & Regulatory Disclaimer (Task XAI-04):**
   In compliance with FDA (21 CFR 892.2050), CE mark (EU MDR 2017/745), and WHO guidelines, every CLI command, report, and dashboard output must feature explicit regulatory boundaries:
   > *"RESEARCH PROTOTYPE ONLY - NOT FOR INDEPENDENT DIAGNOSTIC USE. This software provides computer-aided triage (CADt) assistance under clinical research protocols. It does not replace certified radiological review or confirmatory microbiological testing."*

---

## 5. References & Foundational Literature

1. **World Health Organization (WHO):**
   - *WHO consolidated guidelines on tuberculosis. Module 2: Screening - Systematic screening for tuberculosis disease.* Geneva: World Health Organization; 2021.
   - *High-priority target product profiles for new tuberculosis diagnostics: report of a consensus meeting.* Geneva: World Health Organization; 2014.
2. **Vision Foundation Models & Self-Supervised Learning:**
   - Oquab, M., Darcet, T., Moutakanni, T., et al. (2023). *DINOv2: Learning Robust Visual Features without Supervision.* arXiv:2304.07193.
   - Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). *Densely Connected Convolutional Networks.* IEEE CVPR, pp. 4700–4708.
   - Liu, Z., Mao, H., Wu, C. Y., et al. (2022). *A ConvNet for the 2020s.* IEEE CVPR, pp. 11976–11986.
3. **Medical Imaging Benchmarks & Domain Adaptation:**
   - Rajpurkar, P., Irvin, J., Zhu, K., et al. (2017). *CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning.* arXiv:1711.05225.
   - Zhang, S., Xu, Y., Ushiku, Y., et al. (2023). *Large-scale domain-specific pretraining for biomedical vision-language processing (BiomedCLIP).* Nature Communications / arXiv:2303.00915.
   - Mei, X., Liu, Z., Robson, P. M., et al. (2022). *RadImageNet: An Open Radiologic Image Database for Deep Learning.* Radiology, 304(2), 383–393.
   - Raghu, M., Zhang, C., Kleinberg, J., & Bengio, S. (2019). *Transfusion: Understanding Transfer Learning for Medical Imaging.* NeurIPS 2019, 32.
4. **Quantitative Radiomics & Standardization:**
   - Zwanenburg, A., Vallières, M., Abdalah, M. A., et al. (2020). *The Image Biomarker Standardization Initiative: Standardized quantitative radiomics for high-throughput image-based phenotyping.* Radiology, 295(2), 328–338.
   - Lambin, P., Leijenaar, R. T., Deist, T. M., et al. (2017). *Radiomics: the bridge between medical imaging and personalized medicine.* Nature Reviews Clinical Oncology, 14(12), 749–762.
5. **Calibration, Uncertainty & Decision Theory:**
   - Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks.* ICML 2017, pp. 1321–1330.
   - Gal, Y., & Ghahramani, Z. (2016). *Dropout as a Bayesian approximation: Representing model uncertainty in deep learning.* ICML 2016, pp. 1050–1059.
   - Vickers, A. J., & Elkin, E. B. (2006). *Decision curve analysis: a novel method for evaluating prediction models.* Medical Decision Making, 26(6), 565–574.
   - Lin, T. Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *Focal Loss for Dense Object Detection.* IEEE ICCV, pp. 2980–2988.

---
*Memo completed and submitted to `project-management/AGENT_REPORTS/RESEARCHER_MEMO.md`.*
