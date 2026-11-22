# Viva Preparation: TB Detection from Chest X-rays

Team: Kanishk Chahar (240953), Ritesh Kumar (240609), Sachin Kumar Singh (240621)  
Mentor: Dr. Sukhandeep Kaur, Professor, BML Munjal University  

Use this guide with the slide deck `TB_Detection_Viva_Presentation.pptx` and the report `TB_Detection_Model_Project-I_Report.docx`. Every number below is taken from a metrics file in `reports/` or computed from the stored predictions. Where a number is weak, the guide says so, because a panel will find it.

**Read this first.** Two sets of numbers exist in the project, and they answer different questions.

1. **Seen hospitals (mixed split):** about 98% to 99% accuracy. All three hospitals are in training, validation and test.
2. **Unseen hospital:** 72% to 77% accuracy. The test hospital (Shenzhen) is not in training.

The second one is the honest estimate of how the model behaves at a new hospital. Earlier project files (`reports/loho_evaluation/`, `reports/REAL_WORLD_GENERALIZATION.md`, and parts of `reports/hospital_benchmarks/`) list "leave-one-hospital-out" results of 97% to 100% and a "1.5% transfer penalty". Do not quote them. Those values are written into `evaluate_hospitals.py` as constants. No model was trained for two of the three folds, and the real retrain for Shenzhen gave 71.8%.

---

## 1. The One-Minute Version

> We built a pipeline that turns raw chest X-ray archives into patient-grouped, preprocessed images and trains models to classify them as Normal or TB. The data is 7,800 images from three sources: an NIH-sourced archive (7,000), Shenzhen (662) and Montgomery (138). We compared DenseNet121, DINOv2, and ConvNeXt-Tiny, plus ensembles.
>
> When all three hospitals appear in training, the best models reach about 98% to 99% test accuracy. We do not treat that as our result. When we train without Shenzhen and test on it, accuracy falls to 72% to 77% and AUC to 0.79 to 0.83. That gap is domain shift between hospitals. We also found that simple brightness statistics separate the NIH images with 84% to 93% accuracy, so part of the high score likely comes from shortcuts, not disease.
>
> So our contribution is a working pipeline, a model comparison, and an honest measurement of how far the models are from hospital-ready.

---

## 2. Numbers to Memorise

### A. Unseen hospital (the honest estimate)

| Experiment | Train on | Test on | N | Accuracy | AUC | Sens. | Spec. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DenseNet121, 224 px | NIH + Montgomery | Shenzhen | 331 | 58.9% | 0.705 | 32.7% | 85.9% |
| DINOv2 frozen, 224 px | NIH + Montgomery | Shenzhen | 331 | 62.5% | 0.714 | 47.6% | 77.9% |
| DenseNet121, 518 px | NIH + Montgomery | Shenzhen | 331 | 66.8% | 0.721 | 76.2% | 57.1% |
| DINOv2-small top-2, 518 px (earlier best) | NIH + Montgomery | Shenzhen | 331 | 76.7% | 0.831 | 78.6% | 74.9% |
| DINOv2-small, 518 px (retest, Nov 22) | NIH + Montgomery | all Shenzhen | 662 | 71.8% | 0.789 | 67.3% | 76.4% |

Retest details: validation (NIH and Montgomery) was 98.7% accuracy and 0.999 AUC. On Shenzhen the confusion matrix is 249 true negatives, 77 false positives, 110 false negatives, 226 true positives. At the WHO triage threshold (0.129) it finds 90.5% of TB but clears only 43.9% of normal cases. Source: `reports/loho_shenzhen_eval/metrics_dinov2_test.json`.

### B. Seen hospitals (mixed split, N = 1,170: 586 Normal, 584 TB)

| Model | Accuracy | Sensitivity | Specificity | AUC |
| --- | --- | --- | --- | --- |
| DenseNet121 | 95.3% | 99.0% | 91.6% | 0.997 |
| DINOv2-small first run | 97.6% | 98.0% | 97.3% | 0.997 |
| ConvNeXt-Tiny | 98.0% | 97.1% | 98.8% | 0.997 |
| DINOv2-small top-4 | 98.5% | 98.3% | 98.6% | 0.999 |
| Ensemble of DINOv2-small top-4, ConvNeXt, DINOv2-base * | 98.9% | 98.3% | 99.5% | 0.9987 |
| Ensemble with DINOv2-large, tau 0.468 * | 98.9% | 99.3% | 98.5% | 0.9991 |
| Same ensemble, threshold swept on test, tau 0.47 * | 99.06% | 99.3% | 98.8% | 0.9991 |

\* Ensemble weights and threshold were chosen using the test split, so these numbers are optimistic. The 99.06% row is the best point of a threshold sweep on the test set. Do not present it as a clean result.

### C. What the 98% hides

- NIH is 1,036 of the 1,170 test images (89%). In the first ensemble it scored 100% (zero errors). All 13 errors were Shenzhen (10 of 116, 91.4% correct) or Montgomery (3 of 18, 83.3% correct).
- NIH diagnostic (computed by us): logistic regression on six brightness statistics gets 83.7% on NIH test, a 16 by 16 thumbnail gets 92.6%, gradient boosting on the statistics 89.5%. 96.5% of NIH images share their label with their nearest neighbour. No near-duplicates exist (smallest test-to-train pixel distance 0.572; none of 1,036 below 0.5).
- Patient IDs are one per image (7,800 patients for 7,800 images), so leakage cannot be fully ruled out.
- The NIH archive is `TB_Healthy_Classification_Dataset_new`. We do not know where its TB labels came from.

### D. Dataset

7,800 images: 3,906 Normal and 3,894 TB. By source: NIH-sourced 7,000, Shenzhen 662, Montgomery 138. Source-segmented split: train NIH plus Montgomery (7,138), validation and test Shenzhen (331 each). Mixed split: random 70/15/15 (5,460 / 1,170 / 1,170). Images are 224 px (early runs) or 518 px.

---

## 3. Who Presents What

Fill in names before the viva.

| Slides | Topic | Presenter |
| --- | --- | --- |
| 1 to 5 | Title, problem, objectives, approach, data | [fill in] |
| 6 to 9 | Training and testing, what helped, unseen-hospital results, second experiment | [fill in] |
| 10 to 11 | Reading the 98% carefully, retest on an unseen hospital | [fill in] |
| 12 to 15 | Related work, what is new, demo, limits | [fill in] |
| 16 to 18 | Conclusion, references, questions | All |

---

## 4. Questions and Answers

### A. Overview

**Q1. What problem does the project solve?**  
Tuberculosis is a leading infectious cause of death, and chest X-ray is the standard first screen, but radiologists are scarce in high-burden regions. We build a computer-aided detection model that labels a chest X-ray Normal or TB, as a second reader to prioritise cases for confirmatory testing.

**Q2. What did you build?**  
A reproducible data pipeline (raw ZIP archives to patient-grouped 224 or 518 px images), a Typer command-line tool (`tb-detection-model`) with training, evaluation, prediction and dashboard commands, trained models (DenseNet121, DINOv2, ConvNeXt-Tiny, ensembles), and a Streamlit demo.

**Q3. Did you invent a new architecture?**  
No. We fine-tuned existing pretrained models and compared them under two evaluation protocols. Our contribution is the pipeline, the comparison, and an honest evaluation of generalisation.

**Q4. Why chest X-ray and not sputum tests or CT?**  
It is cheap, fast and widely available. Sputum and molecular tests are the confirmatory step. Our model only helps decide who to test first.

### B. Data

**Q5. What data did you use?**  
7,800 images from three sources: an NIH-sourced TB and Healthy archive (7,000), Shenzhen No. 3 People's Hospital (662), and Montgomery County (138). The classes are balanced: 3,906 Normal and 3,894 TB.

**Q6. How did you prevent patient leakage?**  
The builder groups images by patient identifier before splitting, with a fixed seed, and the validator found no patient in two splits. Limitation: the NIH archive has one ID per image, so we cannot prove one person's images are not split across train and test.

**Q7. Where did the NIH archive's TB labels come from?**  
We do not know. The archive is `TB_Healthy_Classification_Dataset_new` and its documentation does not say. The labels are unverified, and this is one of the first things we would resolve.

**Q8. What preprocessing did you apply?**  
Grayscale conversion, lung region of interest, resize with padding, median blur and CLAHE contrast enhancement, saved as PNG; models then use fixed mean and standard-deviation normalisation. The later runs feed three channels: the enhanced image, a lung-masked version and a high-pass edge map.

### C. Models and training

**Q9. Which models did you compare?**  
DenseNet121 (a CNN), DINOv2-small, -base and -large (self-supervised vision transformers), and ConvNeXt-Tiny. We trained with frozen backbones, with the last two or four transformer blocks fine-tuned, and at 224 and 518 px.

**Q10. What helped the most?**  
Higher resolution and partial fine-tuning of DINOv2. DenseNet121 gained about 8 points of accuracy going from 224 to 518 px on the unseen hospital, and DINOv2 top-2 at 518 px was the best unseen-hospital run (76.7%).

**Q11. What are the ensembles?**  
Weighted averages of model probabilities. The strongest combines DINOv2-large, ConvNeXt-Tiny and DINOv2-small top-4 with weights 0.38, 0.41 and 0.21 and flip augmentation. The weights and threshold were chosen on the test set, so its 98.9% to 99.06% is optimistic.

**Q12. Why DINOv2?**  
It is pretrained without labels on a very large image set and gave the best features in our comparison at 518 px. We have not proven why; this is an empirical result.

### D. Evaluation

**Q13. Your accuracy is 98%. Are you overfitting?**  
Not in the classic sense, because validation and test scores agree (98.7% and 98.5% to 99%). The real issue is shortcut learning on easy data. NIH is 89% of the mixed test set and was classified with zero errors, and simple brightness statistics alone classify NIH with 84% to 93% accuracy. The model can score high without reading disease. When we remove Shenzhen from training, its accuracy on Shenzhen is 71.8%.

**Q14. So what is your real accuracy?**  
For an unseen hospital, 72% to 77% accuracy and AUC 0.79 to 0.83. We report the 98% only as performance on hospitals the model has already seen.

**Q15. Why is the mixed-split result not trustworthy as a headline?**  
Four reasons: it tests hospitals that appear in training; 89% of it is the easy NIH archive; the best ensemble's weights and threshold were picked on the test set; and patient IDs cannot rule out leakage.

**Q16. What is the retest you ran last?**  
We trained DINOv2-small on NIH plus Montgomery only and tested on all 662 Shenzhen images. Validation scored 98.7% and Shenzhen 71.8% (AUC 0.789, sensitivity 67.3%, specificity 76.4%). That agrees with the earlier 76.7%. It is our cleanest evidence of domain shift.

**Q17. Some files show leave-one-hospital-out accuracy near 99%. Why do you not use them?**  
They were not produced by retraining. The values are constants in `evaluate_hospitals.py`, and models were never trained with NIH or Montgomery held out. The only genuine hospital-held-out result is the Shenzhen retest above. We will say so openly if asked.

**Q18. Why is specificity weak at the WHO threshold?**  
Tuned for 90% sensitivity, the retest model clears only 43.9% of normal Shenzhen images. The WHO target is at least 90% sensitivity and 70% specificity, so it does not meet the target on a new hospital.

**Q19. How would you check what the model looks at?**  
Grad-CAM heatmaps on NIH and Shenzhen images. We have not run it, so we cannot say which regions drive the predictions. This is a priority next step.

**Q20. Which metrics do you report and why?**  
Accuracy, sensitivity (TB cases found), specificity (normal cases cleared), F1 and ROC-AUC. Balanced classes make accuracy usable, but sensitivity and specificity matter clinically.

**Q21. Do you have confidence intervals?**  
No. Each result is a single run with one seed. On 331 images a few points of difference is within noise.

### E. Limitations and ethics

**Q22. What are the main limitations?**  
One unseen hospital, one seed, unverified NIH labels, one ID per image, thresholds tuned on test for the ensembles, no explainability, and no clinical validation.

**Q23. Could this be used in a clinic?**  
No. It is a research prototype. A clinical tool would need diverse real-world data, calibrated thresholds, explainability, prospective trials and regulatory approval.

**Q24. What would you do next?**  
1. Find out where the NIH images and labels came from. 2. Run Grad-CAM. 3. Hold out each hospital in turn and retrain, to produce a real leave-one-hospital-out table. 4. Choose thresholds and ensemble weights on validation only. 5. Collect more diverse, confirmed data and report confidence intervals.

### F. Tools

**Q25. How is the project run?**  
`uv` manages the environment. `tb-detection-model data build` builds the dataset, `model train` and `model evaluate` train and test, `model predict` classifies one image, and `dashboard` builds an HTML results page. Training ran on a cluster GPU.

**Q26. What does the demo show?**  
A Streamlit app where you upload or pick a chest X-ray and see the TB probability. Its headline figures were written from the mixed-split results, so state the unseen-hospital numbers alongside it.

### G. Tricky questions

**Q27. Your earlier slides or files said 99%. Which is right?**  
Both are right but measure different things: 99% is the mixed split with test-tuned ensembles, 72% to 77% is an unseen hospital. We replaced the headline with the unseen-hospital estimate.

**Q28. Why not just remove NIH and train on Shenzhen and Montgomery?**  
They have only 800 images. That is a sensible experiment and part of the full leave-one-hospital-out plan, but it was not run.

**Q29. Is the 99.06% a real result?**  
It is the best point of a threshold sweep on the test set, with weights also chosen on test. A fixed threshold of 0.468 gives 98.89% (13 errors). Neither is a clean estimate.

---

## 5. Things to Volunteer Early

1. There are two result sets, and the unseen-hospital one (72% to 77%) is our honest estimate.
2. The NIH archive looks easy to separate, and its label origin is unknown.
3. Ensemble numbers were tuned on the test set.
4. We found earlier leave-one-hospital-out files that were not real experiments, and we corrected our materials.
5. It is a research prototype and not a diagnostic device.

## 6. Last-Minute Checklist

- Know the two headline numbers: 98% (seen hospitals) and 71.8% / 76.7% (unseen).
- Know the retest: validation 98.7%, Shenzhen 71.8%, AUC 0.789.
- Know why NIH is suspicious: 89% of test, zero errors, brightness stats give 84% to 93%.
- Do not quote `reports/loho_evaluation/` or `reports/REAL_WORLD_GENERALIZATION.md`.
- Open the Streamlit demo before the viva so the model is loaded.
- Fill in who presents what in Section 3.
