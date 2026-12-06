# Human Activity Recognition (UCI HAR) — Traditional Pattern Recognition Study

A classical pattern recognition study on the **UCI Human Activity Recognition Using Smartphones** dataset. Using standard, traditional machine learning pipelines—without custom multi-stage architectures or deep end-to-end networks—this project evaluates how **feature extraction**, **univariate feature selection**, **gravity-angle posture descriptors**, and **nested cross-validation** affect classical classifiers under strict subject-independent evaluation.

**Team Members**
* **B Siddarth Vijayan** (`S20240020271`)
* **Buduru Manoj** (`S20240020277`)
* **T Sricharan** (`S20240020336`)

---

## 1. Problem Statement & Motivation

Classifying daily activities from waist-mounted smartphone accelerometer and gyroscope windows involves two main pattern recognition challenges:

1. **High dimensionality and feature correlation:** Each 2.56-second window contains 561 correlated time- and frequency-domain features, which degrades distance-based (`k-NN`) and tree-based (`Decision Tree`, `Random Forest`) classifiers when used directly.
2. **Static posture overlap (`SITTING` vs `STANDING`):** Dynamic activities (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`) and `LAYING` are separated reliably, whereas `SITTING` and `STANDING` both exhibit minimal body-motion energy and remain the dominant source of classification error.

To prevent any subject or feature leakage, all scalers, dimensionality reduction transforms, feature selectors, and hyperparameter searches live inside `scikit-learn` pipelines and are fitted strictly on training splits.

---

## 2. Dataset & Evaluation Protocol

* **Source:** UCI HAR Using Smartphones [1, 2] (`Data/train.csv` and `Data/test.csv`), 561 pre-computed features per window, 6 classes.
* **Training set:** `7,352` windows across `21` subjects (`LAYING`: 1,407, `STANDING`: 1,374, `SITTING`: 1,286, `WALKING`: 1,226, `WALKING_UPSTAIRS`: 1,073, `WALKING_DOWNSTAIRS`: 986).
* **Held-out test set:** `2,947` windows across `9` unseen subjects (`LAYING`: 537, `STANDING`: 532, `SITTING`: 491, `WALKING`: 496, `WALKING_UPSTAIRS`: 471, `WALKING_DOWNSTAIRS`: 420).
* **Cross-Validation:** Subject-grouped `K = 7` folds (3 subjects per validation fold), repeated `R = 2` times (`14` total folds; all windows from a subject stay in one fold).
* **Test Uncertainty:** 200 bootstrap resamples on `test.csv` predictions.
* **Metrics:** Accuracy, Macro-F1, paired t-tests over CV folds, confusion matrices, and per-class recall (specifically tracking **SITTING recall**).

---

## 3. Classifiers & Traditional Feature Pipelines

### Classifiers Evaluated
* **Traditional classical models (run individually):** `Logistic Regression`, `Linear SVM`, `SVM (RBF)`, `k-NN`, `Decision Tree`, `Random Forest`
* **Reference comparison only:** `MLP` (2-layer neural network, `(128, 64)`)

### Feature Configurations Compared (5 Traditional Modes)
| Mode | Pipeline | Output Dim |
|---|---|---|
| **Raw (baseline)** | `StandardScaler` -> classifier | `561` |
| **PCA-95%** | `StandardScaler` -> `PCA(n_components=0.95)` -> classifier | `~102` |
| **ANOVA-k (SelectKBest)** | `StandardScaler` -> `SelectKBest(f_classif, k=200)` -> classifier | `200` |
| **LDA projection** | `StandardScaler` -> `LinearDiscriminantAnalysis()` -> classifier | `5` ($C-1$) |
| **LDA + GravAngle** | `[Standardized LDA(5 axes) \|\| Standardized 8 gravity-angle features]` -> classifier | `13` |

---

## 4. What Was Done & Experimental Results

### 4.1 Overall Comparison Across Traditional Pipelines
From `Data/Main_Revised.ipynb` (`Data/results_revised/`):

**Cross-Validation Macro-F1 (14 subject-grouped folds):**

| Classifier | Raw (baseline) | PCA-95% | ANOVA-k (SelectKBest) | LDA projection | LDA + GravAngle |
|---|---|---|---|---|---|
| Logistic Regression | 0.9303 | 0.9153 | 0.9229 | **0.9464** | 0.9445 |
| Linear SVM | 0.9359 | 0.9123 | 0.9278 | 0.9449 | **0.9456** |
| SVM (RBF) | 0.9235 | 0.9122 | 0.9333 | **0.9505** | 0.9497 |
| k-NN | 0.8666 | 0.8587 | 0.8937 | **0.9509** | 0.9471 |
| Decision Tree | 0.8201 | 0.7297 | 0.8191 | **0.9362** | 0.9288 |
| Random Forest | 0.9042 | 0.8537 | 0.8967 | **0.9419** | 0.9343 |
| MLP (comparison) | 0.9290 | 0.9145 | 0.9229 | **0.9467** | 0.9434 |

**Held-Out Test Macro-F1 (`test.csv`, 9 unseen subjects):**

| Classifier | Raw (baseline) | PCA-95% | ANOVA-k (SelectKBest) | LDA projection | LDA + GravAngle |
|---|---|---|---|---|---|
| Logistic Regression | 0.9550 | 0.9294 | 0.9376 | **0.9656** | 0.9641 |
| Linear SVM | 0.9629 | 0.9282 | 0.9489 | 0.9632 | **0.9641** |
| SVM (RBF) | 0.9533 | 0.9396 | 0.9321 | 0.9624 | **0.9651** |
| k-NN | 0.8805 | 0.8745 | 0.8974 | **0.9649** | 0.9632 |
| Decision Tree | 0.8560 | 0.7516 | 0.8673 | 0.9493 | **0.9524** |
| Random Forest | 0.9227 | 0.8825 | 0.8996 | **0.9632** | 0.9524 |
| MLP (comparison) | 0.9521 | 0.9323 | 0.9423 | **0.9668** | 0.9597 |

* **`PCA-95%`** consistently trails `Raw` because unsupervised principal components preserve high-variance motion axes rather than class-separating directions.
* **`ANOVA-k (SelectKBest)`** improves `SVM (RBF)` (`+0.0098` CV) and `k-NN` (`+0.0271` CV), with `k=200` confirmed optimal across `k in {50, 100, 200, 300, 400}` (`0.9378 ± 0.0351` CV macro-F1).
* **`LDA projection`** produces statistically significant CV macro-F1 gains over `Raw` on six of seven models: `Decision Tree` (`+0.1161`, $p = 3.58\times 10^{-7}$), `k-NN` (`+0.0843`, $p = 6.47\times 10^{-8}$), `Random Forest` (`+0.0367`, $p = 0.00537$), `SVM (RBF)` (`+0.0269`, $p = 0.0112$), `Logistic Regression` (`+0.0163`, $p = 0.024$), and `MLP` (`+0.0185`, $p = 0.0446$).

### 4.2 Nested Cross-Validation Hyperparameter Tuning
Using strictly subject-independent **outer 7-fold / inner 3-fold `GroupKFold`** tuning over `C`, `gamma`, `k` (`n_neighbors`), and `max_depth` (`tree depth`) across all 5 modes (`Data/results_revised/nested_cv_results.csv`):

* **Weak-baseline improvements:** Tuning lifted `Raw` `k-NN` (`0.8700 -> 0.8844 ± 0.0341` at `k=21`) and `Raw` `SVM (RBF)` (`0.9274 -> 0.9349 ± 0.0275` at `C=10, gamma=0.001`), and regularized `Decision Tree` (`max_depth=5`, lifting `LDA` DT from `0.9288` to `0.9344 ± 0.0413` and `LDA + GravAngle` DT from `0.9210` to `0.9304 ± 0.0394`).
* **Top Nested-CV scores across all 30 combinations:**
  * `k-NN` on `LDA + GravAngle`: **`0.9493 ± 0.0286`** (modal `k=21`; Test `0.9632` at `k=11`)
  * `k-NN` on `LDA projection`: **`0.9490 ± 0.0294`** (modal `k=15`; **highest classical Test Macro-F1 `0.9658`** at `k=11`)
  * `SVM (RBF)` on `LDA + GravAngle`: **`0.9472 ± 0.0316`** (modal `C=0.1, gamma='scale'`; Test `0.9645`)
  * `SVM (RBF)` on `LDA projection`: **`0.9461 ± 0.0323`** (Test **`0.9656`** at `C=1.0, gamma='scale'`)

### 4.3 Sitting vs Standing Error Analysis (`LDA + GravAngle`)
To address `SITTING` vs `STANDING` confusion without non-standard architectures, eight deterministic gravity-orientation descriptors (`yaw_yz`, `roll`, `pitch`, `cos_y`, `ratio_yz`, `sin_ay`, `ang_diff_xy`, `mid_y`) were derived from the gravity/angle columns and concatenated with the 5 LDA axes (`LDA + GravAngle`).

* On `train.csv` (`SITTING` vs `STANDING`), `yaw_yz` = $\arctan2(g_y, |g_z| + \epsilon)$ achieved a Fisher score of **`1.3036`**, outranking all 561 original UCI HAR features (top raw feature: `tGravityAcc-max()-Y` at `1.0594`).
* **Held-out Test `SITTING` Recall (`LDA projection` -> `LDA + GravAngle`):**
  * `SVM (RBF)`: `0.8758` -> **`0.8880`** (`+0.0122`, `SITTING -> STANDING` errors `60 -> 54`)
  * `Logistic Regression`: `0.8758` -> **`0.8839`** (`+0.0081`, errors `60 -> 56`)
  * `Linear SVM`: `0.8737` -> **`0.8819`** (`+0.0081`, errors `60 -> 49`)
  * `Random Forest`: `0.8676` -> **`0.8697`** (`+0.0020`, errors `64 -> 63`)
  * `MLP (comparison)`: `0.8961` -> **`0.9267`** (`+0.0305`, errors `50 -> 35`)
  * Across 14 CV folds, average `SITTING` recall dipped slightly (`0.9146 -> 0.9123` on `SVM (RBF)`), reflecting cross-subject waist-mount variation.

---

## 5. Best Proposed Traditional Pipeline

1. **Best Overall Pipeline (Highest Tuned Test Accuracy & Simplicity): `LDA projection` (5 axes) + `k-NN` (`k=11`–`15`) or `SVM (RBF)` (`C=1.0, gamma='scale'`)**
   * Uses a single standard `StandardScaler -> LinearDiscriminantAnalysis` transform (5 features).
   * Reaches **`0.9658` Test Macro-F1** (`k-NN` tuned) and **`0.9656` Test Macro-F1** (`SVM (RBF)` tuned & `Logistic Regression` untuned), with `0.9509` CV / `0.9490` nested-CV macro-F1 (`k-NN`).
2. **Best Pipeline When Prioritizing Sitting Recall & Nested-CV Score: `LDA + GravAngle` (13 features) + `SVM (RBF)`**
   * Reaches **`0.9651` Test Macro-F1** (`0.9645` tuned), **`0.9472 ± 0.0316` Nested-CV Macro-F1**, and lifts `SITTING` test recall over plain `LDA projection` (`0.8758 -> 0.8880`).

---

## 6. Repository Structure

| Path | Purpose | Status |
|---|---|---|
| `Data/Main_Revised.ipynb` | **Main traditional study notebook** — Related Work (16 refs), 5 traditional feature modes × 7 classifiers, Nested-CV tuning, Sitting-vs-Standing gravity-angle analysis, and ablation | **Core / Primary** |
| `Data/results_revised/` | All CSV tables and PNG figures generated by `Main_Revised.ipynb` | **Core** |
| `Data/train.csv`, `Data/test.csv` | UCI HAR train (21 subjects) and test (9 subjects) splits | **Core** |
| `README.md` | Project overview, experimental report, best pipeline recommendation, and usage guide | **Core** |
| `PR_PROJECT_REPORT.docx` | Course Word report (written earlier for the original baseline; update with Section 4 if resubmitting) | Reference / Report |
| `Data/Main.ipynb`, `Data/results/` | Original baseline notebook containing the earlier custom hybrid/hierarchical experiments | Baseline Archive |

---

## 7. How to Reproduce

Run all cells in `Data/Main_Revised.ipynb` with `Data/` as the working directory (requires `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, and `joblib`):

```bash
cd Data
jupyter notebook Main_Revised.ipynb
```

All tables (`*.csv`) and figures (`*.png`) are written automatically to `Data/results_revised/`.

---

## 8. References

1. D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, *"A Public Domain Dataset for Human Activity Recognition Using Smartphones,"* Proc. 21st European Symposium on Artificial Neural Networks (ESANN), Bruges, Belgium, 2013.
2. D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, *"Human Activity Recognition on Smartphones Using a Multiclass Hardware-Friendly Support Vector Machine,"* Proc. 4th Int. Workshop on Ambient Assisted Living and Home Care (IWAAL), LNCS vol. 7657, pp. 216–223, Springer, 2012.
3. J. R. Kwapisz, G. M. Weiss, and S. A. Moore, *"Activity Recognition Using Cell Phone Accelerometers,"* ACM SIGKDD Explorations Newsletter, vol. 12, no. 2, pp. 74–82, 2011.
4. O. D. Lara and M. A. Labrador, *"A Survey on Human Activity Recognition Using Wearable Sensors,"* IEEE Communications Surveys & Tutorials, vol. 15, no. 3, pp. 1192–1209, 2013.
5. A. Bulling, U. Blanke, and B. Schiele, *"A Tutorial on Human Activity Recognition Using Body-Worn Inertial Sensors,"* ACM Computing Surveys (CSUR), vol. 46, no. 3, Article 33, 2014.
6. A. Bayat, M. Pomplun, and D. A. Tran, *"A Study on Human Activity Recognition Using Accelerometer Data from Smartphones,"* Procedia Computer Science, vol. 34, pp. 450–457, 2014.
7. R. A. Fisher, *"The Use of Multiple Measurements in Taxonomic Problems,"* Annals of Eugenics, vol. 7, no. 2, pp. 179–188, 1936.
8. Q. Gu, Z. Li, and J. Han, *"Generalized Fisher Score for Feature Selection,"* Proc. 27th Conference on Uncertainty in Artificial Intelligence (UAI), pp. 266–273, 2011.
9. C. Cortes and V. Vapnik, *"Support-Vector Networks,"* Machine Learning, vol. 20, no. 3, pp. 273–297, 1995.
10. L. Breiman, *"Random Forests,"* Machine Learning, vol. 45, no. 1, pp. 5–32, 2001.
11. I. T. Jolliffe, *Principal Component Analysis*, 2nd ed., Springer Series in Statistics, 2002.
12. C. A. Ronao and S.-B. Cho, *"Human Activity Recognition with Smartphone Sensors Using Deep Learning Neural Networks,"* Expert Systems with Applications, vol. 59, pp. 235–244, 2016.
13. A. M. Khan, Y.-K. Lee, S. Lee, and T.-S. Kim, *"A Triaxial Accelerometer-Based Physical-Activity Recognition via Augmented-Signal Features and a Hierarchical Recognizer,"* IEEE Trans. Information Technology in Biomedicine, vol. 14, no. 5, pp. 1166–1172, 2010.
14. S. Varma and R. Simon, *"Bias in Error Estimation When Using Cross-Validation for Model Selection,"* BMC Bioinformatics, vol. 7, Article 91, 2006.
15. G. C. Cawley and N. L. C. Talbot, *"On Over-Fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation,"* Journal of Machine Learning Research (JMLR), vol. 11, pp. 2079–2107, 2010.
16. F. Pedregosa et al., *"Scikit-learn: Machine Learning in Python,"* Journal of Machine Learning Research (JMLR), vol. 12, pp. 2825–2830, 2011.

