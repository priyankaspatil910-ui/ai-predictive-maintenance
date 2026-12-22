# College Mini-Project Report: AI-Based Predictive Maintenance System for Industrial Machines

---

## 1. Project Abstract

Unplanned equipment breakdowns in manufacturing environments cause costly downtime, damaged tooling, and production delays. This Computer Science & Engineering (CSE) mini-project presents an **AI-Based Predictive Maintenance System for Industrial Machines**—a software-based academic prototype built with Python, Scikit-learn, Pandas, Plotly, and Streamlit. Using the **AI4I 2020 Predictive Maintenance Dataset** (a synthetic benchmark of 10,000 milling machine records), the system validates data schemas, prevents target leakage by excluding identifiers and failure-mode flags, handles severe class imbalance (3.39% failures vs. 96.61% non-failures), compares a `DummyClassifier` baseline, `Logistic Regression (Balanced)`, and `Random Forest Classifier (Balanced)` inside leak-free Scikit-learn pipelines, and selects the best model objectively on a held-out 20% stratified test set. The selected Random Forest pipeline achieved **97.85% accuracy, 0.6984 precision, 0.6471 recall, 0.6718 F1-score on the failure class, and 0.9603 ROC-AUC**. An interactive five-page Streamlit dashboard allows users to enter machine operating parameters, view failure predictions and estimated probabilities alongside responsible maintenance guidance, explore dataset distributions, inspect held-out model metrics, and review session prediction history. Predictions are statistical estimates on synthetic data and are not guaranteed real-world fault diagnoses.

---

## 2. Problem Statement

Traditional industrial maintenance strategies rely on either **reactive maintenance** (repairing equipment only after failure occurs) or **fixed-schedule preventive maintenance** (servicing machines at arbitrary calendar intervals regardless of wear). Reactive maintenance leads to unexpected downtime and costly damage, while fixed-schedule maintenance wastes resources replacing healthy components prematurely. Furthermore, machine failure datasets are heavily imbalanced—most operating cycles are normal—meaning naive models that ignore minority failure patterns appear accurate on paper while missing actual failures. There is a need for an accessible, well-structured predictive maintenance software prototype that demonstrates leak-free Machine Learning evaluation under class imbalance and provides an intuitive interface for analyzing machine operating parameters.

---

## 3. Objectives

- Build an end-to-end Python and Scikit-learn Machine Learning pipeline for binary machine failure classification (`Machine failure`: `0` or `1`).
- Enforce strict data quality and schema verification on the AI4I 2020 dataset while excluding identifiers and target-derived columns to prevent data leakage.
- Compare a `DummyClassifier` baseline against `Logistic Regression (Balanced)` and `Random Forest Classifier (Balanced)` on the same held-out stratified test set using imbalance-aware metrics (Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix).
- Persist the winning fitted preprocessing + model pipeline with Joblib and verify identical predictions upon reloading.
- Deliver an interactive five-page Streamlit dashboard covering project overview, live manual parameter prediction with maintenance guidance, dataset analysis, model evaluation, and session prediction history.
- Verify correctness through automated Pytest unit and integration tests.

---

## 4. Existing System and Proposed System

### Existing System
- **Reactive Maintenance:** Waiting until a machine breaks down before repairing it, causing unplanned downtime and safety hazards.
- **Calendar-Based Preventive Maintenance:** Inspecting or replacing parts purely on fixed time schedules, regardless of actual operating torque, speed, temperature, or tool wear.
- **Manual Log Inspection:** Operators reviewing spreadsheet logs without automated pattern recognition across interacting physical parameters.

### Proposed System (Implemented Prototype)
- **Automated Data Validation & Cleaning:** Programmatically verifies CSV schema, types, duplicates, and domain bounds before training.
- **Leak-Free ML Pipeline:** Encapsulates `OneHotEncoder` and `StandardScaler` with the classifier in a Scikit-learn `Pipeline` fitted strictly on the training split.
- **Objective Model Selection:** Evaluates all candidate models on a held-out test set and selects the best model by failure-class F1-score rather than misleading overall accuracy.
- **Interactive Streamlit Web Dashboard:** Enables parameter entry, probability estimation, interactive Plotly data exploration, held-out metric inspection, and session prediction history tracking.

---

## 5. System Architecture Diagram

```mermaid
flowchart TD
    UI["Streamlit Web Dashboard (app.py)"]
    VIZ["Visualization Module (src/visualizations.py)"]
    PRED["Prediction & Validation Module (src/predict.py)"]
    TRAIN["Training & Evaluation Module (src/train_model.py)"]
    DATA["Data Processing Module (src/data_processing.py)"]
    RAW[("data/raw/ai4i2020.csv")]
    PROC[("data/processed/ai4i2020_cleaned.csv")]
    MOD[("models/best_model.joblib & model_metadata.json")]
    OUT[("outputs/evaluation_results.json & dataset_summary.json")]

    RAW --> DATA
    DATA --> PROC
    DATA --> OUT
    PROC --> TRAIN
    TRAIN --> MOD
    TRAIN --> OUT
    MOD --> PRED
    PRED --> UI
    PROC --> VIZ
    OUT --> VIZ
    VIZ --> UI
```

---

## 6. Data Flow Diagram

```mermaid
flowchart LR
    U["User (Browser)"] -->|"1. Enter Operating Parameters"| F["Streamlit Prediction Form"]
    F -->|"2. Raw Input Dict"| VAL["validate_and_format_input()"]
    VAL -->|"3. Ordered DataFrame (6 features)"| PIPE["Fitted Sklearn Pipeline (best_model.joblib)"]
    PIPE -->|"4. Class (0/1) & Probabilities"| GUIDE["get_maintenance_guidance()"]
    GUIDE -->|"5. Result + Disclaimer"| U
    PIPE -->|"6. Append Timestamped Record"| HIST["st.session_state['prediction_history']"]
    HIST -->|"7. Display / CSV Export"| U
```

---

## 7. Machine Learning Workflow Diagram

```mermaid
flowchart TD
    A["Load Raw CSV (10,000 rows, 14 columns)"] --> B["Validate Schema & Clean Invalid/Duplicate Rows"]
    B --> C["Exclude IDs (UDI, Product ID) & Leakage Columns (TWF, HDF, PWF, OSF, RNF)"]
    C --> D["Stratified 80/20 Train-Test Split (random_state=42)"]
    D --> E["Build ColumnTransformer: OneHotEncoder (Type) + StandardScaler (Numeric)"]
    E --> F1["Fit DummyClassifier Baseline on Train"]
    E --> F2["Fit Logistic Regression (Balanced) on Train"]
    E --> F3["Fit Random Forest (Balanced) on Train"]
    F1 --> G["Evaluate All Models on Held-Out Test Set (2,000 rows)"]
    F2 --> G
    F3 --> G
    G --> H["Select Best Non-Baseline Model by Failure F1-Score"]
    H --> I["Save Pipeline via Joblib & Verify Round-Trip Predictions"]
```

---

## 8. Dataset Description

- **Name:** AI4I 2020 Predictive Maintenance Dataset (UCI ML Repository, Dataset ID 601)
- **Origin & Nature:** **Synthetic** industrial milling dataset (10,000 rows, 14 columns). It models realistic relationships between operating parameters and failure modes but is **not** real factory sensor telemetry.
- **Class Imbalance:** `9,661` Non-Failure records (`96.61%`) and `339` Failure records (`3.39%`).

| # | Column Name | Type / Unit | Role in Project | Observed Range / Distribution |
|---|---|---|---|---|
| 1 | `UDI` | Integer ID | Excluded (Identifier) | `1` to `10,000` |
| 2 | `Product ID` | String ID | Excluded (Identifier) | Unique product codes (e.g., `M14860`) |
| 3 | `Type` | Category (`L`, `M`, `H`) | **Input Feature** | `L`: 6,000, `M`: 2,997, `H`: 1,003 |
| 4 | `Air temperature [K]` | Float (Kelvin) | **Input Feature** | `295.3` to `304.5` K (mean `300.00`) |
| 5 | `Process temperature [K]` | Float (Kelvin) | **Input Feature** | `305.7` to `313.8` K (mean `310.01`) |
| 6 | `Rotational speed [rpm]` | Numeric (rpm) | **Input Feature** | `1,168.0` to `2,886.0` rpm (mean `1,538.78`) |
| 7 | `Torque [Nm]` | Float (Nm) | **Input Feature** | `3.8` to `76.6` Nm (mean `39.99`) |
| 8 | `Tool wear [min]` | Numeric (minutes) | **Input Feature** | `0.0` to `253.0` min (mean `107.95`) |
| 9 | `Machine failure` | Binary (`0` / `1`) | **Target (`y`)** | `0`: 9,661 (96.61%), `1`: 339 (3.39%) |
| 10 | `TWF` | Binary (`0` / `1`) | Excluded (Target Leakage) | `46` positives (Tool Wear Failure) |
| 11 | `HDF` | Binary (`0` / `1`) | Excluded (Target Leakage) | `115` positives (Heat Dissipation Failure) |
| 12 | `PWF` | Binary (`0` / `1`) | Excluded (Target Leakage) | `95` positives (Power Failure) |
| 13 | `OSF` | Binary (`0` / `1`) | Excluded (Target Leakage) | `98` positives (Overstrain Failure) |
| 14 | `RNF` | Binary (`0` / `1`) | Excluded (Target Leakage) | `19` positives (Random Failure) |

---

## 9. Software and Hardware Requirements

### Software Requirements
- **Operating System:** Windows 10 / 11
- **Python:** Python 3.13 (tested with Python 3.13.17)
- **IDE:** Visual Studio Code with Microsoft Python extension
- **Python Libraries (exact installed versions verified in `.venv`):**
  - `pandas==3.1.2`, `numpy==2.5.5`
  - `scikit-learn==1.9.1`, `joblib==1.6.0`
  - `matplotlib==3.11.2`, `plotly==7.2.0`
  - `streamlit==1.68.0`, `pytest==9.2.0`

### Hardware Requirements
- **Processor:** Standard dual-core or quad-core x64 CPU (e.g., Intel Core i3/i5 or AMD Ryzen)
- **RAM:** Minimum 4 GB (8 GB recommended)
- **Storage:** ~500 MB free disk space for Python virtual environment, dataset, and saved models
- **Sensors / Hardware:** None required (software-only prototype using historical dataset and manual UI inputs)

---

## 10. Module Descriptions

- **`src/data_processing.py`:** Loads `data/raw/ai4i2020.csv`, validates the 14-column schema, removes missing/duplicate/domain-invalid records, drops identifier and leakage columns via `prepare_features_and_target()`, exports `data/processed/ai4i2020_cleaned.csv`, and writes EDA statistics to `outputs/dataset_summary.json`.
- **`src/train_model.py`:** Performs an 80/20 stratified train-test split (`random_state=42`), builds a `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`), trains `DummyClassifier`, `Logistic Regression (Balanced)`, and `Random Forest Classifier (Balanced)`, evaluates all models on the held-out test set, saves the best pipeline (`models/best_model.joblib`) and metadata (`models/model_metadata.json`), verifies Joblib round-trip equivalence, and exports `outputs/evaluation_results.json` plus Matplotlib plots.
- **`src/predict.py`:** Loads the saved pipeline and metadata, validates single-sample user input dictionaries against physical bounds and allowed product types, orders columns to match training feature order, runs `predict()` and `predict_proba()` using exact `model.classes_` indexing, and returns educational maintenance guidance with disclaimers.
- **`src/visualizations.py`:** Generates interactive Plotly charts (class distribution, failure modes, product type breakdown, parameter histograms, feature scatter relationships, model comparison bars, confusion matrix heatmap, ROC curves, and feature importance).
- **`app.py`:** Implements the 5-page Streamlit dashboard (`Home Dashboard`, `Machine Prediction`, `Dataset Analysis`, `Model Evaluation`, `Prediction History`) and session-state history helpers.
- **`tests/test_data_processing.py` & `tests/test_prediction.py`:** Automated Pytest suite covering schema validation, leakage removal, input validation, end-to-end training & serialization, class mapping, session history, and headless Streamlit app navigation.

---

## 11. Algorithm Explanation

1. **Preprocessing (`ColumnTransformer`):**
   - `OneHotEncoder(categories=[["L", "M", "H"]])` converts categorical `Type` into binary indicator columns (`Type_L`, `Type_M`, `Type_H`).
   - `StandardScaler()` standardizes the 5 numeric features to zero mean and unit variance using **training-set statistics only**.
2. **DummyClassifier (`strategy="most_frequent"`):** Always predicts the majority class (`0` = No Failure). Serves as a sanity check showing why high accuracy (`96.60%`) on imbalanced data can still mean zero failure detection (`0.00` recall).
3. **Logistic Regression (`class_weight="balanced"`):** Fits a linear decision boundary while weighting minority failure samples inversely proportional to class frequency. Achieves high recall (`82.35%`) at the cost of lower precision (`14.18%`).
4. **Random Forest Classifier (`n_estimators=200, class_weight="balanced", random_state=42`):** Ensemble of 200 decision trees trained on bootstrap samples with random feature subsampling and balanced class weights. Captures non-linear interactions (e.g., high torque combined with low speed or high tool wear) and achieved the strongest overall balance on the held-out test set.

---

## 12. Implementation Details

- **Preventing Data Leakage:** `train_test_split(..., stratify=y)` runs before any preprocessing fit; `ColumnTransformer` lives inside each Scikit-learn `Pipeline`; UI input defaults use training-split medians (`training_numeric_summary`) rather than full-dataset statistics; `UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` are strictly excluded from `FEATURE_COLUMNS`.
- **Feature Order Consistency:** `FEATURE_COLUMNS = ["Type", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]` is stored in `models/model_metadata.json` and enforced by `validate_and_format_input()` at inference time.
- **Serialization Verification:** Immediately after `joblib.dump`, `train_model.py` reloads the pipeline and checks `np.array_equal` on predictions and `np.allclose` on predicted probabilities across the test set.
- **Prediction History:** Stored in memory via `st.session_state["prediction_history"]` for the active browser session, with CSV download and clear controls.

---

## 13. Testing Table with Actual Test Results

Executed command: `.\.venv\Scripts\python.exe -m pytest -v`  
Observed outcome: **23 passed, 0 failed** (in `124.35s`).

| Test ID | Test Case Description | Module / File | Outcome |
|---|---|---|---|
| T01 | Missing raw CSV raises `FileNotFoundError` | `tests/test_data_processing.py` | **PASSED** |
| T02 | Raw `ai4i2020.csv` exists with 10,000 rows & 14 expected columns | `tests/test_data_processing.py` | **PASSED** |
| T03 | Schema validation rejects missing required column | `tests/test_data_processing.py` | **PASSED** |
| T04 | Schema validation rejects unexpected extra column | `tests/test_data_processing.py` | **PASSED** |
| T05 | Schema validation rejects empty DataFrame | `tests/test_data_processing.py` | **PASSED** |
| T06 | Data cleaning removes duplicates, missing, and domain-invalid rows | `tests/test_data_processing.py` | **PASSED** |
| T07 | Feature preparation removes IDs & leakage columns and preserves order | `tests/test_data_processing.py` | **PASSED** |
| T08 | EDA summary accurately computes class counts and failure rate | `tests/test_data_processing.py` | **PASSED** |
| T09 | Input validator reorders shuffled keys to exact training feature order | `tests/test_prediction.py` | **PASSED** |
| T10–T18 | Input validator rejects invalid `Type`, negatives, `0 K`, bool, string, `NaN` (9 cases) | `tests/test_prediction.py` | **PASSED (9/9)** |
| T19 | Input validator rejects missing and unexpected keys (e.g., `TWF`) | `tests/test_prediction.py` | **PASSED** |
| T20 | End-to-end training, Joblib serialization, and prediction round-trip in `tmp_path` | `tests/test_prediction.py` | **PASSED** |
| T21 | Saved `models/best_model.joblib` matches direct `predict`/`predict_proba` & `classes_` mapping | `tests/test_prediction.py` | **PASSED** |
| T22 | Session history init, record append, and clear helpers | `tests/test_prediction.py` | **PASSED** |
| T23 | Streamlit `AppTest` startup, navigation across all 5 pages, and prediction submission | `tests/test_prediction.py` | **PASSED** |

---

## 14. Model Evaluation Results

Evaluated on the **held-out 20% stratified test set** (`2,000` records: `1,932` Non-Failure, `68` Failure; `random_state=42`):

| Model | Accuracy | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) | ROC-AUC |
|---|---|---|---|---|---|
| `DummyClassifier (Most Frequent Baseline)` | `0.9660` | `0.0000` | `0.0000` | `0.0000` | `0.5000` |
| `Logistic Regression (Balanced)` | `0.8245` | `0.1418` | `0.8235` | `0.2419` | `0.9070` |
| `Random Forest Classifier (Balanced)` *(Selected)* | **`0.9785`** | **`0.6984`** | **`0.6471`** | **`0.6718`** | **`0.9603`** |

**Selected Model Confusion Matrix (`Random Forest Classifier (Balanced)`):**
- **True Negatives (TN):** `1,913` (Non-Failure correctly predicted as Non-Failure)
- **False Positives (FP):** `19` (Non-Failure flagged as Failure)
- **False Negatives (FN):** `24` (Actual Failure missed)
- **True Positives (TP):** `44` (Actual Failure correctly detected)

**Feature Importance (Mean Decrease in Impurity — Random Forest):**
1. `Torque [Nm]`: `0.3081`
2. `Rotational speed [rpm]`: `0.2972`
3. `Tool wear [min]`: `0.2060`
4. `Air temperature [K]`: `0.1018`
5. `Process temperature [K]`: `0.0698`
6. `Type_L` (`0.0076`), `Type_M` (`0.0061`), `Type_H` (`0.0034`)

---

## 15. Screenshots Checklist (For Final Submission)

Capture and attach screenshots of:
- [ ] **Home Dashboard** showing key dataset statistics and academic disclaimer.
- [ ] **Machine Prediction Page** with a Non-Failure result and maintenance guidance.
- [ ] **Machine Prediction Page** with a Failure prediction result and warning guidance.
- [ ] **Dataset Analysis Page** showing class imbalance bar chart and scatter plot.
- [ ] **Model Evaluation Page** showing model comparison table, confusion matrix, and ROC curves.
- [ ] **Prediction History Page** showing recorded session predictions.
- [ ] **Terminal Output** of `python -m src.train_model` and `python -m pytest -v` (`23 passed`).

---

## 16. Advantages and Limitations

### Advantages
- Clean separation of concerns (data processing, training, prediction, visualization, UI, and tests).
- Strong protection against data and target leakage.
- Demonstrates honest imbalanced-classification evaluation rather than relying solely on accuracy.
- Easy to run locally on Windows with zero external database or paid cloud dependencies.

### Limitations
- Trained on **synthetic** AI4I 2020 data; does not generalize automatically to real industrial equipment without factory-specific sensor data.
- Recall on the failure class is `64.71%` (`24` missed failures out of `68` in the test split), underscoring why predictions must never replace physical safety systems.
- Manual parameter entry and session-only in-memory prediction history (cleared when the session closes).

---

## 17. Future Enhancements *(Proposed — Not Yet Implemented)*

- **Persistent Database Storage:** Optionally store prediction history in SQLite for cross-session audit logs.
- **Batch CSV Prediction:** Allow uploading a CSV of multiple machine readings for bulk prediction.
- **Real-Time Sensor Integration:** Connect to industrial IoT/MQTT streams when deployed on real factory hardware (with domain retraining and calibration).
- **Failure-Mode Multi-Class Classification:** Predict specific failure modes (`TWF`, `HDF`, `PWF`, `OSF`) in a separate multi-label/multi-class study.
- **Hyperparameter Tuning via Cross-Validation:** Use `StratifiedKFold` grid/random search strictly inside the training set.

---

## 18. Conclusion

This project successfully delivers an end-to-end **AI-Based Predictive Maintenance System for Industrial Machines** suitable for a CSE mini-project demonstration. By combining schema validation, target leakage prevention, imbalanced model comparison, Joblib pipeline persistence, automated Pytest verification (`23/23` tests passing), and an interactive Streamlit dashboard, the prototype demonstrates both core Machine Learning engineering principles and practical software architecture.

---

## 19. References

1. Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications*. UCI Machine Learning Repository — AI4I 2020 Predictive Maintenance Dataset. https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
2. Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830. https://scikit-learn.org/
3. Streamlit Documentation. https://docs.streamlit.io/
4. Plotly Python Open Source Graphing Library. https://plotly.com/python/
5. Pandas Documentation. https://pandas.pydata.org/

---

## 20. Instructions for Running During College Demonstration

1. Open PowerShell or VS Code Terminal in `d:\miniproject`.
2. Verify pipeline & tests (optional quick check before viva):
   ```powershell
   .\.venv\Scripts\python.exe -m src.data_processing
   .\.venv\Scripts\python.exe -m src.train_model
   .\.venv\Scripts\python.exe -m pytest -v
   ```
3. Launch the Streamlit application:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
4. **Suggested Manual Demo Inputs (observed on the trained model; results depend on the fitted model):**
   - **Typical Non-Failure Sample:** `Type=M`, `Air temperature [K]=298.1`, `Process temperature [K]=308.6`, `Rotational speed [rpm]=1551.0`, `Torque [Nm]=42.8`, `Tool wear [min]=0.0`
   - **High-Load / High-Wear Sample to Test:** `Type=L`, `Air temperature [K]=303.0`, `Process temperature [K]=311.5`, `Rotational speed [rpm]=1300.0`, `Torque [Nm]=65.0`, `Tool wear [min]=220.0`
5. Walk through all five sidebar pages (`Home Dashboard` -> `Machine Prediction` -> `Dataset Analysis` -> `Model Evaluation` -> `Prediction History`).
6. Press **`Ctrl + C`** in the terminal to stop the server after the demo.
