# Machine Learning — Polynomial Regression UTS

Proyek ini mengimplementasikan **Polynomial Regression** untuk prediksi harga properti menggunakan dataset sintetis dengan **struktur modular** yang terorganisir. Proyek mencakup analisis lengkap dari data preparation hingga model selection dengan regularisasi (Ridge & Lasso).

## Highlights

-  **Struktur Modular**: Kode terpisah berdasarkan fungsi (data prep, EDA, training, evaluation, dll)
-  **Pipeline Otomatis**: Satu command untuk menjalankan seluruh proses
-  **35+ Models**: Linear, Ridge, dan Lasso dengan berbagai degree dan alpha
-  **14+ Visualisasi**: EDA, learning curves, feature importance, predictions, dll
-  **Cross-Validation**: 5-Fold CV untuk model selection
-  **Confidence Intervals**: Bootstrap untuk uncertainty quantification

---

##  Daftar Isi

1. [Instalasi](#-instalasi)
2. [Struktur Proyek](#-struktur-proyek)
3. [Cara Menjalankan](#-cara-menjalankan)
4. [Module Overview](#-module-overview)
5. [Pipeline Lengkap](#-pipeline-lengkap)
6. [Output yang Dihasilkan](#-output-yang-dihasilkan)

---

##  Instalasi

### Prasyarat
- Python 3.8 atau lebih tinggi
- pip (Python package manager)

### Langkah Instalasi

1. **Masuk ke direktori proyek**
   ```bash
   cd uts_machine_learning
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

   **Dependencies yang dibutuhkan:**
   - `numpy` - Komputasi numerik
   - `pandas` - Manipulasi data
   - `matplotlib` - Visualisasi
   - `seaborn` - Visualisasi advanced
   - `scikit-learn` - Machine learning algorithms
   - `joblib` - Menyimpan/load model

3. **Folder otomatis dibuat saat run**
   - `artifacts/` - Model dan scaler (.pkl format)
   - `plots/` - Visualisasi
   - `models/` - Semua trained models (.pkl format)

---

## Struktur Proyek

```
uts_machine_learning/
│
├── main.py                          # 🎯 Main orchestrator - jalankan ini!
├── data_preparation.py              # 📊 Generate & prepare dataset
├── eda_analysis.py                  # 📈 Exploratory Data Analysis
├── model_training.py                # 🤖 Train semua model
├── model_evaluation.py              # 📉 Evaluasi & visualisasi
├── regularization_analysis.py       # 🔍 Analisis Ridge vs Lasso
├── final_prediction.py              # 🎯 Model selection & prediksi
├── requirements.txt                 # 📦 Dependencies
├── .gitignore                       # 🚫 Git ignore rules
│
├── notebooks/                       # 📓 Jupyter notebooks (referensi)
│   ├── Machine_Learning.ipynb
│   ├── Machine_Learning_compliant (1).ipynb
│   ├── UTS_ML_PolynomialRegression_Full.ipynb
│   └── README.md
│
├── artifacts/                       # 💾 Saved models & results
│   ├── dataset_properti.csv
│   ├── scaler.pkl                   # ⚠️ Pickle format (.pkl)
│   ├── final_model.pkl              # ⚠️ Pickle format (.pkl)
│   └── training_results.csv
│
├── plots/                           # 📊 Visualisasi (14 plots)
│   ├── 1_distributions.png
│   ├── 2_scatter_vs_target.png
│   ├── 3_correlation_matrix.png
│   ├── 4_outliers_boxplot.png
│   ├── 5_metrics_comparison.csv
│   ├── 6_learning_curves.png
│   ├── 7_predicted_vs_actual.png
│   ├── 8_r2_comparison.png
│   ├── 9_alpha_sweep.png
│   ├── 10_feature_importance.png
│   ├── 10_feature_coefficients.csv
│   ├── 11_cv_results.csv
│   ├── 12_new_predictions.csv
│   ├── 13_predictions_with_ci.csv
│   └── 14_predictions_with_ci.png
│
└── models/                          # 🗂️ Semua trained models (35 models)
    ├── Linear_deg1.pkl              # ⚠️ Pickle format (.pkl)
    ├── Ridge_alpha0.1_deg1.pkl
    ├── Lasso_alpha0.1_deg1.pkl
    └── ... (32 models lainnya)
```

---

##  Cara Menjalankan

### Opsi 1: Jalankan Full Pipeline (RECOMMENDED)

```bash
python main.py
```

**Output:**
- Menjalankan seluruh pipeline dari Section 1-6
- Generate 14+ visualisasi di folder `plots/`
- Save 35+ models di folder `models/`
- Save artifacts (scaler, final model, results) di folder `artifacts/`
- Estimasi waktu: ~2-3 menit

### Opsi 2: Jalankan Module Individual

```python
# 1. Data Preparation
from data_preparation import DataPreparation
prep = DataPreparation(generate_new=True)
data = prep.run_full_preparation()

# 2. EDA
from eda_analysis import EDAAnalysis
eda = EDAAnalysis(data['df'])
eda_results = eda.run_full_eda()

# 3. Model Training
from model_training import ModelTraining
trainer = ModelTraining(data['X_train'], data['X_test'], 
                       data['y_train'], data['y_test'], data['scaler'])
trainer.train_all_models()

# ... dan seterusnya
```

---

##  Module Overview

### 1 **data_preparation.py**
**Fungsi:** Generate synthetic dataset dan preprocessing

**Key Features:**
- Generate 300 sampel properti dengan formula non-linear
- Fitur: luas_tanah, luas_bangunan, kamar_tidur, umur_bangunan, jarak_pusat
- Target: harga_juta (dalam juta Rupiah)
- Train/test split (70:30)
- StandardScaler untuk normalisasi

**Formula Harga:**
```python
base_price = 100 + 1.8*luas_bangunan + 0.6*luas_tanah + 
             85*kamar_tidur - 12*umur_bangunan - 25*jarak_pusat

interaction = 0.012*(luas_bangunan*kamar_tidur) + 
              0.004*(luas_tanah*kamar_tidur) - 
              0.5*(umur_bangunan*jarak_pusat)

nonlinear = 0.002*luas_bangunan² + 0.001*luas_tanah² - 
            0.3*umur_bangunan² - 0.15*jarak_pusat²

harga = base_price + interaction + nonlinear + noise
```

---

### 2 **eda_analysis.py**
**Fungsi:** Exploratory Data Analysis dengan visualisasi

**Output Visualisasi:**
- `1_distributions.png` - Histogram semua fitur
- `2_scatter_vs_target.png` - Scatter plots dengan trend lines
- `3_correlation_matrix.png` - Heatmap korelasi
- `4_outliers_boxplot.png` - Boxplot untuk deteksi outliers

---

### 3 **model_training.py**
**Fungsi:** Training semua kombinasi model

**Key Features:**
- Polynomial features (degree 1-5)
- 3 model types: Linear Regression, Ridge, Lasso
- Ridge alphas: [0.1, 1, 10]
- Lasso alphas: [0.1, 1, 10]
- Total: 5 Linear + 15 Ridge + 15 Lasso = **35 models**

**Metrics yang Dihitung:**
- R² Score (Train & Test)
- MSE, RMSE, MAE, MAPE

---

### 4 **model_evaluation.py**
**Fungsi:** Evaluasi performa dan visualisasi

**Output Visualisasi:**
- `6_learning_curves.png` - Learning curves (degree 1-5)
- `7_predicted_vs_actual.png` - Scatter + residual plot
- `8_r2_comparison.png` - R² vs degree untuk semua model

---

### 5 **regularization_analysis.py**
**Fungsi:** Analisis Ridge vs Lasso

**Output Visualisasi:**
- `9_alpha_sweep.png` - R² vs alpha (log scale)
- `10_feature_importance.png` - Top 20 features (Ridge vs Lasso)

---

### 6 **final_prediction.py**
**Fungsi:** Model selection dan prediksi final

**Key Features:**
- 5-Fold Cross-Validation untuk semua model
- Train final model pada full dataset
- Prediksi untuk sampel baru
- Bootstrap confidence intervals (95% CI)

**Output:**
- `14_predictions_with_ci.png` - Visualisasi prediksi + error bars
- `final_model.joblib` - Best model untuk production

---

## Pipeline Lengkap

Ketika menjalankan `main.py`, pipeline akan mengeksekusi 6 section:

### **SECTION 1: Data Preparation**
1. Generate synthetic dataset (300 samples)
2. Handle missing values (jika ada)
3. Split train/test (70:30)
4. Scale features dengan StandardScaler
5. Save dataset dan scaler

### **SECTION 2: Exploratory Data Analysis**
1. Summary statistics
2. Distribution plots
3. Scatter plots vs target
4. Correlation matrix
5. Outlier detection

### **SECTION 3: Model Training**
1. Show polynomial features untuk degree 1-5
2. Train 35 models (Linear, Ridge, Lasso)
3. Calculate metrics (R², RMSE, MAE, MAPE)
4. Display top 10 models
5. Save all models dan results

### **SECTION 4: Model Evaluation**
1. Metrics comparison table
2. Learning curves (degree 1-5)
3. Predicted vs Actual plot (best model)
4. R² comparison plot

### **SECTION 5: Regularization Analysis**
1. Alpha sweep (Ridge vs Lasso)
2. Feature importance analysis
3. Coefficient comparison

### **SECTION 6: Final Prediction**
1. Cross-validation model selection
2. Train final model on full dataset
3. Predict new samples
4. Bootstrap confidence intervals

---

##  Output yang Dihasilkan

### Visualisasi (10 PNG files)
- Distributions, Scatter plots, Correlation matrix, Outliers
- Learning curves, Predicted vs Actual, R² comparison
- Alpha sweep, Feature importance, Predictions with CI

### CSV Files (5 files)
- Metrics comparison, Feature coefficients, CV results
- New predictions, Predictions with CI

### Models (36 files)
- 35 trained models (Linear, Ridge, Lasso)
- 1 final model untuk production

---

##  Tips & Best Practices

1. **Selalu jalankan EDA dulu** sebelum modeling
2. **Gunakan cross-validation** untuk model selection
3. **Perhatikan learning curves** untuk deteksi overfitting/underfitting
4. **Regularisasi penting** untuk polynomial degree tinggi
5. **Bootstrap CI** memberikan uncertainty quantification

---

##  Catatan Penting

- Dataset adalah **synthetic** untuk tujuan pembelajaran
- Formula harga **berbeda** dari contoh supervisor (sesuai instruksi)
- Struktur modular memudahkan **maintenance** dan **scalability**
- Semua visualisasi **high-resolution** (300 DPI) untuk laporan
- **Format model: `.pkl`** (Pickle) - konsisten dengan contoh supervisor
- Notebooks dipindahkan ke folder `notebooks/` untuk organisasi lebih baik

---

**Happy Learning! 🚀**

