"""
Final Prediction Module
========================
Module ini bertanggung jawab untuk:
1. Model selection dengan K-Fold Cross-Validation
2. Training final model pada seluruh dataset
3. Prediksi untuk data baru
4. Confidence interval dengan bootstrap
5. Menyimpan final model

Author: UTS Machine Learning Project
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
import pickle
import re

plt.style.use('seaborn-v0_8-whitegrid')

class FinalPrediction:
    """Class untuk model selection dan prediksi final."""
    
    def __init__(self, X_full, y_full, results_df, output_dir="plots"):
        """
        Inisialisasi Final Prediction.
        
        Parameters:
        -----------
        X_full, y_full : np.ndarray
            Full dataset untuk cross-validation
        results_df : pd.DataFrame
            DataFrame berisi hasil training
        output_dir : str
            Direktori untuk menyimpan visualisasi
        """
        self.X_full = X_full
        self.y_full = y_full
        self.results_df = results_df
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.final_model = None
        self.best_config = None
        
        print(f"\n{'='*60}")
        print("FINAL PREDICTION INITIALIZED")
        print(f"{'='*60}")
        print(f"Full dataset size: {len(X_full)}")
    
    def cross_validation_selection(self, degrees=[1, 2, 3, 4, 5],
                                   alphas=[0.001, 0.01, 0.1, 1, 10], cv=5):
        """
        Pilih model terbaik menggunakan K-Fold Cross-Validation.
        
        Parameters:
        -----------
        degrees : list
            List derajat polynomial
        alphas : list
            List nilai alpha untuk regularisasi
        cv : int
            Number of folds untuk cross-validation
        """
        print(f"\n{'='*60}")
        print(f"CROSS-VALIDATION MODEL SELECTION (K={cv})")
        print(f"{'='*60}")
        
        cv_results = []
        
        total_models = len(degrees) * (1 + 2*len(alphas))
        current = 0
        
        for degree in degrees:
            print(f"\n→ Testing degree = {degree}")
            
            # Linear
            current += 1
            print(f"  [{current}/{total_models}] Linear Regression...")
            
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                ('model', LinearRegression())
            ])
            
            scores = cross_val_score(pipeline, self.X_full, self.y_full, 
                                    cv=cv, scoring='r2', n_jobs=-1)
            
            cv_results.append({
                'Degree': degree,
                'Model': 'Linear',
                'Alpha': 'N/A',
                'CV_R2_mean': scores.mean(),
                'CV_R2_std': scores.std()
            })
            
            # Ridge
            for alpha in alphas:
                current += 1
                print(f"  [{current}/{total_models}] Ridge (α={alpha})...")
                
                pipeline = Pipeline([
                    ('scaler', StandardScaler()),
                    ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                    ('model', Ridge(alpha=alpha, random_state=42))
                ])
                
                scores = cross_val_score(pipeline, self.X_full, self.y_full, 
                                        cv=cv, scoring='r2', n_jobs=-1)
                
                cv_results.append({
                    'Degree': degree,
                    'Model': 'Ridge',
                    'Alpha': alpha,
                    'CV_R2_mean': scores.mean(),
                    'CV_R2_std': scores.std()
                })
            
            # Lasso
            for alpha in alphas:
                current += 1
                print(f"  [{current}/{total_models}] Lasso (α={alpha})...")
                
                pipeline = Pipeline([
                    ('scaler', StandardScaler()),
                    ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                    ('model', Lasso(alpha=alpha, random_state=42, max_iter=12000))
                ])
                
                scores = cross_val_score(pipeline, self.X_full, self.y_full, 
                                        cv=cv, scoring='r2', n_jobs=-1)
                
                cv_results.append({
                    'Degree': degree,
                    'Model': 'Lasso',
                    'Alpha': alpha,
                    'CV_R2_mean': scores.mean(),
                    'CV_R2_std': scores.std()
                })
        
        # Convert to DataFrame
        cv_df = pd.DataFrame(cv_results)
        cv_df = cv_df.sort_values('CV_R2_mean', ascending=False)
        
        # Get best model
        self.best_config = cv_df.iloc[0]
        
        print(f"\n{'='*60}")
        print("BEST MODEL SELECTED")
        print(f"{'='*60}")
        print(f"Model Type: {self.best_config['Model']}")
        print(f"Degree: {self.best_config['Degree']}")
        print(f"Alpha: {self.best_config['Alpha']}")
        print(f"CV R² (mean ± std): {self.best_config['CV_R2_mean']:.4f} ± {self.best_config['CV_R2_std']:.4f}")
        
        # Save CV results
        csv_path = self.output_dir / '11_cv_results.csv'
        cv_df.to_csv(csv_path, index=False)
        print(f"\n✓ CV results saved to: {csv_path}")
        
        return cv_df
    
    def train_final_model(self):
        """
        Train final model pada seluruh dataset.
        """
        print(f"\n{'='*60}")
        print("TRAINING FINAL MODEL")
        print(f"{'='*60}")
        
        degree = int(self.best_config['Degree'])
        model_type = self.best_config['Model']
        alpha = self.best_config['Alpha']
        
        # Create model
        if model_type == 'Linear':
            model = LinearRegression()
        elif model_type == 'Ridge':
            model = Ridge(alpha=alpha, random_state=42)
        else:  # Lasso
            model = Lasso(alpha=alpha, random_state=42, max_iter=12000)
        
        # Create pipeline
        self.final_model = Pipeline([
            ('scaler', StandardScaler()),
            ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
            ('model', model)
        ])
        
        # Train on full dataset
        self.final_model.fit(self.X_full, self.y_full)
        
        # Save model
        model_path = "artifacts/final_model.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(self.final_model, f)
        
        print(f"✓ Final model trained on {len(self.X_full)} samples")
        print(f"✓ Model saved to: {model_path}")
        
        return self.final_model
    
    def predict_new_samples(self, n_samples=5):
        """
        Generate dan prediksi untuk sampel baru.
        
        Parameters:
        -----------
        n_samples : int
            Jumlah sampel baru yang akan diprediksi
        """
        print(f"\n{'='*60}")
        print(f"PREDICTING {n_samples} NEW SAMPLES")
        print(f"{'='*60}")
        
        # Generate new samples (simulasi)
        rng = np.random.default_rng(99)
        
        new_samples = pd.DataFrame({
            'luas_tanah': rng.uniform(100, 450, n_samples),
            'luas_bangunan': rng.uniform(80, 350, n_samples),
            'kamar_tidur': rng.integers(2, 5, n_samples),
            'umur_bangunan': rng.uniform(1, 25, n_samples),
            'jarak_pusat': rng.uniform(2, 18, n_samples)
        })
        
        # Predict
        predictions = self.final_model.predict(new_samples.values)
        
        # Add predictions to DataFrame
        new_samples['predicted_harga_juta'] = predictions
        
        print("\nNew Samples Predictions:")
        print(new_samples.to_string(index=False))
        
        # Save to CSV
        csv_path = self.output_dir / '12_new_predictions.csv'
        new_samples.to_csv(csv_path, index=False)
        print(f"\n✓ Predictions saved to: {csv_path}")
        
        return new_samples
    
    def bootstrap_confidence_intervals(self, new_samples_df, n_bootstrap=200):
        """
        Hitung confidence intervals menggunakan bootstrap.
        
        Parameters:
        -----------
        new_samples_df : pd.DataFrame
            DataFrame berisi sampel baru
        n_bootstrap : int
            Jumlah iterasi bootstrap
        """
        print(f"\n{'='*60}")
        print(f"COMPUTING CONFIDENCE INTERVALS (Bootstrap n={n_bootstrap})")
        print(f"{'='*60}")
        
        # Get new samples (without predictions column)
        new_X = new_samples_df.drop('predicted_harga_juta', axis=1).values
        
        # Bootstrap
        rng = np.random.default_rng(42)
        bootstrap_preds = []
        
        degree = int(self.best_config['Degree'])
        model_type = self.best_config['Model']
        alpha = self.best_config['Alpha']
        
        for i in range(n_bootstrap):
            if (i+1) % 50 == 0:
                print(f"  Bootstrap iteration {i+1}/{n_bootstrap}...")
            
            # Resample
            indices = rng.integers(0, len(self.X_full), len(self.X_full))
            X_boot = self.X_full[indices]
            y_boot = self.y_full[indices]
            
            # Create and train model
            if model_type == 'Linear':
                model = LinearRegression()
            elif model_type == 'Ridge':
                model = Ridge(alpha=alpha, random_state=42)
            else:
                model = Lasso(alpha=alpha, random_state=42, max_iter=12000)
            
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                ('model', model)
            ])
            
            pipeline.fit(X_boot, y_boot)
            
            # Predict
            preds = pipeline.predict(new_X)
            bootstrap_preds.append(preds)
        
        # Calculate confidence intervals
        bootstrap_preds = np.array(bootstrap_preds)
        ci_lower = np.percentile(bootstrap_preds, 2.5, axis=0)
        ci_upper = np.percentile(bootstrap_preds, 97.5, axis=0)
        
        # Add to DataFrame
        result_df = new_samples_df.copy()
        result_df['CI_lower_95'] = ci_lower
        result_df['CI_upper_95'] = ci_upper
        result_df['CI_width'] = ci_upper - ci_lower
        
        print("\nPredictions with 95% Confidence Intervals:")
        print(result_df[['predicted_harga_juta', 'CI_lower_95', 'CI_upper_95', 'CI_width']].to_string(index=False))
        
        # Save
        csv_path = self.output_dir / '13_predictions_with_ci.csv'
        result_df.to_csv(csv_path, index=False)
        print(f"\n✓ Predictions with CI saved to: {csv_path}")
        
        # Visualize
        self._plot_predictions_with_ci(result_df)
        
        return result_df
    
    def _plot_predictions_with_ci(self, pred_df):
        """Plot predictions with confidence intervals."""
        
        plt.figure(figsize=(12, 6))
        
        x_pos = np.arange(len(pred_df))
        
        # Plot predictions
        plt.bar(x_pos, pred_df['predicted_harga_juta'], 
               alpha=0.7, color='skyblue', label='Predicted Price')
        
        # Plot error bars (CI)
        errors = [
            pred_df['predicted_harga_juta'] - pred_df['CI_lower_95'],
            pred_df['CI_upper_95'] - pred_df['predicted_harga_juta']
        ]
        
        plt.errorbar(x_pos, pred_df['predicted_harga_juta'], 
                    yerr=errors, fmt='none', ecolor='black', 
                    capsize=5, capthick=2, label='95% CI')
        
        plt.xlabel('Sample Index', fontsize=12, fontweight='bold')
        plt.ylabel('Predicted Price (juta Rupiah)', fontsize=12, fontweight='bold')
        plt.title('Final Predictions with 95% Confidence Intervals', 
                 fontsize=14, fontweight='bold')
        plt.xticks(x_pos)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        output_path = self.output_dir / '14_predictions_with_ci.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Prediction plot saved to: {output_path}")
    
    def run_full_pipeline(self):
        """
        Jalankan seluruh pipeline final prediction.
        """
        print(f"\n{'#'*60}")
        print("# RUNNING FINAL PREDICTION PIPELINE")
        print(f"{'#'*60}")
        
        # 1. Cross-validation selection
        cv_df = self.cross_validation_selection()
        
        # 2. Train final model
        self.train_final_model()
        
        # 3. Predict new samples
        new_samples = self.predict_new_samples(n_samples=5)
        
        # 4. Bootstrap confidence intervals
        pred_with_ci = self.bootstrap_confidence_intervals(new_samples, n_bootstrap=200)
        
        print(f"\n{'#'*60}")
        print("# FINAL PREDICTION COMPLETED")
        print(f"{'#'*60}")
        print(f"\n✓ All results saved to: {self.output_dir}/")
        
        return {
            'cv_results': cv_df,
            'final_model': self.final_model,
            'predictions': pred_with_ci
        }


if __name__ == "__main__":
    print("This module should be run from main.py")

