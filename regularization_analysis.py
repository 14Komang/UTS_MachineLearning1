"""
Regularization Analysis Module
===============================
Module ini bertanggung jawab untuk:
1. Analisis Ridge vs Lasso dengan alpha sweep
2. Feature importance analysis
3. Visualisasi koefisien model

"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, Lasso
from sklearn.pipeline import Pipeline

plt.style.use('seaborn-v0_8-whitegrid')

class RegularizationAnalysis:
    """Class untuk analisis regularisasi Ridge dan Lasso."""
    
    def __init__(self, X_train, X_test, y_train, y_test, 
                 best_degree, feature_names, output_dir="plots"):
        """
        Inisialisasi Regularization Analysis.
        
        Parameters:
        -----------
        X_train, X_test : np.ndarray
            Training dan testing features
        y_train, y_test : np.ndarray
            Training dan testing targets
        best_degree : int
            Derajat polynomial terbaik dari model selection
        feature_names : list
            Nama-nama fitur original
        output_dir : str
            Direktori untuk menyimpan visualisasi
        """
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.best_degree = best_degree
        self.feature_names = feature_names
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        print(f"\n{'='*60}")
        print("REGULARIZATION ANALYSIS INITIALIZED")
        print(f"{'='*60}")
        print(f"Best degree: {best_degree}")
        print(f"Number of features: {len(feature_names)}")
    
    def alpha_sweep_analysis(self, alphas=None):
        """
        Analisis pengaruh alpha terhadap performa Ridge dan Lasso.
        
        Parameters:
        -----------
        alphas : list
            List nilai alpha yang akan diuji
        """
        if alphas is None:
            alphas = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
        
        print(f"\n{'='*60}")
        print("ALPHA SWEEP ANALYSIS")
        print(f"{'='*60}")
        print(f"Testing {len(alphas)} alpha values: {alphas}")
        
        ridge_scores = []
        lasso_scores = []
        
        for alpha in alphas:
            print(f"  Processing alpha = {alpha}...")
            
            # Ridge
            ridge_pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('poly', PolynomialFeatures(degree=self.best_degree, include_bias=False)),
                ('model', Ridge(alpha=alpha, random_state=42))
            ])
            ridge_pipeline.fit(self.X_train, self.y_train)
            ridge_score = ridge_pipeline.score(self.X_test, self.y_test)
            ridge_scores.append(ridge_score)
            
            # Lasso
            lasso_pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('poly', PolynomialFeatures(degree=self.best_degree, include_bias=False)),
                ('model', Lasso(alpha=alpha, random_state=42, max_iter=12000))
            ])
            lasso_pipeline.fit(self.X_train, self.y_train)
            lasso_score = lasso_pipeline.score(self.X_test, self.y_test)
            lasso_scores.append(lasso_score)
        
        # Plot
        plt.figure(figsize=(12, 6))
        
        plt.semilogx(alphas, ridge_scores, 'o-', linewidth=2, markersize=8, 
                    label='Ridge', color='blue')
        plt.semilogx(alphas, lasso_scores, 's-', linewidth=2, markersize=8, 
                    label='Lasso', color='red')
        
        plt.xlabel('Alpha (log scale)', fontsize=12, fontweight='bold')
        plt.ylabel('Test R² Score', fontsize=12, fontweight='bold')
        plt.title(f'Ridge vs Lasso: R² Score vs Alpha (Degree {self.best_degree})', 
                 fontsize=14, fontweight='bold')
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        
        # Tambahkan best alpha annotations
        best_ridge_idx = np.argmax(ridge_scores)
        best_lasso_idx = np.argmax(lasso_scores)
        
        plt.annotate(f'Best Ridge\nα={alphas[best_ridge_idx]}\nR²={ridge_scores[best_ridge_idx]:.4f}',
                    xy=(alphas[best_ridge_idx], ridge_scores[best_ridge_idx]),
                    xytext=(10, 10), textcoords='offset points',
                    bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        
        plt.annotate(f'Best Lasso\nα={alphas[best_lasso_idx]}\nR²={lasso_scores[best_lasso_idx]:.4f}',
                    xy=(alphas[best_lasso_idx], lasso_scores[best_lasso_idx]),
                    xytext=(10, -30), textcoords='offset points',
                    bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        
        plt.tight_layout()
        
        output_path = self.output_dir / '9_alpha_sweep.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Alpha sweep plot saved to: {output_path}")
        print(f"\nBest Ridge: α={alphas[best_ridge_idx]}, R²={ridge_scores[best_ridge_idx]:.4f}")
        print(f"Best Lasso: α={alphas[best_lasso_idx]}, R²={lasso_scores[best_lasso_idx]:.4f}")
        
        return {
            'alphas': alphas,
            'ridge_scores': ridge_scores,
            'lasso_scores': lasso_scores,
            'best_ridge_alpha': alphas[best_ridge_idx],
            'best_lasso_alpha': alphas[best_lasso_idx]
        }
    
    def feature_importance_analysis(self, alpha=1.0):
        """
        Analisis feature importance menggunakan koefisien model.
        
        Parameters:
        -----------
        alpha : float
            Nilai alpha untuk regularisasi
        """
        print(f"\n{'='*60}")
        print("FEATURE IMPORTANCE ANALYSIS")
        print(f"{'='*60}")
        
        # Train Ridge dan Lasso dengan alpha yang sama
        ridge_pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('poly', PolynomialFeatures(degree=self.best_degree, include_bias=False)),
            ('model', Ridge(alpha=alpha, random_state=42))
        ])
        ridge_pipeline.fit(self.X_train, self.y_train)
        
        lasso_pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('poly', PolynomialFeatures(degree=self.best_degree, include_bias=False)),
            ('model', Lasso(alpha=alpha, random_state=42, max_iter=12000))
        ])
        lasso_pipeline.fit(self.X_train, self.y_train)
        
        # Get feature names
        poly = PolynomialFeatures(degree=self.best_degree, include_bias=False)
        poly.fit(self.X_train)
        poly_feature_names = poly.get_feature_names_out(self.feature_names)
        
        # Get coefficients
        ridge_coef = ridge_pipeline.named_steps['model'].coef_
        lasso_coef = lasso_pipeline.named_steps['model'].coef_
        
        # Create DataFrame
        coef_df = pd.DataFrame({
            'Feature': poly_feature_names,
            'Ridge_Coef': ridge_coef,
            'Lasso_Coef': lasso_coef,
            'Ridge_Abs': np.abs(ridge_coef),
            'Lasso_Abs': np.abs(lasso_coef)
        })
        
        # Sort by absolute value
        coef_df_sorted = coef_df.sort_values('Ridge_Abs', ascending=False)
        
        # Count zero coefficients in Lasso
        lasso_zeros = (lasso_coef == 0).sum()
        print(f"\nLasso eliminated {lasso_zeros} features (coef = 0)")
        print(f"Ridge kept all {len(ridge_coef)} features")
        
        # Plot top 20 features
        top_n = min(20, len(coef_df_sorted))
        top_features = coef_df_sorted.head(top_n)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
        
        # Ridge coefficients
        colors_ridge = ['green' if x > 0 else 'red' for x in top_features['Ridge_Coef']]
        ax1.barh(range(top_n), top_features['Ridge_Coef'], color=colors_ridge, alpha=0.7)
        ax1.set_yticks(range(top_n))
        ax1.set_yticklabels(top_features['Feature'], fontsize=9)
        ax1.set_xlabel('Coefficient Value', fontsize=11, fontweight='bold')
        ax1.set_title(f'Top {top_n} Features - Ridge (α={alpha})', 
                     fontsize=12, fontweight='bold')
        ax1.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax1.grid(True, alpha=0.3, axis='x')
        
        # Lasso coefficients
        colors_lasso = ['green' if x > 0 else 'red' for x in top_features['Lasso_Coef']]
        ax2.barh(range(top_n), top_features['Lasso_Coef'], color=colors_lasso, alpha=0.7)
        ax2.set_yticks(range(top_n))
        ax2.set_yticklabels(top_features['Feature'], fontsize=9)
        ax2.set_xlabel('Coefficient Value', fontsize=11, fontweight='bold')
        ax2.set_title(f'Top {top_n} Features - Lasso (α={alpha})', 
                     fontsize=12, fontweight='bold')
        ax2.axvline(x=0, color='black', linestyle='--', linewidth=1)
        ax2.grid(True, alpha=0.3, axis='x')
        
        plt.suptitle(f'Feature Importance Comparison (Degree {self.best_degree})', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = self.output_dir / '10_feature_importance.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Feature importance plot saved to: {output_path}")
        
        # Save coefficients to CSV
        csv_path = self.output_dir / '10_feature_coefficients.csv'
        coef_df_sorted.to_csv(csv_path, index=False)
        print(f"✓ Feature coefficients saved to: {csv_path}")
        
        return coef_df_sorted
    
    def run_full_analysis(self):
        """
        Jalankan seluruh pipeline regularization analysis.
        """
        print(f"\n{'#'*60}")
        print("# RUNNING FULL REGULARIZATION ANALYSIS")
        print(f"{'#'*60}")
        
        # 1. Alpha sweep
        alpha_results = self.alpha_sweep_analysis()
        
        # 2. Feature importance
        coef_df = self.feature_importance_analysis(alpha=1.0)
        
        print(f"\n{'#'*60}")
        print("# REGULARIZATION ANALYSIS COMPLETED")
        print(f"{'#'*60}")
        print(f"\n✓ All visualizations saved to: {self.output_dir}/")
        
        return {
            'alpha_results': alpha_results,
            'coefficients': coef_df
        }


if __name__ == "__main__":
    print("This module should be run from main.py")

