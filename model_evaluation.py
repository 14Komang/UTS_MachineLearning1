"""
Model Evaluation Module
========================
Module ini bertanggung jawab untuk:
1. Evaluasi performa semua model
2. Learning curves untuk deteksi overfitting/underfitting
3. Visualisasi predicted vs actual
4. Residual plots
5. Comparison plots (R² vs Degree)

"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import learning_curve
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

plt.style.use('seaborn-v0_8-whitegrid')

class ModelEvaluation:
    """Class untuk evaluasi dan visualisasi performa model."""
    
    def __init__(self, X_train, X_test, y_train, y_test, X_full, y_full, 
                 models_dict, results_df, output_dir="plots"):
        """
        Inisialisasi Model Evaluation.
        
        Parameters:
        -----------
        X_train, X_test : np.ndarray
            Training dan testing features
        y_train, y_test : np.ndarray
            Training dan testing targets
        X_full, y_full : np.ndarray
            Full dataset (untuk learning curves)
        models_dict : dict
            Dictionary berisi semua trained models
        results_df : pd.DataFrame
            DataFrame berisi hasil training
        output_dir : str
            Direktori untuk menyimpan visualisasi
        """
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.X_full = X_full
        self.y_full = y_full
        self.models = models_dict
        self.results_df = results_df
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        print(f"\n{'='*60}")
        print("MODEL EVALUATION INITIALIZED")
        print(f"{'='*60}")
        print(f"Number of models: {len(models_dict)}")
        print(f"Output directory: {self.output_dir}")
    
    def plot_metrics_comparison(self):
        """
        Buat tabel perbandingan metrik untuk semua model.
        """
        print(f"\n{'='*60}")
        print("CREATING METRICS COMPARISON TABLE")
        print(f"{'='*60}")
        
        # Pilih kolom penting
        display_cols = ['Degree', 'Model', 'Alpha', 'Train_R2', 'Test_R2', 
                       'Train_RMSE', 'Test_RMSE', 'Test_MAE']
        
        # Sort by Test_R2
        df_display = self.results_df[display_cols].sort_values('Test_R2', ascending=False)
        
        # Tampilkan top 20
        print("\nTop 20 Models by Test R²:")
        print(df_display.head(20).to_string(index=False))
        
        # Save to CSV
        output_path = self.output_dir / '5_metrics_comparison.csv'
        df_display.to_csv(output_path, index=False)
        print(f"\n✓ Metrics comparison saved to: {output_path}")
        
        return df_display
    
    def plot_learning_curves(self, degrees=[1, 2, 3, 4, 5]):
        """
        Buat learning curves untuk deteksi overfitting/underfitting.
        
        Parameters:
        -----------
        degrees : list
            List derajat polynomial untuk learning curves
        """
        print(f"\n{'='*60}")
        print("CREATING LEARNING CURVES")
        print(f"{'='*60}")
        
        n_degrees = len(degrees)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for idx, degree in enumerate(degrees):
            ax = axes[idx]
            
            print(f"  Processing degree {degree}...")
            
            # Buat pipeline
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
                ('model', LinearRegression())
            ])
            
            # Hitung learning curve
            train_sizes, train_scores, val_scores = learning_curve(
                pipeline, self.X_full, self.y_full,
                cv=5,
                scoring='r2',
                train_sizes=np.linspace(0.1, 1.0, 10),
                random_state=42,
                n_jobs=-1
            )
            
            # Hitung mean dan std
            train_mean = train_scores.mean(axis=1)
            train_std = train_scores.std(axis=1)
            val_mean = val_scores.mean(axis=1)
            val_std = val_scores.std(axis=1)
            
            # Plot
            ax.plot(train_sizes, train_mean, 'o-', color='blue', 
                   label='Training Score', linewidth=2, markersize=6)
            ax.fill_between(train_sizes, train_mean - train_std, 
                           train_mean + train_std, alpha=0.2, color='blue')
            
            ax.plot(train_sizes, val_mean, 'o-', color='red', 
                   label='Cross-Validation Score', linewidth=2, markersize=6)
            ax.fill_between(train_sizes, val_mean - val_std, 
                           val_mean + val_std, alpha=0.2, color='red')
            
            ax.set_xlabel('Training Set Size', fontsize=11, fontweight='bold')
            ax.set_ylabel('R² Score', fontsize=11, fontweight='bold')
            ax.set_title(f'Learning Curve (Degree {degree})', 
                        fontsize=12, fontweight='bold')
            ax.legend(loc='lower right', fontsize=9)
            ax.grid(True, alpha=0.3)
            
            # Tambahkan informasi final scores
            final_train = train_mean[-1]
            final_val = val_mean[-1]
            gap = final_train - final_val
            
            textstr = f'Final Train: {final_train:.3f}\nFinal CV: {final_val:.3f}\nGap: {gap:.3f}'
            ax.text(0.05, 0.95, textstr, transform=ax.transAxes,
                   fontsize=9, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Hapus subplot terakhir jika tidak digunakan
        if n_degrees < len(axes):
            fig.delaxes(axes[-1])
        
        plt.suptitle('Learning Curves untuk Berbagai Derajat Polynomial', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        output_path = self.output_dir / '6_learning_curves.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Learning curves saved to: {output_path}")
    
    def plot_predicted_vs_actual(self, model_name=None):
        """
        Plot predicted vs actual untuk model terbaik.
        
        Parameters:
        -----------
        model_name : str
            Nama model yang akan divisualisasikan (None = best model)
        """
        print(f"\n{'='*60}")
        print("CREATING PREDICTED VS ACTUAL PLOT")
        print(f"{'='*60}")
        
        # Pilih model terbaik jika tidak dispesifikasi
        if model_name is None:
            best_row = self.results_df.sort_values('Test_R2', ascending=False).iloc[0]
            degree = best_row['Degree']
            model_type = best_row['Model']
            alpha = best_row['Alpha']
            
            # Cari model di dictionary
            if model_type == 'Linear':
                model_name = f'Linear_deg{degree}'
            elif model_type == 'Ridge':
                model_name = f'Ridge_alpha{alpha}_deg{degree}'
            else:  # Lasso
                model_name = f'Lasso_alpha{alpha}_deg{degree}'
            
            print(f"  Using best model: {model_name}")
            print(f"  Test R²: {best_row['Test_R2']:.4f}")
        
        # Get model
        model = self.models[model_name]
        
        # Prediksi
        y_pred = model.predict(self.X_test)
        
        # Buat plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: Scatter plot
        ax1.scatter(self.y_test, y_pred, alpha=0.6, s=50, 
                   edgecolors='black', linewidth=0.5)
        
        # Perfect prediction line
        min_val = min(self.y_test.min(), y_pred.min())
        max_val = max(self.y_test.max(), y_pred.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 
                'r--', linewidth=2, label='Perfect Prediction')
        
        ax1.set_xlabel('Actual Values', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Predicted Values', fontsize=12, fontweight='bold')
        ax1.set_title('Predicted vs Actual Values', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Tambahkan metrik
        from sklearn.metrics import r2_score, mean_squared_error
        r2 = r2_score(self.y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
        
        textstr = f'R² = {r2:.4f}\nRMSE = {rmse:.2f}'
        ax1.text(0.05, 0.95, textstr, transform=ax1.transAxes,
                fontsize=11, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        # Plot 2: Residual plot
        residuals = self.y_test - y_pred
        
        ax2.scatter(y_pred, residuals, alpha=0.6, s=50,
                   edgecolors='black', linewidth=0.5)
        ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
        
        # Tambahkan confidence bands (±2 std)
        std_residuals = residuals.std()
        ax2.axhline(y=2*std_residuals, color='green', linestyle=':', 
                   linewidth=1.5, alpha=0.7, label='±2σ')
        ax2.axhline(y=-2*std_residuals, color='green', linestyle=':', 
                   linewidth=1.5, alpha=0.7)
        
        ax2.set_xlabel('Predicted Values', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Residuals', fontsize=12, fontweight='bold')
        ax2.set_title('Residual Plot', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(f'Model Evaluation: {model_name}', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        output_path = self.output_dir / '7_predicted_vs_actual.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Predicted vs actual plot saved to: {output_path}")
    
    def plot_r2_comparison(self):
        """
        Plot perbandingan R² score untuk berbagai degree dan model.
        """
        print(f"\n{'='*60}")
        print("CREATING R² COMPARISON PLOT")
        print(f"{'='*60}")
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: R² vs Degree untuk Linear model
        linear_results = self.results_df[self.results_df['Model'] == 'Linear']
        
        ax1.plot(linear_results['Degree'], linear_results['Train_R2'], 
                'o-', label='Train R²', linewidth=2, markersize=8)
        ax1.plot(linear_results['Degree'], linear_results['Test_R2'], 
                's-', label='Test R²', linewidth=2, markersize=8)
        
        ax1.set_xlabel('Polynomial Degree', fontsize=12, fontweight='bold')
        ax1.set_ylabel('R² Score', fontsize=12, fontweight='bold')
        ax1.set_title('R² Score vs Polynomial Degree (Linear Regression)', 
                     fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(linear_results['Degree'])
        
        # Plot 2: Comparison semua model types
        for model_type in ['Linear', 'Ridge', 'Lasso']:
            if model_type == 'Linear':
                model_data = self.results_df[self.results_df['Model'] == model_type]
                ax2.plot(model_data['Degree'], model_data['Test_R2'], 
                        'o-', label=model_type, linewidth=2, markersize=8)
            else:
                # Ambil alpha terbaik untuk setiap degree
                for degree in self.results_df['Degree'].unique():
                    degree_data = self.results_df[
                        (self.results_df['Model'] == model_type) & 
                        (self.results_df['Degree'] == degree)
                    ]
                    if not degree_data.empty:
                        best_alpha_row = degree_data.nlargest(1, 'Test_R2').iloc[0]
                        ax2.plot(degree, best_alpha_row['Test_R2'], 
                                'o', markersize=8)
                
                # Connect points
                best_per_degree = []
                degrees = []
                for degree in sorted(self.results_df['Degree'].unique()):
                    degree_data = self.results_df[
                        (self.results_df['Model'] == model_type) & 
                        (self.results_df['Degree'] == degree)
                    ]
                    if not degree_data.empty:
                        best_r2 = degree_data['Test_R2'].max()
                        best_per_degree.append(best_r2)
                        degrees.append(degree)
                
                ax2.plot(degrees, best_per_degree, '-', 
                        label=f'{model_type} (best α)', linewidth=2)
        
        ax2.set_xlabel('Polynomial Degree', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Test R² Score', fontsize=12, fontweight='bold')
        ax2.set_title('Model Comparison: Test R² vs Polynomial Degree', 
                     fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        output_path = self.output_dir / '8_r2_comparison.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ R² comparison plot saved to: {output_path}")
    
    def run_full_evaluation(self):
        """
        Jalankan seluruh pipeline evaluasi.
        """
        print(f"\n{'#'*60}")
        print("# RUNNING FULL EVALUATION PIPELINE")
        print(f"{'#'*60}")
        
        # 1. Metrics comparison
        self.plot_metrics_comparison()
        
        # 2. Learning curves
        self.plot_learning_curves()
        
        # 3. Predicted vs actual
        self.plot_predicted_vs_actual()
        
        # 4. R² comparison
        self.plot_r2_comparison()
        
        print(f"\n{'#'*60}")
        print("# EVALUATION COMPLETED")
        print(f"{'#'*60}")
        print(f"\n✓ All visualizations saved to: {self.output_dir}/")


if __name__ == "__main__":
    print("This module should be run from main.py")

