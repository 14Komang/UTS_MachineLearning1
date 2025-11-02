"""
Exploratory Data Analysis (EDA) Module
=======================================
Module ini bertanggung jawab untuk:
1. Analisis statistik deskriptif
2. Visualisasi distribusi fitur
3. Analisis korelasi
4. Deteksi outliers
5. Scatter plots fitur vs target

Author: UTS Machine Learning Project
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style untuk visualisasi yang lebih menarik
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class EDAAnalysis:
    """Class untuk melakukan Exploratory Data Analysis secara komprehensif."""
    
    def __init__(self, df, output_dir="plots"):
        """
        Inisialisasi EDA Analysis.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Dataset yang akan dianalisis
        output_dir : str
            Direktori untuk menyimpan plot
        """
        self.df = df
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        print(f"\n{'='*60}")
        print("EXPLORATORY DATA ANALYSIS INITIALIZED")
        print(f"{'='*60}")
        print(f"Dataset shape: {df.shape}")
        print(f"Output directory: {self.output_dir}")
    
    def summary_statistics(self):
        """
        Tampilkan dan simpan statistik deskriptif dataset.
        """
        print(f"\n{'='*60}")
        print("SUMMARY STATISTICS")
        print(f"{'='*60}\n")
        
        # Statistik deskriptif
        desc = self.df.describe()
        print(desc)
        
        # Informasi tambahan
        print(f"\n{'='*60}")
        print("ADDITIONAL INFORMATION")
        print(f"{'='*60}")
        print(f"\nData types:")
        print(self.df.dtypes)
        
        print(f"\nMissing values:")
        missing = self.df.isnull().sum()
        if missing.sum() == 0:
            print("✓ No missing values found")
        else:
            print(missing[missing > 0])
        
        return desc
    
    def plot_distributions(self):
        """
        Buat histogram untuk distribusi setiap fitur.
        """
        print(f"\n{'='*60}")
        print("CREATING DISTRIBUTION PLOTS")
        print(f"{'='*60}")
        
        n_cols = len(self.df.columns)
        n_rows = (n_cols + 2) // 3  # 3 kolom per baris
        
        fig, axes = plt.subplots(n_rows, 3, figsize=(18, 5*n_rows))
        axes = axes.flatten()
        
        for idx, col in enumerate(self.df.columns):
            ax = axes[idx]
            
            # Histogram dengan KDE
            self.df[col].hist(bins=30, ax=ax, alpha=0.7, color='skyblue', edgecolor='black')
            ax.set_title(f'Distribusi {col}', fontsize=12, fontweight='bold')
            ax.set_xlabel(col, fontsize=10)
            ax.set_ylabel('Frekuensi', fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Tambahkan garis mean dan median
            mean_val = self.df[col].mean()
            median_val = self.df[col].median()
            ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
            ax.axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: {median_val:.2f}')
            ax.legend(fontsize=8)
        
        # Hapus axes yang tidak digunakan
        for idx in range(n_cols, len(axes)):
            fig.delaxes(axes[idx])
        
        plt.suptitle('Distribusi Semua Fitur', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        
        output_path = self.output_dir / '1_distributions.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Distribution plots saved to: {output_path}")
    
    def plot_scatter_vs_target(self, target_col='harga_juta'):
        """
        Buat scatter plot untuk setiap fitur vs target.
        
        Parameters:
        -----------
        target_col : str
            Nama kolom target
        """
        print(f"\n{'='*60}")
        print("CREATING SCATTER PLOTS (Features vs Target)")
        print(f"{'='*60}")
        
        features = [col for col in self.df.columns if col != target_col]
        n_features = len(features)
        n_rows = (n_features + 1) // 2  # 2 kolom per baris
        
        fig, axes = plt.subplots(n_rows, 2, figsize=(16, 5*n_rows))
        axes = axes.flatten()
        
        for idx, feature in enumerate(features):
            ax = axes[idx]
            
            # Scatter plot
            ax.scatter(self.df[feature], self.df[target_col], 
                      alpha=0.6, s=30, color='navy', edgecolors='black', linewidth=0.5)
            
            # Hitung korelasi
            corr = self.df[feature].corr(self.df[target_col])
            
            # Tambahkan trend line
            z = np.polyfit(self.df[feature], self.df[target_col], 1)
            p = np.poly1d(z)
            ax.plot(self.df[feature], p(self.df[feature]), 
                   "r--", linewidth=2, alpha=0.8, label=f'Trend line')
            
            ax.set_xlabel(feature, fontsize=11, fontweight='bold')
            ax.set_ylabel(target_col, fontsize=11, fontweight='bold')
            ax.set_title(f'{feature} vs {target_col}\nCorrelation: {corr:.3f}', 
                        fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=9)
        
        # Hapus axes yang tidak digunakan
        if n_features % 2 != 0:
            fig.delaxes(axes[-1])
        
        plt.suptitle(f'Scatter Plots: Features vs {target_col}', 
                    fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        
        output_path = self.output_dir / '2_scatter_vs_target.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Scatter plots saved to: {output_path}")
    
    def plot_correlation_matrix(self):
        """
        Buat heatmap untuk correlation matrix.
        """
        print(f"\n{'='*60}")
        print("CREATING CORRELATION MATRIX")
        print(f"{'='*60}")
        
        # Hitung correlation matrix
        corr_matrix = self.df.corr()
        
        # Buat heatmap
        plt.figure(figsize=(12, 10))
        
        # Mask untuk upper triangle
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        # Heatmap dengan anotasi
        sns.heatmap(corr_matrix, 
                   mask=mask,
                   annot=True, 
                   fmt='.3f',
                   cmap='coolwarm',
                   center=0,
                   square=True,
                   linewidths=1,
                   cbar_kws={"shrink": 0.8},
                   vmin=-1, vmax=1)
        
        plt.title('Correlation Matrix Heatmap', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        
        output_path = self.output_dir / '3_correlation_matrix.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Correlation matrix saved to: {output_path}")
        print(f"\nCorrelation with target (harga_juta):")
        print(corr_matrix['harga_juta'].sort_values(ascending=False))
        
        return corr_matrix
    
    def detect_outliers(self, target_col='harga_juta'):
        """
        Deteksi outliers menggunakan IQR method dan visualisasi boxplot.
        
        Parameters:
        -----------
        target_col : str
            Nama kolom target untuk analisis outlier
        """
        print(f"\n{'='*60}")
        print("OUTLIER DETECTION")
        print(f"{'='*60}")
        
        # IQR method untuk target
        Q1 = self.df[target_col].quantile(0.25)
        Q3 = self.df[target_col].quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = self.df[(self.df[target_col] < lower_bound) | 
                          (self.df[target_col] > upper_bound)]
        
        print(f"\nOutlier Analysis for '{target_col}':")
        print(f"  Q1 (25th percentile): {Q1:.2f}")
        print(f"  Q3 (75th percentile): {Q3:.2f}")
        print(f"  IQR: {IQR:.2f}")
        print(f"  Lower bound: {lower_bound:.2f}")
        print(f"  Upper bound: {upper_bound:.2f}")
        print(f"  Number of outliers: {len(outliers)} ({len(outliers)/len(self.df)*100:.2f}%)")
        
        # Boxplot untuk semua fitur
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        for idx, col in enumerate(self.df.columns):
            ax = axes[idx]
            
            # Boxplot
            bp = ax.boxplot(self.df[col], vert=True, patch_artist=True,
                           boxprops=dict(facecolor='lightblue', alpha=0.7),
                           medianprops=dict(color='red', linewidth=2),
                           whiskerprops=dict(color='blue', linewidth=1.5),
                           capprops=dict(color='blue', linewidth=1.5))
            
            ax.set_title(f'Boxplot: {col}', fontsize=12, fontweight='bold')
            ax.set_ylabel('Value', fontsize=10)
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.suptitle('Boxplots untuk Deteksi Outliers', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        output_path = self.output_dir / '4_outliers_boxplot.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Boxplot saved to: {output_path}")
        
        return outliers
    
    def run_full_eda(self):
        """
        Jalankan seluruh pipeline EDA.
        """
        print(f"\n{'#'*60}")
        print("# RUNNING FULL EDA PIPELINE")
        print(f"{'#'*60}")
        
        # 1. Summary statistics
        desc = self.summary_statistics()
        
        # 2. Distribution plots
        self.plot_distributions()
        
        # 3. Scatter plots vs target
        self.plot_scatter_vs_target()
        
        # 4. Correlation matrix
        corr = self.plot_correlation_matrix()
        
        # 5. Outlier detection
        outliers = self.detect_outliers()
        
        print(f"\n{'#'*60}")
        print("# EDA COMPLETED")
        print(f"{'#'*60}")
        print(f"\n✓ All visualizations saved to: {self.output_dir}/")
        
        return {
            'description': desc,
            'correlation': corr,
            'outliers': outliers
        }


if __name__ == "__main__":
    # Contoh penggunaan
    from data_preparation import DataPreparation
    
    # Load data
    prep = DataPreparation(generate_new=False)
    prep.load_or_generate_data()
    
    # Run EDA
    eda = EDAAnalysis(prep.df)
    results = eda.run_full_eda()
    
    print("\n📊 EDA Summary:")
    print(f"   Visualizations created: 4")
    print(f"   Outliers detected: {len(results['outliers'])}")

