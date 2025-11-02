"""
Data Preparation Module
=======================
Module ini bertanggung jawab untuk:
1. Generate synthetic dataset dengan relasi non-linear
2. Load dataset dari CSV
3. Preprocessing data (handling missing values, train-test split, scaling)

"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle

# Konfigurasi global
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

class DataPreparation:
    """Class untuk menangani persiapan data dari awal hingga siap untuk modeling."""
    
    def __init__(self, csv_path="dataset_properti.csv", generate_new=True):
        """
        Inisialisasi DataPreparation.
        
        Parameters:
        -----------
        csv_path : str
            Path untuk menyimpan/load dataset CSV
        generate_new : bool
            True untuk generate dataset baru, False untuk load dari CSV
        """
        self.csv_path = csv_path
        self.generate_new = generate_new
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None
        
        # Buat folder artifacts jika belum ada
        Path("artifacts").mkdir(exist_ok=True)
        Path("plots").mkdir(exist_ok=True)
        
    def generate_synthetic_dataset(self, n_samples=300, random_state=42):
        """
        Generate dataset sintetis dengan relasi non-linear yang realistis.
        
        Dataset ini mensimulasikan harga properti berdasarkan:
        - Luas tanah (50-500 m²)
        - Luas bangunan (30-400 m²)
        - Jumlah kamar tidur (1-5)
        - Umur bangunan (0-30 tahun)
        - Jarak ke pusat kota (1-20 km)
        
        Formula harga mencakup:
        - Komponen linear (base price)
        - Interaksi antar fitur
        - Komponen non-linear (kuadratik)
        - Noise realistis
        
        Parameters:
        -----------
        n_samples : int
            Jumlah sampel yang akan digenerate (default: 300)
        random_state : int
            Random seed untuk reproducibility
            
        Returns:
        --------
        pd.DataFrame
            DataFrame dengan 6 kolom (5 fitur + 1 target)
        """
        print(f"\n{'='*60}")
        print("GENERATING SYNTHETIC DATASET")
        print(f"{'='*60}")
        
        rng = np.random.default_rng(random_state)
        
        # Generate fitur-fitur dengan distribusi realistis
        luas_tanah = rng.uniform(50, 500, n_samples)
        luas_bangunan = rng.uniform(30, 400, n_samples)
        kamar_tidur = rng.integers(1, 6, n_samples)
        umur_bangunan = rng.uniform(0, 30, n_samples)
        jarak_pusat = rng.uniform(1, 20, n_samples)
        
        # Formula harga dengan komponen yang berbeda dari contoh
        # Base price: kombinasi linear dari semua fitur
        base_price = (
            100 +  # Base constant
            1.8 * luas_bangunan +  # Pengaruh luas bangunan
            0.6 * luas_tanah +  # Pengaruh luas tanah
            85 * kamar_tidur +  # Pengaruh jumlah kamar
            -12 * umur_bangunan +  # Pengaruh negatif umur
            -25 * jarak_pusat  # Pengaruh negatif jarak
        )
        
        # Interaksi antar fitur (berbeda dari contoh)
        interaction_effect = (
            0.012 * (luas_bangunan * kamar_tidur) +  # Interaksi bangunan-kamar
            0.004 * (luas_tanah * kamar_tidur) +  # Interaksi tanah-kamar
            -0.5 * (umur_bangunan * jarak_pusat)  # Interaksi negatif umur-jarak
        )
        
        # Komponen non-linear (kuadratik)
        nonlinear_effect = (
            0.0012 * (luas_bangunan ** 2) +  # Efek kuadratik luas bangunan
            0.0005 * (luas_tanah ** 2) +  # Efek kuadratik luas tanah
            -0.15 * (umur_bangunan ** 2) +  # Efek kuadratik umur (depreciation)
            -0.08 * (jarak_pusat ** 2)  # Efek kuadratik jarak
        )
        
        # Tambahkan noise realistis
        noise = rng.normal(0, 100, n_samples)
        
        # Hitung harga final dan clip ke range realistis
        harga_juta = np.clip(
            base_price + interaction_effect + nonlinear_effect + noise,
            200,  # Harga minimum
            5000  # Harga maksimum
        )
        
        # Buat DataFrame
        df = pd.DataFrame({
            "luas_tanah": luas_tanah,
            "luas_bangunan": luas_bangunan,
            "kamar_tidur": kamar_tidur,
            "umur_bangunan": umur_bangunan,
            "jarak_pusat": jarak_pusat,
            "harga_juta": harga_juta
        })
        
        print(f"✓ Dataset berhasil digenerate dengan {n_samples} sampel")
        print(f"✓ Jumlah fitur: {len(df.columns) - 1}")
        print(f"✓ Target variable: harga_juta")
        print(f"✓ Range harga: {harga_juta.min():.2f} - {harga_juta.max():.2f} juta")
        
        return df
    
    def load_or_generate_data(self):
        """
        Load dataset dari CSV atau generate baru jika diperlukan.
        
        Returns:
        --------
        pd.DataFrame
            Dataset yang siap digunakan
        """
        if self.generate_new or not Path(self.csv_path).exists():
            print(f"\n→ Generating new dataset...")
            self.df = self.generate_synthetic_dataset()
            self.df.to_csv(self.csv_path, index=False)
            print(f"✓ Dataset disimpan ke: {self.csv_path}")
        else:
            print(f"\n→ Loading dataset dari: {self.csv_path}")
            self.df = pd.read_csv(self.csv_path)
            print(f"✓ Dataset berhasil dimuat: {self.df.shape}")
        
        return self.df
    
    def handle_missing_values(self):
        """
        Handle missing values dengan median imputation.
        
        Returns:
        --------
        pd.DataFrame
            DataFrame yang sudah dibersihkan
        """
        print(f"\n{'='*60}")
        print("HANDLING MISSING VALUES")
        print(f"{'='*60}")
        
        # Cek missing values
        missing_count = self.df.isnull().sum().sum()
        
        if missing_count > 0:
            print(f"⚠ Ditemukan {missing_count} missing values")
            print("\nDetail missing values per kolom:")
            print(self.df.isnull().sum())
            
            # Imputasi dengan median untuk kolom numerik
            self.df = self.df.fillna(self.df.median(numeric_only=True))
            print(f"\n✓ Missing values berhasil diimputasi dengan median")
        else:
            print("✓ Tidak ada missing values dalam dataset")
        
        return self.df
    
    def split_data(self, test_size=0.30, random_state=42):
        """
        Split data menjadi training dan testing set.
        
        Parameters:
        -----------
        test_size : float
            Proporsi data untuk testing (default: 0.30 = 30%)
        random_state : int
            Random seed untuk reproducibility
            
        Returns:
        --------
        tuple
            (X_train, X_test, y_train, y_test)
        """
        print(f"\n{'='*60}")
        print("SPLITTING DATA")
        print(f"{'='*60}")
        
        # Pisahkan fitur dan target
        X = self.df.drop("harga_juta", axis=1).values
        y = self.df["harga_juta"].values
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state
        )
        
        print(f"✓ Data split ratio: {int((1-test_size)*100)}% train, {int(test_size*100)}% test")
        print(f"✓ Training samples: {len(self.X_train)}")
        print(f"✓ Testing samples: {len(self.X_test)}")
        print(f"✓ Number of features: {self.X_train.shape[1]}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def scale_features(self):
        """
        Standardize features menggunakan StandardScaler.
        Fit hanya pada training data untuk mencegah data leakage.
        
        Returns:
        --------
        StandardScaler
            Fitted scaler object
        """
        print(f"\n{'='*60}")
        print("FEATURE SCALING")
        print(f"{'='*60}")
        
        # Fit scaler hanya pada training data
        self.scaler = StandardScaler()
        self.scaler.fit(self.X_train)
        
        # Simpan scaler untuk digunakan nanti
        scaler_path = "artifacts/scaler.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        print(f"✓ Features berhasil di-standardize")
        print(f"✓ Scaler disimpan ke: {scaler_path}")
        print(f"\nScaler statistics (dari training data):")
        print(f"  Mean: {self.scaler.mean_}")
        print(f"  Std:  {self.scaler.scale_}")
        
        return self.scaler
    
    def run_full_preparation(self):
        """
        Jalankan seluruh pipeline data preparation.
        
        Returns:
        --------
        dict
            Dictionary berisi semua komponen yang diperlukan
        """
        print(f"\n{'#'*60}")
        print("# DATA PREPARATION PIPELINE")
        print(f"{'#'*60}")
        
        # 1. Load atau generate data
        self.load_or_generate_data()
        
        # 2. Handle missing values
        self.handle_missing_values()
        
        # 3. Split data
        self.split_data()
        
        # 4. Scale features
        self.scale_features()
        
        print(f"\n{'#'*60}")
        print("# DATA PREPARATION COMPLETED")
        print(f"{'#'*60}\n")
        
        return {
            'df': self.df,
            'X_train': self.X_train,
            'X_test': self.X_test,
            'y_train': self.y_train,
            'y_test': self.y_test,
            'scaler': self.scaler
        }


if __name__ == "__main__":
    # Contoh penggunaan
    prep = DataPreparation(generate_new=True)
    data = prep.run_full_preparation()
    
    print("\n Data Preparation Summary:")
    print(f"   Dataset shape: {data['df'].shape}")
    print(f"   Training set: {data['X_train'].shape}")
    print(f"   Testing set: {data['X_test'].shape}")

