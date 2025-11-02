"""
Model Training Module
=====================
Module ini bertanggung jawab untuk:
1. Polynomial feature engineering (degree 1-5)
2. Training model Linear, Ridge, dan Lasso
3. Menyimpan semua model dan metrik evaluasi

"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import pickle
import math

class ModelTraining:
    """Class untuk training berbagai model polynomial regression."""
    
    def __init__(self, X_train, X_test, y_train, y_test, scaler):
        """
        Inisialisasi Model Training.
        
        Parameters:
        -----------
        X_train, X_test : np.ndarray
            Training dan testing features
        y_train, y_test : np.ndarray
            Training dan testing targets
        scaler : StandardScaler
            Fitted scaler dari data preparation
        """
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.scaler = scaler
        
        self.models = {}
        self.results = []
        
        # Buat folder untuk menyimpan models
        Path("models").mkdir(exist_ok=True)
        
        print(f"\n{'='*60}")
        print("MODEL TRAINING INITIALIZED")
        print(f"{'='*60}")
        print(f"Training samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        print(f"Number of features: {X_train.shape[1]}")
    
    def create_pipeline(self, model, degree):
        """
        Buat pipeline dengan StandardScaler, PolynomialFeatures, dan model.
        
        Parameters:
        -----------
        model : sklearn model
            Model yang akan digunakan (LinearRegression, Ridge, atau Lasso)
        degree : int
            Derajat polynomial
            
        Returns:
        --------
        Pipeline
            Sklearn pipeline
        """
        from sklearn.preprocessing import StandardScaler
        
        return Pipeline([
            ('scaler', StandardScaler()),
            ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
            ('model', model)
        ])
    
    def calculate_metrics(self, y_true, y_pred):
        """
        Hitung berbagai metrik evaluasi.
        
        Parameters:
        -----------
        y_true : np.ndarray
            Nilai aktual
        y_pred : np.ndarray
            Nilai prediksi
            
        Returns:
        --------
        dict
            Dictionary berisi metrik evaluasi
        """
        mse = mean_squared_error(y_true, y_pred)
        rmse = math.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # MAPE dengan handling untuk nilai nol
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100
        
        return {
            'R2': r2,
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'MAPE': mape
        }
    
    def show_polynomial_features(self, max_degree=5):
        """
        Tampilkan jumlah fitur untuk setiap derajat polynomial.
        
        Parameters:
        -----------
        max_degree : int
            Derajat polynomial maksimum
        """
        print(f"\n{'='*60}")
        print("POLYNOMIAL FEATURE ENGINEERING")
        print(f"{'='*60}\n")
        
        print(f"{'Degree':<10} {'Number of Features':<20}")
        print("-" * 30)
        
        for degree in range(1, max_degree + 1):
            poly = PolynomialFeatures(degree=degree, include_bias=False)
            X_poly = poly.fit_transform(self.scaler.transform(self.X_train[:1]))
            n_features = X_poly.shape[1]
            
            print(f"{degree:<10} {n_features:<20}")
        
        print()
    
    def train_all_models(self, degrees=[1, 2, 3, 4, 5], 
                        ridge_alphas=[0.1, 1, 10],
                        lasso_alphas=[0.1, 1, 10]):
        """
        Train semua kombinasi model (Linear, Ridge, Lasso) dengan berbagai degree.
        
        Parameters:
        -----------
        degrees : list
            List derajat polynomial yang akan dicoba
        ridge_alphas : list
            List nilai alpha untuk Ridge regression
        lasso_alphas : list
            List nilai alpha untuk Lasso regression
        """
        print(f"\n{'='*60}")
        print("TRAINING ALL MODELS")
        print(f"{'='*60}\n")
        
        total_models = len(degrees) * (1 + len(ridge_alphas) + len(lasso_alphas))
        current = 0
        
        for degree in degrees:
            print(f"\n→ Training models with degree = {degree}")
            print("-" * 60)
            
            # 1. Linear Regression
            current += 1
            print(f"[{current}/{total_models}] Training Linear Regression...")
            
            pipeline = self.create_pipeline(LinearRegression(), degree)
            pipeline.fit(self.X_train, self.y_train)
            
            # Prediksi
            y_train_pred = pipeline.predict(self.X_train)
            y_test_pred = pipeline.predict(self.X_test)
            
            # Hitung metrik
            train_metrics = self.calculate_metrics(self.y_train, y_train_pred)
            test_metrics = self.calculate_metrics(self.y_test, y_test_pred)
            
            # Simpan hasil
            result = {
                'Degree': degree,
                'Model': 'Linear',
                'Alpha': 'N/A',
                **{f'Train_{k}': v for k, v in train_metrics.items()},
                **{f'Test_{k}': v for k, v in test_metrics.items()}
            }
            self.results.append(result)
            self.models[f'Linear_deg{degree}'] = pipeline
            
            print(f"    Train R²: {train_metrics['R2']:.4f} | Test R²: {test_metrics['R2']:.4f}")
            
            # 2. Ridge Regression
            for alpha in ridge_alphas:
                current += 1
                print(f"[{current}/{total_models}] Training Ridge (α={alpha})...")
                
                pipeline = self.create_pipeline(Ridge(alpha=alpha, random_state=42), degree)
                pipeline.fit(self.X_train, self.y_train)
                
                y_train_pred = pipeline.predict(self.X_train)
                y_test_pred = pipeline.predict(self.X_test)
                
                train_metrics = self.calculate_metrics(self.y_train, y_train_pred)
                test_metrics = self.calculate_metrics(self.y_test, y_test_pred)
                
                result = {
                    'Degree': degree,
                    'Model': 'Ridge',
                    'Alpha': alpha,
                    **{f'Train_{k}': v for k, v in train_metrics.items()},
                    **{f'Test_{k}': v for k, v in test_metrics.items()}
                }
                self.results.append(result)
                self.models[f'Ridge_alpha{alpha}_deg{degree}'] = pipeline
                
                print(f"    Train R²: {train_metrics['R2']:.4f} | Test R²: {test_metrics['R2']:.4f}")
            
            # 3. Lasso Regression
            for alpha in lasso_alphas:
                current += 1
                print(f"[{current}/{total_models}] Training Lasso (α={alpha})...")
                
                pipeline = self.create_pipeline(
                    Lasso(alpha=alpha, random_state=42, max_iter=12000), 
                    degree
                )
                pipeline.fit(self.X_train, self.y_train)
                
                y_train_pred = pipeline.predict(self.X_train)
                y_test_pred = pipeline.predict(self.X_test)
                
                train_metrics = self.calculate_metrics(self.y_train, y_train_pred)
                test_metrics = self.calculate_metrics(self.y_test, y_test_pred)
                
                result = {
                    'Degree': degree,
                    'Model': 'Lasso',
                    'Alpha': alpha,
                    **{f'Train_{k}': v for k, v in train_metrics.items()},
                    **{f'Test_{k}': v for k, v in test_metrics.items()}
                }
                self.results.append(result)
                self.models[f'Lasso_alpha{alpha}_deg{degree}'] = pipeline
                
                print(f"    Train R²: {train_metrics['R2']:.4f} | Test R²: {test_metrics['R2']:.4f}")
        
        print(f"\n{'='*60}")
        print(f"✓ Training completed: {total_models} models trained")
        print(f"{'='*60}")
    
    def get_results_dataframe(self):
        """
        Konversi hasil training ke DataFrame.
        
        Returns:
        --------
        pd.DataFrame
            DataFrame berisi semua hasil evaluasi
        """
        df_results = pd.DataFrame(self.results)
        df_results = df_results.sort_values(['Degree', 'Model', 'Alpha'])
        return df_results
    
    def save_results(self, filename='artifacts/training_results.csv'):
        """
        Simpan hasil training ke CSV.
        
        Parameters:
        -----------
        filename : str
            Path file untuk menyimpan hasil
        """
        df_results = self.get_results_dataframe()
        df_results.to_csv(filename, index=False)
        print(f"\n✓ Training results saved to: {filename}")
        return df_results
    
    def save_all_models(self):
        """
        Simpan semua trained models ke folder models/.
        """
        print(f"\n{'='*60}")
        print("SAVING ALL MODELS")
        print(f"{'='*60}")

        for name, model in self.models.items():
            filepath = f"models/{name}.pkl"
            with open(filepath, 'wb') as f:
                pickle.dump(model, f)
            print(f"✓ Saved: {filepath}")

        print(f"\n✓ Total models saved: {len(self.models)}")
    
    def display_top_models(self, n=10):
        """
        Tampilkan top N model berdasarkan Test R².
        
        Parameters:
        -----------
        n : int
            Jumlah model teratas yang akan ditampilkan
        """
        df_results = self.get_results_dataframe()
        top_models = df_results.nlargest(n, 'Test_R2')
        
        print(f"\n{'='*60}")
        print(f"TOP {n} MODELS (by Test R²)")
        print(f"{'='*60}\n")
        
        print(top_models[['Degree', 'Model', 'Alpha', 'Train_R2', 'Test_R2', 
                         'Train_RMSE', 'Test_RMSE']].to_string(index=False))
        
        return top_models


if __name__ == "__main__":
    # Contoh penggunaan
    from data_preparation import DataPreparation
    
    # Prepare data
    prep = DataPreparation(generate_new=False)
    data = prep.run_full_preparation()
    
    # Train models
    trainer = ModelTraining(
        data['X_train'], 
        data['X_test'],
        data['y_train'],
        data['y_test'],
        data['scaler']
    )
    
    # Show polynomial features
    trainer.show_polynomial_features()
    
    # Train all models
    trainer.train_all_models()
    
    # Display top models
    trainer.display_top_models(10)
    
    # Save results and models
    trainer.save_results()
    trainer.save_all_models()

