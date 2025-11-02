"""
Main Pipeline - UTS Machine Learning
=====================================
Polynomial Regression untuk Prediksi Harga Properti

"""

import warnings
warnings.filterwarnings("ignore")

import sys
from pathlib import Path
import time

# Import semua module
from data_preparation import DataPreparation
from eda_analysis import EDAAnalysis
from model_training import ModelTraining
from model_evaluation import ModelEvaluation
from regularization_analysis import RegularizationAnalysis
from final_prediction import FinalPrediction

def print_header(title):
    """Print formatted header."""
    print(f"\n\n{'#'*70}")
    print(f"# {title.center(66)} #")
    print(f"{'#'*70}\n")

def print_section(title):
    """Print formatted section."""
    print(f"\n{'='*70}")
    print(f" {title}")
    print(f"{'='*70}")

def main():
    """
    Main pipeline untuk menjalankan seluruh proses machine learning.
    
    Pipeline:
    1. Data Preparation
    2. Exploratory Data Analysis (EDA)
    3. Model Training
    4. Model Evaluation
    5. Regularization Analysis
    6. Final Prediction
    """
    
    start_time = time.time()
    
    print_header("UTS MACHINE LEARNING - POLYNOMIAL REGRESSION")
    print("Prediksi Harga Properti dengan Polynomial Regression")
    print("Menggunakan Linear Regression, Ridge, dan Lasso")
    print(f"\nStarting pipeline at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # ========================================================================
    # SECTION 1: DATA PREPARATION
    # ========================================================================
    print_header("SECTION 1: DATA PREPARATION")
    
    print("Initializing data preparation...")
    prep = DataPreparation(
        csv_path="dataset_properti.csv",
        generate_new=True  # Set False jika ingin load dari CSV existing
    )
    
    # Run full preparation pipeline
    data = prep.run_full_preparation()
    
    print("\n✓ Data Preparation Completed")
    print(f"  - Dataset shape: {data['df'].shape}")
    print(f"  - Training samples: {len(data['X_train'])}")
    print(f"  - Testing samples: {len(data['X_test'])}")
    
    # ========================================================================
    # SECTION 2: EXPLORATORY DATA ANALYSIS
    # ========================================================================
    print_header("SECTION 2: EXPLORATORY DATA ANALYSIS")
    
    print("Initializing EDA...")
    eda = EDAAnalysis(data['df'], output_dir="plots")
    
    # Run full EDA pipeline
    eda_results = eda.run_full_eda()
    
    print("\n✓ EDA Completed")
    print(f"  - Visualizations created: 4")
    print(f"  - Outliers detected: {len(eda_results['outliers'])}")
    
    # ========================================================================
    # SECTION 3: MODEL TRAINING
    # ========================================================================
    print_header("SECTION 3: MODEL TRAINING")
    
    print("Initializing model training...")
    trainer = ModelTraining(
        data['X_train'],
        data['X_test'],
        data['y_train'],
        data['y_test'],
        data['scaler']
    )
    
    # Show polynomial features
    trainer.show_polynomial_features(max_degree=5)
    
    # Train all models
    trainer.train_all_models(
        degrees=[1, 2, 3, 4, 5],
        ridge_alphas=[0.1, 1, 10],
        lasso_alphas=[0.1, 1, 10]
    )
    
    # Get results
    results_df = trainer.get_results_dataframe()
    
    # Display top models
    top_models = trainer.display_top_models(n=10)
    
    # Save results and models
    trainer.save_results()
    trainer.save_all_models()
    
    print("\n✓ Model Training Completed")
    print(f"  - Total models trained: {len(trainer.models)}")
    print(f"  - Best Test R²: {results_df['Test_R2'].max():.4f}")
    
    # ========================================================================
    # SECTION 4: MODEL EVALUATION
    # ========================================================================
    print_header("SECTION 4: MODEL EVALUATION")
    
    print("Initializing model evaluation...")
    
    # Prepare full dataset for learning curves
    X_full = data['df'].drop("harga_juta", axis=1).values
    y_full = data['df']["harga_juta"].values
    
    evaluator = ModelEvaluation(
        data['X_train'],
        data['X_test'],
        data['y_train'],
        data['y_test'],
        X_full,
        y_full,
        trainer.models,
        results_df,
        output_dir="plots"
    )
    
    # Run full evaluation
    evaluator.run_full_evaluation()
    
    print("\n✓ Model Evaluation Completed")
    print(f"  - Evaluation visualizations created: 4")
    
    # ========================================================================
    # SECTION 5: REGULARIZATION ANALYSIS
    # ========================================================================
    print_header("SECTION 5: REGULARIZATION ANALYSIS")
    
    print("Initializing regularization analysis...")
    
    # Get best degree from results
    best_row = results_df.sort_values('Test_R2', ascending=False).iloc[0]
    best_degree = int(best_row['Degree'])
    
    feature_names = ['luas_tanah', 'luas_bangunan', 'kamar_tidur', 
                    'umur_bangunan', 'jarak_pusat']
    
    reg_analyzer = RegularizationAnalysis(
        data['X_train'],
        data['X_test'],
        data['y_train'],
        data['y_test'],
        best_degree,
        feature_names,
        output_dir="plots"
    )
    
    # Run full analysis
    reg_results = reg_analyzer.run_full_analysis()
    
    print("\n✓ Regularization Analysis Completed")
    print(f"  - Best degree used: {best_degree}")
    print(f"  - Alpha sweep completed")
    print(f"  - Feature importance analyzed")
    
    # ========================================================================
    # SECTION 6: FINAL PREDICTION
    # ========================================================================
    print_header("SECTION 6: FINAL PREDICTION & MODEL SELECTION")
    
    print("Initializing final prediction...")
    
    final_predictor = FinalPrediction(
        X_full,
        y_full,
        results_df,
        output_dir="plots"
    )
    
    # Run full pipeline
    final_results = final_predictor.run_full_pipeline()
    
    print("\n✓ Final Prediction Completed")
    print(f"  - Best model selected via 5-Fold CV")
    print(f"  - Final model trained and saved")
    print(f"  - New samples predicted with 95% CI")
    
    # ========================================================================
    # SUMMARY
    # ========================================================================
    print_header("PIPELINE COMPLETED SUCCESSFULLY")
    
    elapsed_time = time.time() - start_time
    
    print("📊 SUMMARY OF RESULTS")
    print("=" * 70)
    
    print("\n1. DATA PREPARATION:")
    print(f"   ✓ Dataset: {data['df'].shape[0]} samples, {data['df'].shape[1]} columns")
    print(f"   ✓ Train/Test split: {len(data['X_train'])}/{len(data['X_test'])}")
    
    print("\n2. EXPLORATORY DATA ANALYSIS:")
    print(f"   ✓ Visualizations: 4 plots created")
    print(f"   ✓ Outliers detected: {len(eda_results['outliers'])}")
    
    print("\n3. MODEL TRAINING:")
    print(f"   ✓ Models trained: {len(trainer.models)}")
    print(f"   ✓ Best Test R²: {results_df['Test_R2'].max():.4f}")
    print(f"   ✓ Best Model: {best_row['Model']} (Degree {best_row['Degree']})")
    
    print("\n4. MODEL EVALUATION:")
    print(f"   ✓ Learning curves: 5 degrees analyzed")
    print(f"   ✓ Predicted vs Actual: Visualized")
    print(f"   ✓ R² comparison: Completed")
    
    print("\n5. REGULARIZATION ANALYSIS:")
    print(f"   ✓ Ridge best α: {reg_results['alpha_results']['best_ridge_alpha']}")
    print(f"   ✓ Lasso best α: {reg_results['alpha_results']['best_lasso_alpha']}")
    print(f"   ✓ Feature importance: Analyzed")
    
    print("\n6. FINAL PREDICTION:")
    print(f"   ✓ CV R² (mean): {final_predictor.best_config['CV_R2_mean']:.4f}")
    print(f"   ✓ Final model: {final_predictor.best_config['Model']} (Degree {final_predictor.best_config['Degree']})")
    print(f"   ✓ New predictions: 5 samples with 95% CI")
    
    print("\n" + "=" * 70)
    print(f"\n OUTPUT FILES:")
    print(f"   - Plots: plots/ directory ({14} visualizations)")
    print(f"   - Models: models/ directory ({len(trainer.models)} models)")
    print(f"   - Artifacts: artifacts/ directory (scaler, final model, results)")
    
    print(f"\n  Total execution time: {elapsed_time:.2f} seconds")
    print(f"   Finished at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("\n" + "=" * 70)
    print(" ALL TASKS COMPLETED SUCCESSFULLY!")
    print("=" * 70 + "\n")
    
    return {
        'data': data,
        'eda_results': eda_results,
        'training_results': results_df,
        'evaluation': evaluator,
        'regularization': reg_results,
        'final_prediction': final_results
    }


if __name__ == "__main__":
    try:
        results = main()
        print("\n Pipeline executed successfully!")
        print(" Check the plots/ directory for all visualizations")
        print(" Check the artifacts/ directory for saved models and results")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

