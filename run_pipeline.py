"""
Quick Start Script - Run the full pipeline with one command
Usage: python run_pipeline.py
"""

import subprocess
import sys

def main():
    print("\n" + "="*80)
    print("CREDIT RISK ASSESSMENT PROJECT - EXECUTION")
    print("="*80 + "\n")
    
    # Step 1: Install dependencies
    # print("[1/3] Installing dependencies...")
    # subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"])
    # print("✓ Dependencies installed\n")
    
    # Step 2: Run training pipeline
    print("[2/3] Running training pipeline...")
    subprocess.check_call([sys.executable, "train.py"])
    print("\n✓ Training complete\n")
    
    # Step 3: Summary
    print("[3/3] Pipeline execution summary:")
    print("✓ Data processed and features engineered")
    print("✓ 5 models trained (LR, RF, XGB, GB, Ensemble)")
    print("✓ Models evaluated on test set")
    print("✓ SHAP explainability analysis complete")
    print("✓ Visualizations and metrics saved\n")
    
    print("="*80)
    print("OUTPUT FILES:")
    print("="*80)
    print("• models/model_comparison.csv - Performance metrics")
    print("• models/feature_importance.csv - Feature rankings")
    print("• models/shap_feature_importance.csv - SHAP-based importance")
    print("• models/feature_importance.png - Bar plot")
    print("• models/shap_summary_bar.png - SHAP bar plot")
    print("• models/shap_summary_beeswarm.png - SHAP beeswarm plot")
    print("="*80 + "\n")

if __name__ == '__main__':
    main()
