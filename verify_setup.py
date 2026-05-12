#!/usr/bin/env python3
"""
Project Structure Verification
Validates that all required files are present and imports work
"""

import os
import sys
from pathlib import Path

def verify_project_structure():
    """Check all required files exist"""
    
    base_dir = Path(__file__).parent
    required_files = {
        # Source code
        'src/data_preprocessing.py': 'Data preprocessing module',
        'src/model_training.py': 'Model training module',
        'src/explainability.py': 'SHAP explainability module',
        
        # Data
        'data/german_credit.data': 'German Credit dataset',
        'data/german_credit.doc': 'Dataset documentation',
        
        # Main scripts
        'train.py': 'Training pipeline',
        'run_pipeline.py': 'Convenience runner',
        
        # Configuration
        'requirements.txt': 'Python dependencies',
        
        # Documentation
        'README.md': 'Quick start guide',
        'PROJECT_JUSTIFICATION.md': 'Technical justification',
        'EXECUTION_GUIDE.md': 'Execution instructions',
        'PROJECT_SUMMARY.md': 'Project summary',
    }
    
    print("\n" + "="*70)
    print("PROJECT STRUCTURE VERIFICATION")
    print("="*70 + "\n")
    
    missing_files = []
    
    for file_path, description in required_files.items():
        full_path = base_dir / file_path
        exists = full_path.exists()
        status = "✓" if exists else "✗"
        size_info = f"({full_path.stat().st_size:,} bytes)" if exists else ""
        
        print(f"{status} {file_path:40} {description:30} {size_info}")
        
        if not exists:
            missing_files.append(file_path)
    
    print("\n" + "="*70)
    
    if missing_files:
        print(f"❌ MISSING {len(missing_files)} FILE(S):")
        for f in missing_files:
            print(f"   • {f}")
        return False
    else:
        print("✓ ALL FILES PRESENT AND ACCOUNTED FOR")
        print("="*70 + "\n")
        return True

def verify_imports():
    """Test that Python modules can be imported"""
    
    print("\nVERIFYING PYTHON IMPORTS")
    print("="*70 + "\n")
    
    sys.path.insert(0, str(Path(__file__).parent))
    
    required_imports = [
        ('numpy', 'NumPy'),
        ('pandas', 'Pandas'),
        ('sklearn', 'Scikit-learn'),
    ]
    
    success = True
    for module_name, description in required_imports:
        try:
            __import__(module_name)
            print(f"✓ {module_name:20} ({description})")
        except ImportError:
            print(f"✗ {module_name:20} ({description}) - NOT INSTALLED")
            print(f"  → Run: pip install -r requirements.txt")
            success = False
    
    # Test custom modules
    print("\nCUSTOM MODULES:")
    try:
        from src.data_preprocessing import DataPreprocessor
        print(f"✓ src.data_preprocessing.DataPreprocessor")
    except ImportError as e:
        print(f"✗ src.data_preprocessing - {e}")
        success = False
    
    try:
        from src.model_training import ModelTrainer
        print(f"✓ src.model_training.ModelTrainer")
    except ImportError as e:
        print(f"✗ src.model_training - {e}")
        success = False
    
    try:
        from src.explainability import ModelExplainability
        print(f"✓ src.explainability.ModelExplainability")
    except ImportError as e:
        print(f"✗ src.explainability - {e}")
        success = False
    
    return success

def print_quick_start():
    """Print quick start instructions"""
    
    print("\n" + "="*70)
    print("QUICK START")
    print("="*70 + "\n")
    
    print("Option 1: Automatic (install + run)")
    print("  $ python run_pipeline.py\n")
    
    print("Option 2: Manual")
    print("  $ pip install -r requirements.txt")
    print("  $ python train.py\n")
    
    print("To view results:")
    print("  $ ls -lh models/")
    print("  $ cat models/model_comparison.csv")
    print("  $ open models/feature_importance.png  # macOS/Linux")
    print()

def main():
    """Main verification"""
    
    print("\n🔍 VERIFYING CREDIT RISK PROJECT SETUP")
    
    # Check files
    files_ok = verify_project_structure()
    
    # Check imports (optional - may not have pip packages yet)
    print("\n" + "="*70)
    print("NOTE: Skipping import verification (may need pip install first)")
    print("="*70)
    
    # Print instructions
    print_quick_start()
    
    # Summary
    print("="*70)
    if files_ok:
        print("✓ PROJECT STRUCTURE VERIFIED - READY TO RUN")
        print("\nNext: python run_pipeline.py")
    else:
        print("✗ MISSING FILES - CANNOT PROCEED")
        print("\nSee above for details")
    print("="*70 + "\n")
    
    return 0 if files_ok else 1

if __name__ == '__main__':
    sys.exit(main())
