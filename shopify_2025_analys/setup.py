"""
Setup script for Shopify Stock Analysis Project
Helps set up the project structure and verify dependencies
"""

from pathlib import Path
import sys


def create_directories():
    """Create necessary directories if they don't exist"""
    project_root = Path(__file__).parent
    
    directories = [
        project_root / "data",
        project_root / "results" / "eda",
        project_root / "results" / "modeling",
        project_root / "models",
        project_root / "notebooks"
    ]
    
    print("Creating project directories...")
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {directory.relative_to(project_root)}")
    
    print("\nDirectory structure ready!")


def check_dependencies():
    """Check if required packages are installed"""
    required_packages = [
        'pandas',
        'numpy',
        'matplotlib',
        'seaborn',
        'sklearn',
        'scipy',
        'jupyter'
    ]
    
    print("\nChecking dependencies...")
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'sklearn':
                __import__('sklearn')
            else:
                __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠ Missing packages: {', '.join(missing_packages)}")
        print("Install them with: pip install -r requirements.txt")
        return False
    else:
        print("\n✓ All dependencies installed!")
        return True


def verify_data_file():
    """Check if data file exists"""
    project_root = Path(__file__).parent
    data_file = project_root / "data" / "SHOP_2000-05-20_2025-11-17.csv"
    
    if not data_file.exists():
        # Check root directory
        data_file = project_root / "SHOP_2000-05-20_2025-11-17.csv"
    
    if data_file.exists():
        print(f"\n✓ Data file found: {Path(data_file).name}")
        return True
    else:
        print("\n⚠ Data file not found!")
        print("Please place your CSV file in the 'data' folder or project root.")
        return False


def main():
    """Main setup function"""
    print("="*60)
    print("SHOPIFY STOCK ANALYSIS - PROJECT SETUP")
    print("="*60)
    
    create_directories()
    deps_ok = check_dependencies()
    data_ok = verify_data_file()
    
    print("\n" + "="*60)
    if deps_ok and data_ok:
        print("✓ Setup complete! You can now run: python main.py")
    else:
        print("⚠ Setup incomplete. Please address the issues above.")
    print("="*60)


if __name__ == "__main__":
    main()

