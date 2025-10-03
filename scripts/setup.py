#!/usr/bin/env python3
"""
Setup script for the RAG system
"""
import os
import sys
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.utils.config import Config

def check_environment():
    """Check if environment is properly configured"""
    print("🔍 Checking environment configuration...")
    
    # Check if .env file exists
    if not os.path.exists('.env'):
        print("⚠️  .env file not found. Creating from template...")
        if os.path.exists('.env.example'):
            import shutil
            shutil.copy('.env.example', '.env')
            print("✅ Created .env file from template")
            print("📝 Please edit .env file with your AWS credentials")
        else:
            print("❌ .env.example not found")
            return False
    
    # Validate configuration
    if not Config.validate():
        print("❌ Configuration validation failed")
        return False
    
    print("✅ Environment configuration is valid")
    return True

def create_directories():
    """Create necessary directories"""
    print("📁 Creating directories...")
    Config.create_directories()
    print("✅ Directories created")

def check_dependencies():
    """Check if required packages are installed"""
    print("📦 Checking dependencies...")
    
    required_packages = [
        'streamlit',
        'boto3',
        'pandas',
        'pypdf',
        'python-dotenv'
    ]
    
    missing = []
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"❌ Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies are installed")
    return True

def main():
    """Main setup function"""
    print("🚀 Setting up RAG System...")
    print("=" * 50)
    
    success = True
    
    # Check dependencies
    if not check_dependencies():
        success = False
    
    # Create directories
    create_directories()
    
    # Check environment
    if not check_environment():
        success = False
    
    print("=" * 50)
    
    if success:
        print("✅ Setup completed successfully!")
        print("\n📋 Next steps:")
        print("1. Edit .env file with your AWS credentials")
        print("2. Run: streamlit run 'app copy.py'")
        print("3. Or run: python 'document copy.py' for CLI usage")
    else:
        print("❌ Setup failed. Please fix the issues above.")
        sys.exit(1)

if __name__ == "__main__":
    main()