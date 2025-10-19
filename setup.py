"""
Quick setup script for the RAG system.
This script helps users set up their environment and get started quickly.
"""

import os
import sys
import subprocess
from pathlib import Path


def check_python_version():
    """Check if Python version is compatible."""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        print(f"   Current version: {sys.version}")
        return False
    print(f"✅ Python version: {sys.version}")
    return True


def check_env_file():
    """Check if .env file exists and guide user to create it."""
    env_file = Path('.env')
    env_example = Path('.env.example')
    
    if env_file.exists():
        print("✅ .env file found")
        return True
    
    if env_example.exists():
        print("⚠️  .env file not found")
        print("   Please copy .env.example to .env and configure your settings:")
        print("   1. Copy .env.example to .env")
        print("   2. Add your OpenAI API key")
        print("   3. Adjust other settings as needed")
        return False
    else:
        print("❌ .env.example file not found")
        return False


def install_dependencies():
    """Install required dependencies."""
    print("\n📦 Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False


def create_directories():
    """Ensure all required directories exist."""
    directories = ['data', 'vector_store', 'logs']
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Directory created/verified: {directory}")


def run_tests():
    """Run basic tests to verify installation."""
    print("\n🧪 Running basic tests...")
    try:
        # Test imports
        sys.path.append('src')
        
        from utils import config
        from ingestion import DocumentProcessor
        from rag_pipeline import RAGPipeline
        
        print("✅ All imports successful")
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False


def main():
    """Main setup function."""
    print("🚀 RAG System Setup")
    print("=" * 40)
    
    # Check Python version
    if not check_python_version():
        return
    
    # Create directories
    print("\n📁 Setting up directories...")
    create_directories()
    
    # Check environment file
    print("\n🔧 Checking configuration...")
    env_ready = check_env_file()
    
    # Install dependencies
    if input("\nInstall dependencies? (y/n): ").lower().startswith('y'):
        if not install_dependencies():
            return
    
    # Run tests
    if input("\nRun basic tests? (y/n): ").lower().startswith('y'):
        if not run_tests():
            print("⚠️  Some tests failed. Please check your configuration.")
    
    print("\n🎉 Setup completed!")
    
    if env_ready:
        print("\n📋 Next steps:")
        print("1. Run the demo notebook: jupyter notebook notebooks/rag_demo.ipynb")
        print("2. Try the CLI: python src/cli.py interactive")
        print("3. Add your documents to the data/ directory")
        print("4. Ingest documents: python src/cli.py ingest data/")
    else:
        print("\n⚠️  Important: Configure your .env file before using the system")
        print("   See README.md for detailed setup instructions")


if __name__ == "__main__":
    main()