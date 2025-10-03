#!/usr/bin/env python3
"""
Main entry point for the RAG system
"""
import sys
import os
import argparse

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def run_streamlit():
    """Run the Streamlit web application"""
    import subprocess
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", 
        "src/ui/streamlit_app.py",
        "--server.address", "localhost",
        "--server.port", "8501"
    ])

def run_cli():
    """Run the CLI version"""
    from src.core.rag_pipeline import main
    main()

def run_evaluation():
    """Run batch evaluation"""
    from src.evaluation.batch_evaluator import main
    main()

def run_performance():
    """Run performance benchmark"""
    from src.evaluation.performance_tracker import main
    main()

def run_setup():
    """Run setup script"""
    from scripts.setup import main
    main()

def main():
    parser = argparse.ArgumentParser(description="RAG System Runner")
    parser.add_argument(
        "mode", 
        choices=["web", "cli", "eval", "perf", "setup"],
        help="Mode to run: web (Streamlit), cli (command line), eval (evaluation), perf (performance), setup (configuration)"
    )
    
    args = parser.parse_args()
    
    if args.mode == "web":
        print("🚀 Starting Streamlit web application...")
        run_streamlit()
    elif args.mode == "cli":
        print("🖥️  Starting CLI mode...")
        run_cli()
    elif args.mode == "eval":
        print("🧪 Starting evaluation mode...")
        run_evaluation()
    elif args.mode == "perf":
        print("📊 Starting performance benchmark...")
        run_performance()
    elif args.mode == "setup":
        print("⚙️  Running setup...")
        run_setup()

if __name__ == "__main__":
    main()