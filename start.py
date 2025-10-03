#!/usr/bin/env python3
"""
Simple launcher for the RAG system
"""
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def main():
    print("🤖 RAG System Launcher")
    print("=" * 40)
    print("1. Web Interface (Streamlit)")
    print("2. Command Line Interface")
    print("3. Batch Evaluation")
    print("4. Performance Benchmark")
    print("5. Setup Configuration")
    print("6. Exit")
    print("=" * 40)
    
    while True:
        try:
            choice = input("\nSelect an option (1-6): ").strip()
            
            if choice == "1":
                print("🚀 Starting Streamlit web application...")
                import subprocess
                subprocess.run([
                    sys.executable, "-m", "streamlit", "run", 
                    "src/ui/streamlit_app.py"
                ])
                break
                
            elif choice == "2":
                print("🖥️  Starting CLI mode...")
                from src.core.rag_pipeline import main as cli_main
                cli_main()
                break
                
            elif choice == "3":
                print("🧪 Starting evaluation mode...")
                from src.evaluation.batch_evaluator import main as eval_main
                eval_main()
                break
                
            elif choice == "4":
                print("📊 Starting performance benchmark...")
                from src.evaluation.performance_tracker import main as perf_main
                perf_main()
                break
                
            elif choice == "5":
                print("⚙️  Running setup...")
                from scripts.setup import main as setup_main
                setup_main()
                break
                
            elif choice == "6":
                print("👋 Goodbye!")
                break
                
            else:
                print("❌ Invalid choice. Please select 1-6.")
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    main()