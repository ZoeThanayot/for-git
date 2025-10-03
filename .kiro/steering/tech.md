# Technology Stack

## Core Technologies
- **Python 3.x**: Primary programming language
- **AWS Bedrock**: Foundation models (Claude 3.5 Sonnet, Claude 3 Haiku, Llama 3)
- **AWS Bedrock Knowledge Base**: Document retrieval and search
- **Streamlit**: Web application framework
- **Boto3**: AWS SDK for Python
- **Cohere Rerank 3.5**: Advanced result reranking

## Key Libraries
- `streamlit>=1.28.0` - Web interface
- `boto3>=1.34.0` - AWS integration
- `pandas>=2.0.0` - Data manipulation
- `python-dotenv>=1.0.0` - Environment management
- `pypdf>=3.0.0` - PDF processing
- `matplotlib>=3.7.0` - Visualization
- `seaborn>=0.12.0` - Statistical plotting

## Environment Configuration
- Uses `.env` files for configuration (copy from `.env.example`)
- AWS credentials via environment variables or AWS CLI
- Configuration centralized in `src/utils/config.py`

## Common Commands

### Setup and Installation
```bash
pip install -r requirements.txt
python scripts/setup.py
cp .env.example .env  # Then edit with your credentials
```

### Running the Application
```bash
# Interactive launcher (recommended)
python start.py

# Direct commands
python run.py web      # Streamlit web interface
python run.py cli      # Command line interface
python run.py eval     # Batch evaluation
python run.py perf     # Performance benchmark
python run.py setup    # Configuration setup

# Direct Streamlit
streamlit run src/ui/streamlit_app.py
```

### Development and Testing
```bash
# Jupyter notebooks
jupyter notebook notebooks/

# Performance testing
python src/evaluation/performance_tracker.py

# Batch evaluation
python src/evaluation/batch_evaluator.py
```

## Build System
- No complex build system required
- Standard Python package structure
- Dependencies managed via `requirements.txt`
- Setup automation via `scripts/setup.py`