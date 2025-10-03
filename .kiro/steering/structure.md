# Project Structure and Organization

## Directory Layout
```
├── src/                          # Main source code
│   ├── core/                     # Core RAG pipeline logic
│   ├── ui/                       # User interface components
│   ├── evaluation/               # Performance & quality evaluation
│   └── utils/                    # Shared utilities and configuration
├── notebooks/                    # Jupyter notebooks for analysis
├── scripts/                      # Setup and utility scripts
├── docs/                         # Project documentation
├── data/                         # Data storage (input/output/results)
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment template
└── Entry points: run.py, start.py
```

## Code Organization Patterns

### Module Structure
- Each package has `__init__.py` for proper Python packaging
- Core logic separated from UI and evaluation components
- Centralized configuration in `src/utils/config.py`
- Clear separation of concerns between modules

### Entry Points
- `start.py`: Interactive launcher with menu system
- `run.py`: Command-line interface with arguments
- Direct module execution supported for all components

### Data Flow
- `data/input/`: Raw documents and source materials
- `data/output/`: Processed outputs and generated content
- `data/results/`: Evaluation results and performance metrics

## Naming Conventions
- Snake_case for Python files and functions
- Descriptive module names reflecting functionality
- Clear separation between core logic, UI, and evaluation
- Configuration and utilities in dedicated `utils` package

## Architecture Principles
- **Modular Design**: Each component has a specific responsibility
- **Configuration-Driven**: Centralized settings in `config.py`
- **Multiple Interfaces**: Web UI, CLI, and programmatic access
- **Evaluation-First**: Built-in performance and quality monitoring
- **AWS-Native**: Designed specifically for AWS Bedrock integration

## File Responsibilities
- `rag_pipeline.py`: Core RAG processing and AWS Bedrock integration
- `streamlit_app.py`: Web interface and user interaction
- `batch_evaluator.py`: Automated testing and quality assessment
- `performance_tracker.py`: Performance monitoring and metrics
- `config.py`: Centralized configuration and environment management