# AWS Bedrock RAG System for Sugar Factory Operations

A comprehensive Retrieval-Augmented Generation (RAG) system built with AWS Bedrock for answering questions about sugar factory operations. The system supports multilingual queries (Thai/English) and provides detailed answers with source citations.

## 🚀 Features

- 🌐 **Multilingual Support**: Automatic translation between Thai and English
- 🔍 **Advanced Retrieval**: Hybrid search with Cohere Rerank 3.5 for improved accuracy
- 📊 **Performance Monitoring**: Comprehensive metrics tracking and evaluation
- 🎯 **Quality Assessment**: LLM-based answer evaluation with multiple judges
- 📱 **Web Interface**: User-friendly Streamlit application
- 🔧 **Batch Processing**: Automated testing and evaluation capabilities

## 📁 Project Structure

```
├── src/                          # Source code
│   ├── core/                     # Core RAG pipeline
│   │   └── rag_pipeline.py       # Main RAG processing logic
│   ├── ui/                       # User interfaces
│   │   └── streamlit_app.py      # Streamlit web application
│   ├── evaluation/               # Performance & evaluation
│   │   ├── performance_tracker.py # Performance monitoring
│   │   └── batch_evaluator.py    # Batch testing suite
│   └── utils/                    # Utilities and configuration
│       └── config.py             # Configuration management
├── notebooks/                    # Jupyter notebooks
│   └── pdf_processing.ipynb      # PDF processing workflow
├── scripts/                      # Setup and utility scripts
│   └── setup.py                  # Automated setup script
├── docs/                         # Documentation
│   ├── README.md                 # Detailed documentation
│   └── DEPLOYMENT.md             # Deployment guide
├── data/                         # Data directories
│   ├── input/                    # Input documents
│   ├── output/                   # Processed outputs
│   └── results/                  # Evaluation results
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment template
└── .gitignore                    # Git ignore rules
```

## 🛠️ Quick Start

### 1. Setup Environment

```bash
# Clone the repository
git clone <repository-url>
cd sugar-factory-rag

# Install dependencies
pip install -r requirements.txt

# Run setup script
python scripts/setup.py
```

### 2. Configure Environment Variables

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your AWS credentials
nano .env
```

Required environment variables:
```bash
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_REGION=us-east-1
BEDROCK_KB_ID=your_knowledge_base_id_here
```

### 3. Run the Application

#### Option 1: Simple Launcher (Recommended)
```bash
python start.py
# Follow the interactive menu
```

#### Option 2: Direct Commands
```bash
# Web interface
streamlit run src/ui/streamlit_app.py

# Command line usage
python src/core/rag_pipeline.py

# Performance testing
python src/evaluation/performance_tracker.py

# Batch evaluation
python src/evaluation/batch_evaluator.py
```

#### Option 3: Using Run Script
```bash
python run.py web      # Web interface
python run.py cli      # Command line
python run.py eval     # Evaluation
python run.py perf     # Performance
python run.py setup    # Setup
```

## 🔧 Configuration

The system uses a centralized configuration in `src/utils/config.py`. Key settings include:

- **AWS Configuration**: Region, credentials, model ARNs
- **RAG Settings**: Retrieval parameters, reranking options
- **Performance Settings**: Timeouts, retries, caching
- **Model Selection**: Available Claude and Llama models

## 📊 Performance Metrics

The system tracks comprehensive metrics:

- **Latency**: Response time breakdown by stage
- **Cost**: Token usage and estimated costs
- **Quality**: Multi-judge evaluation scores
- **Throughput**: Questions per second
- **Accuracy**: Source relevance and faithfulness

## 🧪 Testing

### Quick Sample Test
```bash
python src/evaluation/batch_evaluator.py
# Select option 1 for sample test
```

### Full Evaluation Suite
```bash
python src/evaluation/batch_evaluator.py
# Select option 2 for comprehensive test
```

### Performance Benchmark
```bash
python src/evaluation/performance_tracker.py
```

## 📚 Documentation

- **[Detailed Documentation](docs/README.md)**: Complete feature documentation
- **[Deployment Guide](docs/DEPLOYMENT.md)**: Production deployment instructions
- **[PDF Processing](notebooks/pdf_processing.ipynb)**: Document preparation workflow

## 🔒 Security & Privacy

- ✅ No hardcoded credentials
- ✅ Environment variable configuration
- ✅ Generic file paths
- ✅ Sanitized example data
- ✅ Secure AWS authentication

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🆘 Support

For questions or issues:
1. Check the [documentation](docs/)
2. Review existing issues
3. Create a new issue with detailed information

## 🙏 Acknowledgments

- AWS Bedrock team for the foundation models
- Cohere for the reranking capabilities
- Streamlit for the web interface framework