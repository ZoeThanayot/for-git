# AWS Bedrock RAG System for Sugar Factory Operations

A comprehensive Retrieval-Augmented Generation (RAG) system built with AWS Bedrock for answering questions about sugar factory operations. The system supports multilingual queries (Thai/English) and provides detailed answers with source citations.

## Features

- 🌐 **Multilingual Support**: Automatic translation between Thai and English
- 🔍 **Advanced Retrieval**: Hybrid search with Cohere Rerank 3.5 for improved accuracy
- 📊 **Performance Monitoring**: Comprehensive metrics tracking and evaluation
- 🎯 **Quality Assessment**: LLM-based answer evaluation with multiple judges
- 📱 **Web Interface**: User-friendly Streamlit application
- 🔧 **Batch Processing**: Automated testing and evaluation capabilities

## Architecture

```
User Query → Translation → Knowledge Base Retrieval → Reranking → Answer Generation → Quality Evaluation
```

### Components

1. **Streamlit Web App** (`app copy.py`): Interactive web interface
2. **Core RAG Pipeline** (`document copy.py`): Main processing logic
3. **Performance Monitoring** (`rag_performance copy.py`): Metrics and benchmarking
4. **Batch Evaluation** (`eval2 copy.py`): Comprehensive testing suite
5. **PDF Processing** (`workflow_clean.ipynb`): Document preparation workflow

## Setup

### Prerequisites

- Python 3.8+
- AWS Account with Bedrock access
- AWS CLI configured or environment variables set

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd sugar-factory-rag
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
# Copy the example environment file
cp .env.example .env

# Edit .env with your AWS credentials and configuration
```

### Environment Variables

Create a `.env` file with the following variables:

```bash
# AWS Configuration
AWS_ACCESS_KEY_ID=your_access_key_here
AWS_SECRET_ACCESS_KEY=your_secret_key_here
AWS_REGION=us-east-1

# Bedrock Configuration
BEDROCK_KB_ID=your_knowledge_base_id_here

# Optional: Model Configuration
CLAUDE_MODEL_ID=anthropic.claude-3-5-sonnet-20240620-v1:0
LLAMA_MODEL_ID=meta.llama3-8b-instruct-v1:0
```

## Usage

### Web Application

Launch the Streamlit web interface:

```bash
streamlit run "app copy.py"
```

Features:
- Interactive Q&A interface
- Real-time translation
- Source document citations
- Performance metrics
- Downloadable reports

### Command Line Usage

Run individual components:

```bash
# Test single question
python "document copy.py"

# Run performance benchmark
python "rag_performance copy.py"

# Execute comprehensive evaluation
python "eval2 copy.py"
```

### PDF Processing

Use the Jupyter notebook to prepare your documents:

```bash
jupyter notebook "workflow_clean.ipynb"
```

## Configuration Options

### Retrieval Settings

- **max_results**: Number of documents to retrieve (20-100)
- **use_hybrid**: Enable hybrid search with query variations
- **top_n_rerank**: Number of documents after reranking (5-20)
- **merge_chunks**: Combine related document chunks

### Model Selection

- **Claude 3.5 Sonnet**: Best quality, higher cost
- **Claude 3 Haiku**: Faster, lower cost
- **Llama 3**: Alternative option for evaluation

## Performance Metrics

The system tracks comprehensive metrics:

- **Latency**: Response time breakdown by stage
- **Cost**: Token usage and estimated costs
- **Quality**: Multi-judge evaluation scores
- **Throughput**: Questions per second
- **Accuracy**: Source relevance and faithfulness

## Testing

### Sample Test
```bash
python "eval2 copy.py"
# Select option 1 for quick sample test
```

### Full Evaluation
```bash
python "eval2 copy.py"
# Select option 2 for comprehensive test (~60 questions)
```

### Custom Benchmark
```bash
python "rag_performance copy.py"
```

## Data Privacy & Security

- ✅ No hardcoded credentials
- ✅ Environment variable configuration
- ✅ Generic file paths
- ✅ Sanitized example data
- ✅ Secure AWS authentication

## File Structure

```
├── app copy.py                 # Streamlit web application
├── document copy.py            # Core RAG pipeline
├── rag_performance copy.py     # Performance monitoring
├── eval2 copy.py              # Batch evaluation
├── workflow_clean.ipynb       # PDF processing workflow
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── .env.example              # Environment template
└── data/                     # Data directory
    ├── input/                # Input documents
    ├── output/               # Processed outputs
    └── results/              # Evaluation results
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For questions or issues:
1. Check the documentation
2. Review existing issues
3. Create a new issue with detailed information

## Acknowledgments

- AWS Bedrock team for the foundation models
- Cohere for the reranking capabilities
- Streamlit for the web interface framework