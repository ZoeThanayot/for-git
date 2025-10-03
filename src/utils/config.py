"""
Configuration settings for the RAG system
"""
import os
from typing import Dict, List

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

class Config:
    """Configuration class for RAG system"""
    
    # AWS Configuration
    AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
    AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
    
    # Bedrock Configuration
    BEDROCK_KB_ID = os.getenv("BEDROCK_KB_ID", "YOUR_KB_ID_HERE")
    
    # Model ARNs
    @property
    def CLAUDE_MODEL_ARN(self) -> str:
        model_id = os.getenv("CLAUDE_MODEL_ID", "anthropic.claude-3-5-sonnet-20240620-v1:0")
        return f"arn:aws:bedrock:{self.AWS_REGION}::foundation-model/{model_id}"
    
    @property
    def LLAMA_MODEL_ARN(self) -> str:
        model_id = os.getenv("LLAMA_MODEL_ID", "meta.llama3-8b-instruct-v1:0")
        return f"arn:aws:bedrock:{self.AWS_REGION}::foundation-model/{model_id}"
    
    # Available models for selection
    AVAILABLE_MODELS = [
        "anthropic.claude-3-5-sonnet-20240620-v1:0",
        "anthropic.claude-3-sonnet-20240229-v1:0",
        "anthropic.claude-3-haiku-20240307-v1:0"
    ]
    
    # Default RAG settings
    DEFAULT_MAX_RESULTS = 50
    DEFAULT_TOP_N_RERANK = 10
    DEFAULT_USE_HYBRID = True
    DEFAULT_USE_RERANK = True
    DEFAULT_MERGE_CHUNKS = True
    DEFAULT_AUTO_TRANSLATE = True
    
    # Performance settings
    MAX_RETRIES = 3
    TIMEOUT_SECONDS = 30
    
    # Logging
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    
    # File paths
    DATA_DIR = "data"
    INPUT_DIR = os.path.join(DATA_DIR, "input")
    OUTPUT_DIR = os.path.join(DATA_DIR, "output")
    RESULTS_DIR = os.path.join(DATA_DIR, "results")
    
    # Streamlit settings
    STREAMLIT_PORT = int(os.getenv("STREAMLIT_SERVER_PORT", "8501"))
    STREAMLIT_HOST = os.getenv("STREAMLIT_SERVER_ADDRESS", "localhost")
    
    @classmethod
    def validate(cls) -> bool:
        """Validate required configuration"""
        required_vars = [
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "BEDROCK_KB_ID"
        ]
        
        missing = []
        for var in required_vars:
            if not getattr(cls, var, None) or getattr(cls, var) == "YOUR_KB_ID_HERE":
                missing.append(var)
        
        if missing:
            print(f"❌ Missing required environment variables: {', '.join(missing)}")
            print("Please check your .env file or environment variables.")
            return False
        
        return True
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories"""
        for directory in [cls.INPUT_DIR, cls.OUTPUT_DIR, cls.RESULTS_DIR]:
            os.makedirs(directory, exist_ok=True)


# Example questions for testing
EXAMPLE_QUESTIONS = {
    "Thai": [
        "กระบวนการ milling ในโรงงานน้ำตาลอ้อยมีขั้นตอนอะไรบ้าง?",
        "อธิบายกระบวนการผลิตน้ำตาลทั้งหมดตั้งแต่ต้นจนจบ",
        "ความหนาแน่นรวมของกากอ้อยแบบหลวมๆ ที่ใช้ในการคำนวณสายพานลำเลียงอยู่ที่เท่าใด?",
        "วัตถุประสงค์ของการทำ imbibition คืออะไร?",
        "วิธีการควบคุมคุณภาพในโรงงานมีอะไรบ้าง?"
    ],
    "English": [
        "What is the milling process in sugar factory?",
        "Explain the sugar production process from start to finish",
        "What is the approximate specific heat of prepared cane if its water content is 72%?",
        "For the final dewatering mills used after a diffuser, what is the recommended ratio?",
        "What equipment is used in the sugar production process?"
    ]
}

# Benchmark configurations
BENCHMARK_CONFIGS = [
    {
        "name": "Fast",
        "max_results": 30,
        "use_hybrid": False,
        "top_n_rerank": 5,
        "description": "Quick responses, lower accuracy"
    },
    {
        "name": "Balanced",
        "max_results": 50,
        "use_hybrid": True,
        "top_n_rerank": 10,
        "description": "Good balance of speed and accuracy"
    },
    {
        "name": "Thorough",
        "max_results": 100,
        "use_hybrid": True,
        "top_n_rerank": 20,
        "description": "Best accuracy, slower responses"
    }
]

# Cost estimates (USD per 1K tokens) - Update as needed
MODEL_PRICING = {
    "anthropic.claude-3-5-sonnet": {"input": 3.0, "output": 15.0},
    "anthropic.claude-3-sonnet": {"input": 3.0, "output": 15.0},
    "anthropic.claude-3-haiku": {"input": 0.25, "output": 1.25},
    "meta.llama3": {"input": 0.3, "output": 0.6},
    "cohere.rerank": {"input": 1.0, "output": 0.0},
    "amazon.titan-embed": {"input": 0.1, "output": 0.0}
}