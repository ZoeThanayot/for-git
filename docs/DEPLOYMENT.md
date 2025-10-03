# Deployment Guide

This guide covers how to deploy the RAG system in different environments.

## Quick Start

1. **Clone and Setup**
```bash
git clone <repository-url>
cd sugar-factory-rag
pip install -r requirements.txt
python setup.py
```

2. **Configure Environment**
```bash
# Edit .env file with your credentials
nano .env
```

3. **Run Application**
```bash
streamlit run "app copy.py"
```

## Environment Setup

### Local Development

1. **Python Environment**
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

2. **AWS Configuration**
```bash
# Option 1: Environment variables
export AWS_ACCESS_KEY_ID="your_key"
export AWS_SECRET_ACCESS_KEY="your_secret"
export AWS_REGION="us-east-1"
export BEDROCK_KB_ID="your_kb_id"

# Option 2: AWS CLI
aws configure

# Option 3: .env file (recommended)
cp .env.example .env
# Edit .env with your values
```

### AWS Bedrock Setup

1. **Enable Bedrock Models**
   - Go to AWS Bedrock Console
   - Navigate to "Model access"
   - Request access to:
     - Claude 3.5 Sonnet
     - Claude 3 Haiku
     - Llama 3 8B (optional)
     - Cohere Rerank 3.5
     - Titan Text Embeddings v2

2. **Create Knowledge Base**
   - Create S3 bucket for documents
   - Upload your PDF documents
   - Create Knowledge Base in Bedrock
   - Configure data source (S3 bucket)
   - Set up vector store (OpenSearch Serverless)
   - Sync the knowledge base

3. **IAM Permissions**
```json
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": [
                "bedrock:InvokeModel",
                "bedrock:RetrieveAndGenerate",
                "bedrock:Retrieve"
            ],
            "Resource": "*"
        },
        {
            "Effect": "Allow",
            "Action": [
                "s3:GetObject",
                "s3:ListBucket"
            ],
            "Resource": [
                "arn:aws:s3:::your-bucket-name",
                "arn:aws:s3:::your-bucket-name/*"
            ]
        }
    ]
}
```

## Production Deployment

### Docker Deployment

1. **Create Dockerfile**
```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app copy.py", "--server.address", "0.0.0.0"]
```

2. **Build and Run**
```bash
docker build -t rag-system .
docker run -p 8501:8501 --env-file .env rag-system
```

### AWS ECS Deployment

1. **Task Definition**
```json
{
    "family": "rag-system",
    "networkMode": "awsvpc",
    "requiresCompatibilities": ["FARGATE"],
    "cpu": "1024",
    "memory": "2048",
    "executionRoleArn": "arn:aws:iam::account:role/ecsTaskExecutionRole",
    "taskRoleArn": "arn:aws:iam::account:role/ecsTaskRole",
    "containerDefinitions": [
        {
            "name": "rag-app",
            "image": "your-account.dkr.ecr.region.amazonaws.com/rag-system:latest",
            "portMappings": [
                {
                    "containerPort": 8501,
                    "protocol": "tcp"
                }
            ],
            "environment": [
                {
                    "name": "AWS_REGION",
                    "value": "us-east-1"
                },
                {
                    "name": "BEDROCK_KB_ID",
                    "value": "your-kb-id"
                }
            ],
            "logConfiguration": {
                "logDriver": "awslogs",
                "options": {
                    "awslogs-group": "/ecs/rag-system",
                    "awslogs-region": "us-east-1",
                    "awslogs-stream-prefix": "ecs"
                }
            }
        }
    ]
}
```

### Kubernetes Deployment

1. **Deployment YAML**
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: rag-system
spec:
  replicas: 2
  selector:
    matchLabels:
      app: rag-system
  template:
    metadata:
      labels:
        app: rag-system
    spec:
      containers:
      - name: rag-app
        image: rag-system:latest
        ports:
        - containerPort: 8501
        env:
        - name: AWS_REGION
          value: "us-east-1"
        - name: BEDROCK_KB_ID
          valueFrom:
            secretKeyRef:
              name: rag-secrets
              key: kb-id
        resources:
          requests:
            memory: "1Gi"
            cpu: "500m"
          limits:
            memory: "2Gi"
            cpu: "1000m"
---
apiVersion: v1
kind: Service
metadata:
  name: rag-service
spec:
  selector:
    app: rag-system
  ports:
  - port: 80
    targetPort: 8501
  type: LoadBalancer
```

## Monitoring and Logging

### CloudWatch Integration

```python
import logging
import boto3

# Configure CloudWatch logging
cloudwatch = boto3.client('logs')
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# Add CloudWatch handler
handler = logging.StreamHandler()
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
handler.setFormatter(formatter)
logger.addHandler(handler)
```

### Metrics Collection

```python
# Add to your application
import time
from datetime import datetime

def log_metrics(query_time, tokens_used, cost, quality_score):
    metrics = {
        'timestamp': datetime.now().isoformat(),
        'query_time': query_time,
        'tokens_used': tokens_used,
        'cost': cost,
        'quality_score': quality_score
    }
    logger.info(f"METRICS: {metrics}")
```

## Security Considerations

### Environment Variables
- Never commit `.env` files
- Use AWS Secrets Manager for production
- Rotate credentials regularly

### Network Security
- Use VPC endpoints for Bedrock
- Implement WAF rules
- Enable CloudTrail logging

### Data Privacy
- Encrypt data in transit and at rest
- Implement proper access controls
- Regular security audits

## Performance Optimization

### Caching
```python
import streamlit as st

@st.cache_data(ttl=3600)  # Cache for 1 hour
def cached_retrieval(query, kb_id):
    # Your retrieval logic here
    pass
```

### Connection Pooling
```python
import boto3
from botocore.config import Config

# Configure connection pooling
config = Config(
    max_pool_connections=50,
    retries={'max_attempts': 3}
)

client = boto3.client('bedrock-runtime', config=config)
```

## Troubleshooting

### Common Issues

1. **Model Access Denied**
   - Check Bedrock model access in AWS Console
   - Verify IAM permissions

2. **Knowledge Base Not Found**
   - Verify KB ID in environment variables
   - Check KB status in AWS Console

3. **High Latency**
   - Reduce max_results parameter
   - Disable hybrid search for faster responses
   - Use Claude Haiku for speed

4. **High Costs**
   - Monitor token usage
   - Implement caching
   - Use smaller models for evaluation

### Debug Mode

```bash
# Enable debug logging
export LOG_LEVEL=DEBUG
streamlit run "app copy.py"
```

## Scaling Considerations

### Horizontal Scaling
- Use load balancers
- Implement session affinity
- Consider serverless options

### Vertical Scaling
- Monitor memory usage
- Optimize batch sizes
- Use appropriate instance types

### Cost Optimization
- Use spot instances for batch processing
- Implement auto-scaling
- Monitor and optimize token usage