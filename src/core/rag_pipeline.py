import boto3
import json
import os
from datetime import datetime
from typing import List, Dict, Tuple, Optional

def init_bedrock_clients(region: str = 'us-east-1') -> Tuple:
    """
    Initialize AWS Bedrock clients for Knowledge Base and Runtime
    
    Args:
        region: AWS region name
        
    Returns:
        Tuple of (kb_client, runtime_client)
    """
    session = boto3.Session(region_name=region)
    kb_client = session.client("bedrock-agent-runtime")
    runtime_client = session.client("bedrock-runtime")
    return kb_client, runtime_client


def translate_to_english(runtime_client, thai_text: str, model_arn: str) -> Tuple[str, bool]:
    """
    Translate Thai text to English using Claude
    
    Args:
        runtime_client: Bedrock runtime client
        thai_text: Input text that may contain Thai
        model_arn: ARN of the Claude model
        
    Returns:
        Tuple of (translated_text, was_translated)
    """
    # Check if text contains Thai characters
    has_thai = any('\u0e00' <= c <= '\u0e7f' for c in thai_text)
    if not has_thai:
        return thai_text, False

    prompt = (
        f"Translate the following Thai question to English. Return **ONLY** the English translation.\n\n"
        f"Thai question: {thai_text}\n\nEnglish translation:"
    )
    
    model_id = model_arn.split("/")[-1]
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 500,
        "messages": [
            {"role": "user", "content": prompt}
        ]
    }
    
    resp = runtime_client.invoke_model(modelId=model_id, body=json.dumps(body))
    resp_body = json.loads(resp["body"].read())
    english = resp_body["content"][0]["text"].strip()
    
    return english, True


def generate_query_variations(original_query: str, english_query: Optional[str] = None) -> List[str]:
    """
    Generate multiple query variations for better retrieval
    
    Args:
        original_query: Original query text
        english_query: English translation if available
        
    Returns:
        List of query variations
    """
    variations = [original_query]
    
    # Add English variations
    if english_query and english_query != original_query:
        variations.append(english_query)
        variations.extend([
            f"{english_query} process steps",
            f"{english_query} method procedure",
            f"{english_query} details information"
        ])
    
    # Add Thai variations if original contains Thai
    has_thai = any('\u0e00' <= c <= '\u0e7f' for c in original_query)
    if has_thai:
        variations.extend([
            f"{original_query} ขั้นตอน กระบวนการ",
            f"{original_query} วิธีการ แนวทาง",
            f"{original_query} รายละเอียด ข้อมูล"
        ])
    
    return variations


def retrieve_from_kb_advanced(
    kb_client,
    question: str,
    kb_id: str,
    max_results: int = 50,
    use_hybrid: bool = False,
    english_question: Optional[str] = None
) -> List[Dict]:
    """
    Retrieve documents from Knowledge Base with advanced options
    
    Args:
        kb_client: Bedrock KB client
        question: Query text
        kb_id: Knowledge Base ID
        max_results: Maximum number of results per query
        use_hybrid: Whether to use query variations
        english_question: English translation of query
        
    Returns:
        List of retrieved documents with scores
    """
    all_results = []
    seen = set()
    
    # Generate query variations if hybrid mode
    if use_hybrid:
        queries = generate_query_variations(question, english_question)
    else:
        if english_question and english_question != question:
            queries = [english_question, question]
        else:
            queries = [question]
    
    # Retrieve for each query variation
    for q in queries:
        resp = kb_client.retrieve(
            knowledgeBaseId=kb_id.strip(),
            retrievalQuery={"text": q},
            retrievalConfiguration={
                "vectorSearchConfiguration": {
                    "numberOfResults": max_results,
                    "overrideSearchType": "HYBRID"
                }
            }
        )
        
        # Process results
        for item in resp.get("retrievalResults", []):
            content = item.get("content", {}).get("text", "")
            h = hash(content)
            
            # Skip duplicates
            if h in seen:
                continue
            seen.add(h)
            
            # Extract filename
            location = item.get("location", {})
            filename = "Unknown"
            if "s3Location" in location:
                uri = location["s3Location"].get("uri", "")
                filename = uri.split("/")[-1] if uri else "Unknown"
            
            all_results.append({
                "content": content,
                "score": item.get("score", 0),
                "location": location,
                "metadata": item.get("metadata", {}),
                "filename": filename
            })
    
    # Sort by score
    all_results.sort(key=lambda x: x["score"], reverse=True)
    return all_results


def rerank_with_cohere(runtime_client, query: str, documents: List[Dict], top_n: int = 10) -> List[Dict]:
    """
    Rerank documents using Cohere Rerank model
    
    Args:
        runtime_client: Bedrock runtime client
        query: Query text
        documents: List of documents to rerank
        top_n: Number of top documents to return
        
    Returns:
        Reranked list of documents
    """
    model_id = "cohere.rerank-v3-5:0"
    
    # Prepare documents for reranking
    docs_for_rerank = []
    for doc in documents:
        if doc["content"]:
            docs_for_rerank.append(f"[File: {doc['filename']}] {doc['content']}")
    
    if not docs_for_rerank:
        return documents[:top_n]
    
    # Call Cohere Rerank API
    body = {
        "query": query,
        "documents": docs_for_rerank,
        "top_n": min(top_n, len(docs_for_rerank)),
        "api_version": 2
    }
    
    resp = runtime_client.invoke_model(modelId=model_id, body=json.dumps(body))
    resp_body = json.loads(resp["body"].read())
    
    # Map reranked results back to original documents
    reranked = []
    for r in resp_body.get("results", []):
        idx = r["index"]
        score = r["relevance_score"]
        doc = documents[idx].copy()
        doc["rerank_score"] = score
        doc["original_score"] = doc["score"]
        reranked.append(doc)
    
    return reranked


def merge_related_chunks(documents: List[Dict]) -> List[Dict]:
    """
    Merge chunks from the same document
    
    Args:
        documents: List of document chunks
        
    Returns:
        List of merged documents
    """
    merged = []
    grouped = {}
    
    # Group by filename
    for d in documents:
        fn = d["filename"]
        grouped.setdefault(fn, []).append(d)
    
    # Merge chunks from same file
    for fn, chunks in grouped.items():
        if len(chunks) > 1:
            # Sort by score
            chunks.sort(key=lambda x: x.get("rerank_score", x["score"]), reverse=True)
            
            # Merge top 3 chunks
            merged_content = "\n\n---\n\n".join(
                f"[Part {i+1}]\n{c['content']}" for i, c in enumerate(chunks[:3])
            )
            
            base = chunks[0].copy()
            base["content"] = merged_content
            base["merged_count"] = len(chunks[:3])
            merged.append(base)
        else:
            merged.append(chunks[0])
    
    return merged


def generate_answer_with_context(
    kb_client,
    question: str,
    docs: List[Dict],
    model_arn: str,
    kb_id: str
) -> str:
    """
    Generate answer using retrieved documents as context
    
    Args:
        kb_client: Bedrock KB client
        question: User question
        docs: Retrieved documents
        model_arn: Model ARN
        kb_id: Knowledge Base ID
        
    Returns:
        Generated answer text
    """
    # Prepare context from top documents
    context_parts = []
    for i, d in enumerate(docs[:5]):
        context_parts.append(f"[Doc {i+1} - File: {d['filename']}]\n{d['content']}")
    context = "\n\n".join(context_parts)
    
    # Create prompt in Thai
    prompt = (
        f"คุณเป็น AI ผู้เชี่ยวชาญที่จะตอบคำถามเป็นภาษาไทยโดยอิงจากเอกสารที่ให้มา.\n\n"
        f"คำถาม: {question}\n\n"
        f"เอกสารอ้างอิง:\n{context}\n\n"
        "โปรดตอบเป็นภาษาไทยโดยแปลและอธิบายข้อมูลจากเอกสารให้เข้าใจง่าย "
        "รวมข้อมูลจากทุกเอกสารที่เกี่ยวข้อง ถ้าข้อมูลไม่เพียงพอให้แจ้งว่าไม่มี"
    )
    
    model_id = model_arn.split("/")[-1]
    
    # Use retrieve_and_generate API
    body = {
        "input": {"text": prompt},
        "retrieveAndGenerateConfiguration": {
            "type": "KNOWLEDGE_BASE",
            "knowledgeBaseConfiguration": {
                "knowledgeBaseId": kb_id,
                "modelArn": model_arn,
                "retrievalConfiguration": {
                    "vectorSearchConfiguration": {"numberOfResults": 10}
                }
            }
        }
    }
    
    resp = kb_client.retrieve_and_generate(
        input=body["input"],
        retrieveAndGenerateConfiguration=body["retrieveAndGenerateConfiguration"]
    )
    
    output = resp.get("output", {}).get("text", "ไม่สามารถสร้างคำตอบได้")
    return output


def evaluate_answer_with_llm_judge(
    runtime_client,
    question: str,
    answer: str,
    docs: List[Dict],
    judge_model_arn: str
) -> Dict:
    """
    Evaluate answer quality using LLM as judge
    
    This function uses an LLM to score the quality of a generated answer
    across multiple dimensions on a 1-10 scale.
    
    Args:
        runtime_client: Bedrock runtime client
        question: Original question
        answer: Generated answer to evaluate
        docs: Reference documents used
        judge_model_arn: ARN of judge model (Claude or Llama)
        
    Returns:
        Dictionary with evaluation scores and comments
    """
    # Prepare context preview
    context_preview = "\n\n".join(
        f"[File {i+1}] {d['content'][:500]}" for i, d in enumerate(docs[:3])
    )
    
    model_id = judge_model_arn.split("/")[-1]
    
    # Format prompt based on model type
    if "meta.llama" in judge_model_arn.lower():
        # Llama 3 format for Bedrock
        prompt_text = (
            f"You are an answer-quality evaluator. Evaluate the following answer based on the question and reference documents.\n\n"
            f"Question: {question}\n\n"
            f"Answer: {answer}\n\n"
            f"Reference documents (partial):\n{context_preview}\n\n"
            f"Provide evaluation scores (1-10 scale) in JSON format with these fields:\n"
            f"- Correctness (1-10): factual accuracy\n"
            f"- Relevance (1-10): how well answer addresses question\n"
            f"- Completeness (1-10): coverage of important aspects\n"
            f"- Clarity (1-10): clarity and organization\n"
            f"- Faithfulness (1-10): adherence to reference docs\n"
            f"- Comment: brief explanation\n\n"
            f"Return ONLY valid JSON, no markdown formatting."
        )
        
        body = {
            "prompt": prompt_text,
            "max_gen_len": 512,
            "temperature": 0.1,
            "top_p": 0.9
        }
    else:
        # Claude format
        prompt_text = (
            f"You are an answer-quality evaluator. Evaluate the following answer based on the question and reference documents.\n\n"
            f"Question: {question}\n\n"
            f"Answer: {answer}\n\n"
            f"Reference documents (partial):\n{context_preview}\n\n"
            f"Provide evaluation scores (1-10 scale) in JSON format with these exact fields:\n"
            f"- Correctness (1-10): factual accuracy\n"
            f"- Relevance (1-10): how well answer addresses question\n"
            f"- Completeness (1-10): coverage of important aspects\n"
            f"- Clarity (1-10): clarity and organization\n"
            f"- Faithfulness (1-10): adherence to reference docs\n"
            f"- Comment: brief explanation\n\n"
            f"Return ONLY the JSON object with integer scores 1-10, no markdown formatting."
        )
        
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 500,
            "temperature": 0.0,
            "messages": [
                {"role": "user", "content": prompt_text}
            ]
        }
    
    try:
        # Invoke judge model
        resp = runtime_client.invoke_model(modelId=model_id, body=json.dumps(body))
        resp_body = json.loads(resp["body"].read())
        
        # Extract text based on model type
        if "generation" in resp_body:
            raw = resp_body["generation"]
        elif "content" in resp_body:
            raw = resp_body["content"][0].get("text", "")
        else:
            raw = str(resp_body)
        
        raw = raw.strip()
        
        # Parse JSON from response
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1 and end > start:
            json_str = raw[start : end + 1]
            result = json.loads(json_str)
            
            # Normalize scores to 1-10 if they're in 0-1 range
            for key in ["Correctness", "Relevance", "Completeness", "Clarity", "Faithfulness"]:
                if key in result and isinstance(result[key], (int, float)):
                    if result[key] <= 1.0:
                        result[key] = round(result[key] * 10, 1)
            
            return result
        else:
            return {"error": "no JSON found", "raw": raw[:500]}
            
    except Exception as e:
        return {"error": f"Evaluation failed: {str(e)}"}


def calculate_aggregate_score(evaluation: Dict) -> Optional[float]:
    """
    Calculate weighted average score from evaluation metrics
    
    Args:
        evaluation: Dictionary with evaluation scores
        
    Returns:
        Weighted average score (0-10) or None if error
    """
    if "error" in evaluation:
        return None
    
    # Define weights for each metric
    weights = {
        "Correctness": 0.30,    # Most important
        "Relevance": 0.25,      # Very important
        "Completeness": 0.20,   # Important
        "Clarity": 0.10,        # Moderately important
        "Faithfulness": 0.15    # Important for RAG
    }
    
    total = 0
    for metric, weight in weights.items():
        if metric in evaluation:
            total += evaluation[metric] * weight
    
    return round(total, 2)


def run_rag_pipeline(
    kb_client,
    runtime_client,
    question: str,
    kb_id: str,
    model_arn: str,
    judge_model_arns: List[str],
    max_results: int = 50,
    use_hybrid: bool = True,
    top_n_rerank: int = 10
) -> Dict:
    """
    Run complete RAG pipeline with evaluation
    
    Args:
        kb_client: Bedrock KB client
        runtime_client: Bedrock runtime client
        question: User question
        kb_id: Knowledge Base ID
        model_arn: Model ARN for generation
        judge_model_arns: List of judge model ARNs for evaluation
        max_results: Max retrieval results
        use_hybrid: Use hybrid retrieval
        top_n_rerank: Top N after reranking
        
    Returns:
        Dictionary with answer and evaluations
    """
    print(f"\n{'='*60}")
    print(f"Question: {question}")
    print(f"{'='*60}\n")
    
    # Step 1: Translate to English if needed
    print("🌐 Translating question...")
    english_question, was_translated = translate_to_english(runtime_client, question, model_arn)
    if was_translated:
        print(f"   English: {english_question}")
    
    # Step 2: Retrieve documents
    print(f"\n🔍 Retrieving documents (max: {max_results})...")
    docs = retrieve_from_kb_advanced(
        kb_client, question, kb_id,
        max_results=max_results,
        use_hybrid=use_hybrid,
        english_question=english_question
    )
    print(f"   Retrieved: {len(docs)} documents")
    
    # Step 3: Rerank
    print(f"\n📊 Reranking to top {top_n_rerank}...")
    reranked_docs = rerank_with_cohere(
        runtime_client,
        english_question or question,
        docs,
        top_n=top_n_rerank
    )
    print(f"   Reranked: {len(reranked_docs)} documents")
    
    # Step 4: Merge related chunks
    print("\n📝 Merging related chunks...")
    merged_docs = merge_related_chunks(reranked_docs)
    print(f"   Final documents: {len(merged_docs)}")
    
    # Step 5: Generate answer
    print("\n💡 Generating answer...")
    answer = generate_answer_with_context(
        kb_client, question, merged_docs, model_arn, kb_id
    )
    
    # Step 6: Evaluate with multiple judges
    evaluations = {}
    for judge_arn in judge_model_arns:
        judge_name = "Claude" if "anthropic" in judge_arn else "Llama"
        print(f"\n🤖 Evaluating with {judge_name}...")
        
        evaluation = evaluate_answer_with_llm_judge(
            runtime_client, question, answer, merged_docs, judge_arn
        )
        score = calculate_aggregate_score(evaluation)
        
        evaluations[judge_name] = {
            "evaluation": evaluation,
            "aggregate_score": score
        }
    
    return {
        "question": question,
        "english_question": english_question if was_translated else None,
        "answer": answer,
        "num_docs_retrieved": len(docs),
        "num_docs_reranked": len(reranked_docs),
        "num_docs_final": len(merged_docs),
        "evaluations": evaluations
    }


def print_results(results: Dict):
    """
    Pretty print RAG pipeline results
    
    Args:
        results: Dictionary from run_rag_pipeline
    """
    print("\n" + "="*60)
    print("ANSWER")
    print("="*60)
    print(results["answer"])
    print()
    
    # Print evaluations
    for judge_name, eval_data in results["evaluations"].items():
        print("\n" + "="*60)
        print(f"{judge_name.upper()} EVALUATION")
        print("="*60)
        print(json.dumps(eval_data["evaluation"], ensure_ascii=False, indent=2))
        
        if eval_data["aggregate_score"]:
            print(f"\n📊 Aggregate Score: {eval_data['aggregate_score']}/10")
    
    # Comparison if multiple judges
    if len(results["evaluations"]) > 1:
        print("\n" + "="*60)
        print("EVALUATION COMPARISON")
        print("="*60)
        
        scores = {name: data["aggregate_score"] 
                 for name, data in results["evaluations"].items() 
                 if data["aggregate_score"]}
        
        for name, score in scores.items():
            print(f"{name:15} {score}/10")
        
        if len(scores) > 1:
            score_values = list(scores.values())
            print(f"\nAverage:        {sum(score_values)/len(score_values):.2f}/10")
            print(f"Std Dev:        {(sum((s - sum(score_values)/len(score_values))**2 for s in score_values) / len(score_values))**0.5:.2f}")


# ===== Main execution =====
def main():
    """Main CLI interface"""
    import sys
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
    from src.utils.config import Config
    
    # Initialize configuration
    config = Config()
    
    if not config.validate():
        print("❌ Configuration validation failed. Please check your environment variables.")
        return
    
    # Initialize clients
    print("🚀 Initializing AWS Bedrock clients...")
    kb_client, runtime_client = init_bedrock_clients(config.AWS_REGION)
    
    # Interactive CLI
    print("\n" + "="*60)
    print("🤖 RAG System CLI")
    print("="*60)
    print("Type 'quit' to exit")
    
    while True:
        question = input("\n❓ Enter your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("👋 Goodbye!")
            break
        
        if not question:
            continue
        
        try:
            # Run RAG pipeline with evaluation
            results = run_rag_pipeline(
                kb_client=kb_client,
                runtime_client=runtime_client,
                question=question,
                kb_id=config.BEDROCK_KB_ID,
                model_arn=config.CLAUDE_MODEL_ARN,
                judge_model_arns=[config.CLAUDE_MODEL_ARN, config.LLAMA_MODEL_ARN],
                max_results=50,
                use_hybrid=True,
                top_n_rerank=10
            )
            
            # Print results
            print_results(results)
            
            # Ask if user wants to save
            save = input("\n💾 Save results to file? (y/N): ").strip().lower()
            if save in ['y', 'yes']:
                output_file = f"data/results/rag_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                os.makedirs(os.path.dirname(output_file), exist_ok=True)
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
                print(f"✅ Results saved to: {output_file}")
                
        except Exception as e:
            print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    main()