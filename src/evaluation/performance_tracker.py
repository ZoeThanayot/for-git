import time
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional
import statistics
import pandas as pd
from datetime import datetime

@dataclass
class PerformanceMetrics:
    """Store performance metrics for each pipeline stage"""
    translation_time: float = 0.0
    retrieval_time: float = 0.0
    reranking_time: float = 0.0
    merging_time: float = 0.0
    generation_time: float = 0.0
    evaluation_time: float = 0.0
    total_time: float = 0.0
    
    # Token metrics
    retrieval_tokens: int = 0
    generation_input_tokens: int = 0
    generation_output_tokens: int = 0
    evaluation_tokens: int = 0
    total_tokens: int = 0
    
    # Document metrics
    num_docs_retrieved: int = 0
    num_docs_after_rerank: int = 0
    num_docs_final: int = 0
    avg_doc_length: float = 0.0
    
    # Cost estimates (USD)
    retrieval_cost: float = 0.0
    generation_cost: float = 0.0
    evaluation_cost: float = 0.0
    total_cost: float = 0.0
    
    # Quality metrics
    aggregate_score: Optional[float] = None
    judge_scores: Dict[str, float] = None


def estimate_tokens(text: str) -> int:
    """Estimate token count (rough approximation: 1 token ≈ 4 characters)"""
    return len(text) // 4


def calculate_cost(model_id: str, input_tokens: int, output_tokens: int) -> float:
    """
    Calculate cost based on AWS Bedrock pricing (as of 2024)
    
    Pricing per 1K tokens:
    - Claude 3.5 Sonnet: Input $3, Output $15
    - Claude 3 Haiku: Input $0.25, Output $1.25
    - Llama 3 8B: Input $0.3, Output $0.6
    - Cohere Rerank: $1 per 1K search units
    - Titan Embeddings: $0.1 per 1K tokens
    """
    pricing = {
        "anthropic.claude-3-5-sonnet": {"input": 3.0, "output": 15.0},
        "anthropic.claude-3-haiku": {"input": 0.25, "output": 1.25},
        "meta.llama3": {"input": 0.3, "output": 0.6},
        "cohere.rerank": {"input": 1.0, "output": 0.0},
        "amazon.titan-embed": {"input": 0.1, "output": 0.0}
    }
    
    # Find matching pricing
    cost = 0.0
    for key, prices in pricing.items():
        if key in model_id.lower():
            cost = (input_tokens / 1000 * prices["input"] + 
                   output_tokens / 1000 * prices["output"])
            break
    
    return cost


class PerformanceTracker:
    """Track performance metrics throughout RAG pipeline"""
    
    def __init__(self):
        self.metrics = PerformanceMetrics()
        self.stage_start = None
        
    def start_stage(self):
        """Mark start of a stage"""
        self.stage_start = time.time()
    
    def end_stage(self, stage_name: str) -> float:
        """Mark end of a stage and return duration"""
        if self.stage_start is None:
            return 0.0
        duration = time.time() - self.stage_start
        setattr(self.metrics, f"{stage_name}_time", duration)
        self.stage_start = None
        return duration
    
    def add_tokens(self, stage: str, input_tokens: int, output_tokens: int = 0):
        """Add token counts for a stage"""
        total = input_tokens + output_tokens
        self.metrics.total_tokens += total
        
        if stage == "retrieval":
            self.metrics.retrieval_tokens += total
        elif stage == "generation":
            self.metrics.generation_input_tokens += input_tokens
            self.metrics.generation_output_tokens += output_tokens
        elif stage == "evaluation":
            self.metrics.evaluation_tokens += total
    
    def add_cost(self, stage: str, cost: float):
        """Add cost for a stage"""
        self.metrics.total_cost += cost
        if stage == "retrieval":
            self.metrics.retrieval_cost += cost
        elif stage == "generation":
            self.metrics.generation_cost += cost
        elif stage == "evaluation":
            self.metrics.evaluation_cost += cost
    
    def finalize(self, total_time: float, quality_scores: Dict[str, float]):
        """Finalize metrics with total time and quality scores"""
        self.metrics.total_time = total_time
        self.metrics.aggregate_score = statistics.mean(quality_scores.values()) if quality_scores else None
        self.metrics.judge_scores = quality_scores


def run_rag_pipeline_with_metrics(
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
    Run RAG pipeline with comprehensive performance tracking
    """
    tracker = PerformanceTracker()
    pipeline_start = time.time()
    
    print(f"\n{'='*70}")
    print(f"Question: {question}")
    print(f"{'='*70}\n")
    
    # Step 1: Translation
    tracker.start_stage()
    print("🌐 [1/6] Translating question...")
    from src.core.rag_pipeline import translate_to_english
    english_question, was_translated = translate_to_english(runtime_client, question, model_arn)
    
    trans_time = tracker.end_stage("translation")
    if was_translated:
        trans_tokens = estimate_tokens(question + english_question)
        tracker.add_tokens("generation", trans_tokens, estimate_tokens(english_question))
        tracker.add_cost("generation", calculate_cost(model_arn, trans_tokens, estimate_tokens(english_question)))
        print(f"   ✓ Translated in {trans_time:.2f}s")
        print(f"   English: {english_question}")
    else:
        print(f"   ✓ No translation needed ({trans_time:.2f}s)")
    
    # Step 2: Retrieval
    tracker.start_stage()
    print(f"\n🔍 [2/6] Retrieving documents (max: {max_results})...")
    from src.core.rag_pipeline import retrieve_from_kb_advanced
    docs = retrieve_from_kb_advanced(
        kb_client, question, kb_id,
        max_results=max_results,
        use_hybrid=use_hybrid,
        english_question=english_question
    )
    
    retr_time = tracker.end_stage("retrieval")
    tracker.metrics.num_docs_retrieved = len(docs)
    
    # Estimate retrieval tokens and costs
    total_doc_chars = sum(len(d["content"]) for d in docs)
    retr_tokens = estimate_tokens(question) + total_doc_chars // 4
    tracker.add_tokens("retrieval", retr_tokens)
    tracker.add_cost("retrieval", calculate_cost("amazon.titan-embed", retr_tokens, 0))
    
    print(f"   ✓ Retrieved {len(docs)} docs in {retr_time:.2f}s")
    print(f"   ⚡ Speed: {len(docs)/retr_time:.1f} docs/sec")
    
    # Step 3: Reranking
    tracker.start_stage()
    print(f"\n📊 [3/6] Reranking to top {top_n_rerank}...")
    from src.core.rag_pipeline import rerank_with_cohere
    reranked_docs = rerank_with_cohere(
        runtime_client,
        english_question or question,
        docs,
        top_n=top_n_rerank
    )
    
    rerank_time = tracker.end_stage("reranking")
    tracker.metrics.num_docs_after_rerank = len(reranked_docs)
    
    # Rerank cost
    rerank_tokens = estimate_tokens(english_question or question) + sum(estimate_tokens(d["content"]) for d in docs)
    tracker.add_cost("retrieval", calculate_cost("cohere.rerank", rerank_tokens, 0))
    
    print(f"   ✓ Reranked in {rerank_time:.2f}s")
    
    # Step 4: Merging
    tracker.start_stage()
    print("\n📝 [4/6] Merging related chunks...")
    from src.core.rag_pipeline import merge_related_chunks
    merged_docs = merge_related_chunks(reranked_docs)
    
    merge_time = tracker.end_stage("merging")
    tracker.metrics.num_docs_final = len(merged_docs)
    tracker.metrics.avg_doc_length = statistics.mean([len(d["content"]) for d in merged_docs]) if merged_docs else 0
    
    print(f"   ✓ Merged to {len(merged_docs)} docs in {merge_time:.2f}s")
    
    # Step 5: Generation
    tracker.start_stage()
    print("\n💡 [5/6] Generating answer...")
    from src.core.rag_pipeline import generate_answer_with_context
    answer = generate_answer_with_context(
        kb_client, question, merged_docs, model_arn, kb_id
    )
    
    gen_time = tracker.end_stage("generation")
    
    # Generation tokens
    context_tokens = sum(estimate_tokens(d["content"]) for d in merged_docs[:5])
    prompt_tokens = estimate_tokens(question) + context_tokens
    output_tokens = estimate_tokens(answer)
    tracker.add_tokens("generation", prompt_tokens, output_tokens)
    tracker.add_cost("generation", calculate_cost(model_arn, prompt_tokens, output_tokens))
    
    print(f"   ✓ Generated answer in {gen_time:.2f}s")
    print(f"   📝 Answer length: {len(answer)} chars ({output_tokens} tokens)")
    print(f"   ⚡ Speed: {output_tokens/gen_time:.1f} tokens/sec")
    
    # Step 6: Evaluation
    tracker.start_stage()
    print("\n🤖 [6/6] Evaluating with judges...")
    from src.core.rag_pipeline import evaluate_answer_with_llm_judge, calculate_aggregate_score
    
    evaluations = {}
    judge_scores = {}
    
    for idx, judge_arn in enumerate(judge_model_arns):
        judge_name = "Claude" if "anthropic" in judge_arn else "Llama"
        print(f"   Evaluating with {judge_name}... ", end="", flush=True)
        
        judge_start = time.time()
        evaluation = evaluate_answer_with_llm_judge(
            runtime_client, question, answer, merged_docs, judge_arn
        )
        judge_time = time.time() - judge_start
        
        score = calculate_aggregate_score(evaluation)
        if score:
            judge_scores[judge_name] = score
        
        # Estimate eval tokens
        eval_prompt = estimate_tokens(question + answer) + sum(estimate_tokens(d["content"][:500]) for d in merged_docs[:3])
        eval_output = 200  # Approximate
        tracker.add_tokens("evaluation", eval_prompt, eval_output)
        tracker.add_cost("evaluation", calculate_cost(judge_arn, eval_prompt, eval_output))
        
        evaluations[judge_name] = {
            "evaluation": evaluation,
            "aggregate_score": score,
            "evaluation_time": judge_time
        }
        
        print(f"✓ {judge_time:.2f}s (Score: {score:.1f}/10)" if score else f"✓ {judge_time:.2f}s")
    
    eval_time = tracker.end_stage("evaluation")
    
    # Finalize metrics
    total_time = time.time() - pipeline_start
    tracker.finalize(total_time, judge_scores)
    
    return {
        "question": question,
        "english_question": english_question if was_translated else None,
        "answer": answer,
        "evaluations": evaluations,
        "performance": asdict(tracker.metrics),
        "timestamp": datetime.now().isoformat()
    }


def print_performance_summary(results: Dict):
    """Print comprehensive performance summary"""
    perf = results["performance"]
    
    print("\n" + "="*70)
    print("⚡ PERFORMANCE SUMMARY")
    print("="*70)
    
    # Time breakdown
    print("\n⏱️  LATENCY BREAKDOWN:")
    time_stages = [
        ("Translation", perf["translation_time"]),
        ("Retrieval", perf["retrieval_time"]),
        ("Reranking", perf["reranking_time"]),
        ("Merging", perf["merging_time"]),
        ("Generation", perf["generation_time"]),
        ("Evaluation", perf["evaluation_time"])
    ]
    
    for stage, t in time_stages:
        pct = (t / perf["total_time"] * 100) if perf["total_time"] > 0 else 0
        bar = "█" * int(pct / 2)
        print(f"   {stage:15} {t:6.2f}s ({pct:5.1f}%) {bar}")
    
    print(f"   {'─'*50}")
    print(f"   {'TOTAL':15} {perf['total_time']:6.2f}s (100.0%)")
    
    # Token usage
    print("\n🔤 TOKEN USAGE:")
    print(f"   Retrieval:        {perf['retrieval_tokens']:,} tokens")
    print(f"   Generation In:    {perf['generation_input_tokens']:,} tokens")
    print(f"   Generation Out:   {perf['generation_output_tokens']:,} tokens")
    print(f"   Evaluation:       {perf['evaluation_tokens']:,} tokens")
    print(f"   {'─'*50}")
    print(f"   TOTAL:            {perf['total_tokens']:,} tokens")
    
    # Cost
    print("\n💰 COST ESTIMATION:")
    print(f"   Retrieval:        ${perf['retrieval_cost']:.4f}")
    print(f"   Generation:       ${perf['generation_cost']:.4f}")
    print(f"   Evaluation:       ${perf['evaluation_cost']:.4f}")
    print(f"   {'─'*50}")
    print(f"   TOTAL:            ${perf['total_cost']:.4f}")
    
    # Document metrics
    print("\n📚 DOCUMENT METRICS:")
    print(f"   Retrieved:        {perf['num_docs_retrieved']} documents")
    print(f"   After Rerank:     {perf['num_docs_after_rerank']} documents")
    print(f"   Final Used:       {perf['num_docs_final']} documents")
    print(f"   Avg Doc Length:   {perf['avg_doc_length']:.0f} chars")
    
    # Efficiency metrics
    print("\n⚡ EFFICIENCY:")
    if perf['total_time'] > 0:
        print(f"   Throughput:       {1/perf['total_time']:.2f} questions/sec")
        print(f"   Cost per Query:   ${perf['total_cost']:.4f}")
        print(f"   Tokens per Sec:   {perf['total_tokens']/perf['total_time']:.0f}")
    
    # Quality
    if perf['aggregate_score']:
        print(f"\n🎯 QUALITY SCORE:     {perf['aggregate_score']:.2f}/10")
        
        # Quality-to-Cost ratio
        if perf['total_cost'] > 0:
            qc_ratio = perf['aggregate_score'] / perf['total_cost']
            print(f"   Quality/Cost:     {qc_ratio:.1f} points per $")


def run_benchmark(
    kb_client,
    runtime_client,
    questions: List[str],
    kb_id: str,
    model_arn: str,
    judge_model_arns: List[str],
    configurations: List[Dict] = None
) -> pd.DataFrame:
    """
    Run benchmark across multiple questions and configurations
    
    Args:
        questions: List of questions to test
        configurations: List of config dicts with keys:
            - max_results, use_hybrid, top_n_rerank
    """
    if configurations is None:
        configurations = [
            {"max_results": 30, "use_hybrid": False, "top_n_rerank": 5, "name": "Fast"},
            {"max_results": 50, "use_hybrid": True, "top_n_rerank": 10, "name": "Balanced"},
            {"max_results": 100, "use_hybrid": True, "top_n_rerank": 20, "name": "Thorough"}
        ]
    
    results = []
    
    print("\n" + "="*70)
    print("🔬 BENCHMARK SUITE")
    print("="*70)
    print(f"Questions: {len(questions)}")
    print(f"Configurations: {len(configurations)}")
    print(f"Total runs: {len(questions) * len(configurations)}")
    
    for q_idx, question in enumerate(questions, 1):
        for c_idx, config in enumerate(configurations, 1):
            config_name = config.get("name", f"Config-{c_idx}")
            
            print(f"\n{'─'*70}")
            print(f"Run {(q_idx-1)*len(configurations) + c_idx}/{len(questions)*len(configurations)}")
            print(f"Question {q_idx}: {question[:60]}...")
            print(f"Config: {config_name}")
            print(f"{'─'*70}")
            
            try:
                result = run_rag_pipeline_with_metrics(
                    kb_client, runtime_client, question, kb_id,
                    model_arn, judge_model_arns,
                    max_results=config.get("max_results", 50),
                    use_hybrid=config.get("use_hybrid", True),
                    top_n_rerank=config.get("top_n_rerank", 10)
                )
                
                perf = result["performance"]
                results.append({
                    "question_id": q_idx,
                    "question": question[:100],
                    "config": config_name,
                    "max_results": config.get("max_results"),
                    "use_hybrid": config.get("use_hybrid"),
                    "top_n_rerank": config.get("top_n_rerank"),
                    "total_time": perf["total_time"],
                    "retrieval_time": perf["retrieval_time"],
                    "generation_time": perf["generation_time"],
                    "total_cost": perf["total_cost"],
                    "total_tokens": perf["total_tokens"],
                    "quality_score": perf["aggregate_score"],
                    "docs_retrieved": perf["num_docs_retrieved"],
                    "docs_final": perf["num_docs_final"]
                })
                
                print_performance_summary(result)
                
            except Exception as e:
                print(f"❌ Error: {str(e)}")
                continue
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Print summary statistics
    print("\n" + "="*70)
    print("📊 BENCHMARK SUMMARY")
    print("="*70)
    
    if not df.empty:
        summary = df.groupby("config").agg({
            "total_time": ["mean", "std"],
            "total_cost": ["mean", "sum"],
            "quality_score": ["mean", "std"],
            "docs_retrieved": "mean"
        }).round(3)
        
        print("\nBy Configuration:")
        print(summary)
        
        # Find best config
        if "quality_score" in df.columns and df["quality_score"].notna().any():
            df["efficiency"] = df["quality_score"] / df["total_time"]
            best_quality = df.loc[df["quality_score"].idxmax()]
            best_speed = df.loc[df["total_time"].idxmin()]
            best_efficient = df.loc[df["efficiency"].idxmax()]
            
            print("\n🏆 WINNERS:")
            print(f"   Best Quality:     {best_quality['config']} (Score: {best_quality['quality_score']:.2f})")
            print(f"   Fastest:          {best_speed['config']} (Time: {best_speed['total_time']:.2f}s)")
            print(f"   Most Efficient:   {best_efficient['config']} (Eff: {best_efficient['efficiency']:.2f})")
    
    # Save to CSV
    output_file = f"benchmark_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(output_file, index=False)
    print(f"\n💾 Benchmark results saved to: {output_file}")
    
    return df


# Example usage
if __name__ == "__main__":
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
    from src.core.rag_pipeline import init_bedrock_clients
    
    # Configuration - Use environment variables for security
    REGION = os.getenv("AWS_REGION", "us-east-1")
    KB_ID = os.getenv("BEDROCK_KB_ID", "YOUR_KB_ID_HERE")
    
    CLAUDE_MODEL_ARN = f"arn:aws:bedrock:{REGION}::foundation-model/anthropic.claude-3-5-sonnet-20240620-v1:0"
    LLAMA_JUDGE_ARN = f"arn:aws:bedrock:{REGION}::foundation-model/meta.llama3-8b-instruct-v1:0"
    
    # Initialize
    print("🚀 Initializing AWS Bedrock clients...")
    kb_client, runtime_client = init_bedrock_clients(REGION)
    
    # Test questions
    test_questions = [
        "What is the approximate specific heat (c) of prepared cane if its water content (h) is 72%?",
        "ความหนาแน่นรวมของกากอ้อยแบบหลวมๆ ที่ใช้ในการคำนวณสายพานลำเลียงอยู่ที่เท่าใด?",
        "For the final dewatering mills used after a diffuser, what is the recommended ratio of feed opening to delivery opening?",
        "วัตถุประสงค์ของการทำ imbibition คืออะไร?",
        "กระบวนการ milling ในโรงงานน้ำตาลอ้อยมีขั้นตอนอะไรบ้าง?",
        "กระบวนการผลิตน้ำตาลมีกี่ขั้นตอนและอะไรบ้าง?",
        "อธิบายกระบวนการผลิตน้ำตาลทั้งหมดตั้งแต่ต้นจนจบ",
        "วิธีการควบคุมคุณภาพในโรงงานมีอะไรบ้าง?",
        "อุปกรณ์ที่ใช้ในกระบวนการผลิตมีอะไรบ้าง?",
        "วัตถุประสงค์ของการทำ imbibition คืออะไร?"
    ]
    
    # Run benchmark
    results_df = run_benchmark(
        kb_client=kb_client,
        runtime_client=runtime_client,
        questions=test_questions,
        kb_id=KB_ID,
        model_arn=CLAUDE_MODEL_ARN,
        judge_model_arns=[CLAUDE_MODEL_ARN, LLAMA_JUDGE_ARN]
    )