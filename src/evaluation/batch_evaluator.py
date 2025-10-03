"""
Batch Testing Script for Sugar Factory Operational Questions
Tests RAG pipeline with comprehensive set of questions from G3 Sugar KMYES2025
"""

import os
import json
from datetime import datetime
from typing import List, Dict
import pandas as pd

# Import from the performance module
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.evaluation.performance_tracker import (
    run_rag_pipeline_with_metrics,
    print_performance_summary,
    run_benchmark
)
from src.core.rag_pipeline import init_bedrock_clients


# Define test questions organized by category
SUGAR_FACTORY_QUESTIONS = {
    "ลูกหีบ (Milling)": [
        "การบีบสกัดน้ำอ้อยแบบแห้งและเปียกต่างกันอย่างไร และมีผลต่อการสูญเสียน้ำตาลอย่างไร?",
        "ค่าบริกซ์ของน้ำอ้อยลูกหีบชุดสุดท้ายควรอยู่ที่เท่าไรเพื่อควบคุมการสูญเสียน้ำตาลให้น้อยที่สุด?",
        "ถ้าค่าบริกซ์สูงเกินไป จะส่งผลต่อกระบวนการผลิตอย่างไรบ้าง?",
        "การพรมน้ำร้อนที่อุณหภูมิสูงเกินไปมีผลเสียอะไรต่อการทำงานของลูกหีบบ้าง?",
        "การตั้งลูกหีบไม่เหมาะสมจะส่งผลต่อการสูญเสียน้ำตาลในรูปแบบใด?",
        "สาเหตุหลักของการสลายตัวของน้ำตาลซูโครสในแผนกลูกหีบมีอะไรบ้าง และเราจะสังเกตได้อย่างไร?",
        "การทำความสะอาดเครื่องจักรในแผนกลูกหีบมีผลต่อการลดการสูญเสียน้ำตาลอย่างไร?",
        "การตรวจสอบค่าบริกซ์ด้วย Handy Refractometer ควรทำบ่อยแค่ไหน และมีประโยชน์อย่างไร?",
        "ถ้ากากอ้อยมีความชื้นสูง จะส่งผลต่อคุณภาพของน้ำอ้อยและการผลิตน้ำตาลอย่างไร?",
        "การบันทึกข้อมูลการทำงาน เช่น RPM, ความดัน, ระยะยกของลูกหีบ มีความสำคัญอย่างไรต่อการควบคุมคุณภาพการผลิต?",
        "Field Trash คืออะไร และมีผลต่อการสูญเสียน้ำตาลอย่างไร",
        "วิธีการเก็บตัวอย่าง Field Trash เพื่อวิเคราะห์คุณภาพควรทำอย่างไร?",
        "ค่าร้อยละของ Trash ที่ติดมากับอ้อยควรอยู่ในช่วงเท่าใดจึงถือว่าอ้อยสะอาด?",
        "สาร Dextran เกิดจากอะไร และมีผลเสียต่อกระบวนการผลิตอย่างไร?",
        "เราจะสังเกตได้อย่างไรว่าอ้อยที่เข้าหีบมีสาร Dextran สูง?",
    ],
    
    "หม้อต้ม (Evaporator)": [
        "การควบคุมการใช้ไอในหม้อต้มและฮีตเตอร์ควรทำอย่างไรเพื่อให้ประหยัดพลังงานสูงสุด?",
        "ค่าความดันและอุณหภูมิของไอที่ใช้ในหม้อเคี่ยวควรอยู่ในช่วงใดเพื่อให้การระเหยมีประสิทธิภาพ?",
        "การ Bleed ไอจากหม้อต้มชุดต่าง ๆ มีผลต่อการประหยัดพลังงานอย่างไร?",
        "การควบคุมระดับน้ำอ้อยในหม้อต้มมีผลต่อคุณภาพน้ำเชื่อมอย่างไร?",
        "การตรวจสอบค่าความข้น (Bx) ของน้ำเชื่อมในแต่ละหม้อมีความสำคัญอย่างไรต่อการเคี่ยว?",
        "ตรวจสอบระดับน้ำเชื่อมในแต่ละ Body ของ Evaporator อย่างไร และควรอยู่ในระดับใด?",
        "หากพบว่าแรงดันไอใน Evaporator ต่ำกว่าปกติ คุณจะตรวจสอบจุดใดก่อน?",
        "อุณหภูมิของน้ำเชื่อมที่ออกจาก Evaporator ควรอยู่ที่เท่าไร และคุณตรวจสอบจากจุดใด?",
        "หากพบว่า Brix ของ Syrup ต่ำกว่าค่าควบคุม คุณจะตรวจสอบหรือปรับอะไรในระบบ Evaporator?",
        "เมื่อเกิดการสะสมของ Scale ใน Calandria คุณจะสังเกตจากอะไร และควรดำเนินการอย่างไร?",
    ],
    
    "หม้อเคี่ยว (Crystallizer)": [
        "ก่อนเริ่มเคี่ยวน้ำตาล ต้องตรวจสอบอะไรบ้างในขั้นตอน Pre-Start-Up Test ของหม้อเคี่ยว?",
        "การทำ Vacuum Trial ด้วยวิธี Hold Vacuum ต้องควบคุมค่า Vacuum อย่างไรภายใน 15 นาที?",
        "ค่าควบคุม Brix และ Crystal Content ของ A-Mass ที่ดีควรอยู่ที่เท่าไร?",
        "การเติม Slurry Seed ควรทำในช่วง Supersaturation Zone ใด และมีค่า SC เท่าไร?",
        "หากพบเม็ดฝ้าใน Seed หรือ Mass ควรดำเนินการอย่างไรเพื่อแก้ไข?",
        "Purity Drop คืออะไร และมีวิธีคำนวณอย่างไรในหม้อเคี่ยว A-Mass?",
        "หากขนาดผลึกน้ำตาลเล็กกว่าค่าควบคุม ควรปรับกระบวนการเคี่ยวอย่างไร?",
        "Jet Condenser และ Barometric Condenser มีหลักการทำงานต่างกันอย่างไร และใช้ในสถานการณ์ใด?",
    ],
    
    "CVP และการปั้นน้ำตาล": [
        "ถ้าพบเม็ดฝ้า (Fine Grain) ใน Cell 1 ของ CVP ควรตรวจสอบและแก้ไขอย่างไร?",
        "หากแมสควิทที่ออกจาก Cell สุดท้ายมีเม็ดฝ้าจำนวนมากจะต้องทำขั้นตอนใดเพื่อตรวจสอบสาเหตุ?",
        "เมื่อพบเม็ดฝ้าทุก Cell ใน CVP ควรปรับแรงดันไอสตีมและปริมาณเชื้อ Seed อย่างไร?",
        "ถ้าค่า Brix ของแมสควิทต่ำกว่ากำหนด สาเหตุที่เป็นไปได้มีอะไรบ้าง และควรแก้ไขอย่างไร?",
        "ถ้าหม้อ CVP เดือดไม่ดีแม้เปิด jigger steam แล้ว ควรทำอย่างไรต่อไป?",
        "ถ้าคริสตัลน้ำตาลมีขนาดไม่สม่ำเสมอ สาเหตุอาจเกิดจากอะไรและจะแก้ไขอย่างไร?",
        "ถ้าคริสตัลจับตัวเป็นก้อนใหญ่ (Agglomeration) คุณจะปรับขั้นตอนใด?",
        "ถ้าน้ำตาลหลังปั้นมีความชื้นสูงเกินมาตรฐาน คุณจะปรับปรุงขั้นตอนใด?",
        "ถ้าอุณหภูมิในกระทะปั้นสูงเกินไป จะเกิดผลเสียอะไรและควรแก้ไขอย่างไร?",
        "ถ้าพบสิ่งแปลกปลอมในน้ำตาลระหว่างปั้น คุณจะจัดการอย่างไร?",
    ],
    
    "คุณภาพและการควบคุม": [
        "การพรมน้ำร้อนบนกากอ้อยมีผลต่อการลดความชื้นและการควบคุมแบคทีเรียอย่างไร?",
        "ค่าความเป็นกรด-ด่าง (pH) ของน้ำอ้อยที่เหมาะสมก่อนเข้าหีบควรอยู่ในช่วงใด?",
        "ถ้า pH ของน้ำอ้อยต่ำกว่า 5.2 ควรดำเนินการอย่างไร?",
        "Boiling House Performance (BHP) คืออะไร และมีความสำคัญต่อการประเมินประสิทธิภาพการผลิตอย่างไร?",
        "การบูดเน่าในโรงงานน้ำตาลสามารถเกิดขึ้นในขั้นตอนใดบ้างของกระบวนการผลิต?",
        "จุลชีพชนิดใดที่เป็นสาเหตุหลักของการเกิดสาร Dextran และมีผลเสียอย่างไรต่อระบบการผลิต?",
        "การใช้ Biocide ในระบบน้ำอ้อยมีวัตถุประสงค์เพื่ออะไร และควรใช้ในปริมาณเท่าใด?",
        "การตรวจสอบค่า Purity Drop ระหว่าง First Juice กับ Mixed Juice มีความสำคัญอย่างไร?",
        "ค่าความบริสุทธิ์ของน้ำอ้อยรวม (Mixed Juice Purity) ควรอยู่ที่เท่าใด และมีผลต่อคุณภาพน้ำตาลอย่างไร?",
        "ค่าความชื้นของกากอ้อยมีผลต่อการเผาไหม้ในหม้อไอน้ำอย่างไร และควรควบคุมให้อยู่ในช่วงใด?",
    ]
}


def create_flat_question_list() -> List[Dict]:
    """Create a flat list of questions with metadata"""
    questions = []
    for category, question_list in SUGAR_FACTORY_QUESTIONS.items():
        for q in question_list:
            questions.append({
                "question": q,
                "category": category,
                "language": "Thai"
            })
    return questions


def run_comprehensive_test(
    kb_client,
    runtime_client,
    kb_id: str,
    model_arn: str,
    judge_model_arns: List[str],
    max_questions: int = None,
    save_individual: bool = True
) -> pd.DataFrame:
    """
    Run comprehensive test on all sugar factory questions
    
    Args:
        max_questions: Limit number of questions (None for all)
        save_individual: Save individual results to JSON files
    """
    questions = create_flat_question_list()
    
    if max_questions:
        questions = questions[:max_questions]
    
    print("\n" + "="*70)
    print("🏭 SUGAR FACTORY RAG COMPREHENSIVE TEST")
    print("="*70)
    print(f"Total Questions: {len(questions)}")
    print(f"Categories: {len(SUGAR_FACTORY_QUESTIONS)}")
    print(f"Judge Models: {len(judge_model_arns)}")
    print("="*70)
    
    all_results = []
    category_stats = {}
    
    for idx, q_data in enumerate(questions, 1):
        question = q_data["question"]
        category = q_data["category"]
        
        print(f"\n{'='*70}")
        print(f"Question {idx}/{len(questions)}")
        print(f"Category: {category}")
        print(f"{'='*70}")
        
        try:
            # Run RAG pipeline with metrics
            result = run_rag_pipeline_with_metrics(
                kb_client=kb_client,
                runtime_client=runtime_client,
                question=question,
                kb_id=kb_id,
                model_arn=model_arn,
                judge_model_arns=judge_model_arns,
                max_results=50,
                use_hybrid=True,
                top_n_rerank=10
            )
            
            # Add category metadata
            result["category"] = category
            result["question_id"] = idx
            
            # Print summary
            print_performance_summary(result)
            
            # Extract key metrics
            perf = result["performance"]
            eval_scores = {
                name: data.get("aggregate_score", None)
                for name, data in result["evaluations"].items()
            }
            
            row = {
                "question_id": idx,
                "category": category,
                "question": question[:100],
                "answer_length": len(result["answer"]),
                "total_time": perf["total_time"],
                "retrieval_time": perf["retrieval_time"],
                "generation_time": perf["generation_time"],
                "total_cost": perf["total_cost"],
                "total_tokens": perf["total_tokens"],
                "docs_retrieved": perf["num_docs_retrieved"],
                "docs_final": perf["num_docs_final"],
                **{f"score_{name}": score for name, score in eval_scores.items()},
                "avg_score": perf.get("aggregate_score")
            }
            
            all_results.append(row)
            
            # Update category stats
            if category not in category_stats:
                category_stats[category] = []
            category_stats[category].append(perf.get("aggregate_score"))
            
            # Save individual result
            if save_individual:
                filename = f"result_{idx:03d}_{category.replace(' ', '_')}.json"
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
            
        except Exception as e:
            print(f"\n❌ Error processing question {idx}: {str(e)}")
            continue
    
    # Create DataFrame
    df = pd.DataFrame(all_results)
    
    # Print final summary
    print("\n" + "="*70)
    print("📊 FINAL SUMMARY")
    print("="*70)
    
    if not df.empty:
        print("\n🎯 Overall Statistics:")
        print(f"   Total Questions Processed: {len(df)}")
        print(f"   Average Time per Question: {df['total_time'].mean():.2f}s")
        print(f"   Total Cost: ${df['total_cost'].sum():.4f}")
        print(f"   Average Quality Score: {df['avg_score'].mean():.2f}/10")
        
        print("\n📁 By Category:")
        category_summary = df.groupby('category').agg({
            'total_time': 'mean',
            'total_cost': 'sum',
            'avg_score': 'mean'
        }).round(2)
        print(category_summary)
        
        print("\n⚡ Performance Metrics:")
        print(f"   Fastest Query: {df['total_time'].min():.2f}s")
        print(f"   Slowest Query: {df['total_time'].max():.2f}s")
        print(f"   Best Score: {df['avg_score'].max():.2f}/10")
        print(f"   Worst Score: {df['avg_score'].min():.2f}/10")
        
        # Save comprehensive results
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        csv_file = f"sugar_factory_test_{timestamp}.csv"
        df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        print(f"\n💾 Results saved to: {csv_file}")
        
        # Save summary
        summary = {
            "test_date": timestamp,
            "total_questions": len(df),
            "categories": list(SUGAR_FACTORY_QUESTIONS.keys()),
            "overall_stats": {
                "avg_time": float(df['total_time'].mean()),
                "total_cost": float(df['total_cost'].sum()),
                "avg_score": float(df['avg_score'].mean())
            },
            "category_stats": category_summary.to_dict()
        }
        
        summary_file = f"test_summary_{timestamp}.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"💾 Summary saved to: {summary_file}")
    
    return df


def run_sample_test(
    kb_client,
    runtime_client,
    kb_id: str,
    model_arn: str,
    judge_model_arns: List[str],
    samples_per_category: int = 2
):
    """Run a smaller sample test with N questions from each category"""
    global SUGAR_FACTORY_QUESTIONS
    
    print("\n" + "="*70)
    print("🧪 SAMPLE TEST MODE")
    print("="*70)
    
    sample_questions = []
    for category, questions in SUGAR_FACTORY_QUESTIONS.items():
        # Take first N questions from each category
        for q in questions[:samples_per_category]:
            sample_questions.append({
                "question": q,
                "category": category
            })
    
    print(f"Testing {len(sample_questions)} questions ({samples_per_category} per category)")
    
    # Convert to format expected by run_comprehensive_test
    temp_dict = {}
    for item in sample_questions:
        cat = item["category"]
        if cat not in temp_dict:
            temp_dict[cat] = []
        temp_dict[cat].append(item["question"])
    
    # Temporarily replace global dict
    original = SUGAR_FACTORY_QUESTIONS
    SUGAR_FACTORY_QUESTIONS = temp_dict
    
    try:
        df = run_comprehensive_test(
            kb_client, runtime_client, kb_id,
            model_arn, judge_model_arns,
            save_individual=False
        )
    finally:
        SUGAR_FACTORY_QUESTIONS = original
    
    return df


if __name__ == "__main__":
    # Configuration - Use environment variables for security
    REGION = os.getenv("AWS_REGION", "us-east-1")
    KB_ID = os.getenv("BEDROCK_KB_ID", "YOUR_KB_ID_HERE")
    
    CLAUDE_MODEL_ARN = f"arn:aws:bedrock:{REGION}::foundation-model/anthropic.claude-3-5-sonnet-20240620-v1:0"
    LLAMA_JUDGE_ARN = f"arn:aws:bedrock:{REGION}::foundation-model/meta.llama3-8b-instruct-v1:0"
    
    # Initialize
    print("🚀 Initializing AWS Bedrock clients...")
    kb_client, runtime_client = init_bedrock_clients(REGION)
    
    # Choose test mode
    print("\n" + "="*70)
    print("Select Test Mode:")
    print("1. Sample Test (2 questions per category, ~12 total)")
    print("2. Full Test (All ~60 questions)")
    print("3. Custom (specify number of questions)")
    print("="*70)
    
    choice = input("Enter choice (1/2/3): ").strip()
    
    if choice == "1":
        # Sample test
        results_df = run_sample_test(
            kb_client=kb_client,
            runtime_client=runtime_client,
            kb_id=KB_ID,
            model_arn=CLAUDE_MODEL_ARN,
            judge_model_arns=[CLAUDE_MODEL_ARN, LLAMA_JUDGE_ARN],
            samples_per_category=2
        )
    elif choice == "2":
        # Full test
        results_df = run_comprehensive_test(
            kb_client=kb_client,
            runtime_client=runtime_client,
            kb_id=KB_ID,
            model_arn=CLAUDE_MODEL_ARN,
            judge_model_arns=[CLAUDE_MODEL_ARN, LLAMA_JUDGE_ARN]
        )
    elif choice == "3":
        # Custom
        n = int(input("How many questions? "))
        results_df = run_comprehensive_test(
            kb_client=kb_client,
            runtime_client=runtime_client,
            kb_id=KB_ID,
            model_arn=CLAUDE_MODEL_ARN,
            judge_model_arns=[CLAUDE_MODEL_ARN, LLAMA_JUDGE_ARN],
            max_questions=n
        )
    else:
        print("Invalid choice!")
    
    print("\n✅ Testing complete!")