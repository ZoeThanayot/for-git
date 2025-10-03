import streamlit as st
import boto3
import os
from datetime import datetime
import json
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.utils.config import Config, EXAMPLE_QUESTIONS

# Initialize configuration
config = Config()
config.create_directories()

# ตั้งค่าหน้า Streamlit
st.set_page_config(
    page_title="AWS Bedrock KB Q&A with Advanced Rerank",
    page_icon="🤖",
    layout="wide"
)

# CSS สำหรับปรับแต่ง UI
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #FF9900;
        text-align: center;
        margin-bottom: 2rem;
    }
    .question-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .answer-box {
        background-color: #e8f4f8;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 4px solid #1f77b4;
    }
    .source-box {
        background-color: #fff4e6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    .rerank-badge {
        background-color: #10a37f;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 5px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .score-badge {
        background-color: #6366f1;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 5px;
        font-size: 0.8rem;
        margin-left: 0.5rem;
    }
    .file-badge {
        background-color: #f59e0b;
        color: white;
        padding: 0.2rem 0.5rem;
        border-radius: 5px;
        font-size: 0.75rem;
        margin-left: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# ฟังก์ชันเชื่อมต่อ AWS Bedrock
@st.cache_resource
def init_bedrock_clients(access_key, secret_key, region):
    """สร้าง Bedrock clients สำหรับ KB และ Rerank"""
    try:
        session = boto3.Session(
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region
        )
        kb_client = session.client("bedrock-agent-runtime")
        rerank_client = session.client("bedrock-runtime")
        return kb_client, rerank_client, None
    except Exception as e:
        return None, None, str(e)

def translate_to_english(client, thai_text, model_arn):
    """แปลคำถามภาษาไทยเป็นภาษาอังกฤษสำหรับการค้นหา"""
    try:
        # ตรวจสอบว่าเป็นภาษาไทยหรือไม่
        has_thai = any('\u0e00' <= char <= '\u0e7f' for char in thai_text)
        
        if not has_thai:
            # ถ้าไม่มีภาษาไทย ส่งกลับเหมือนเดิม
            return thai_text, False
        
        # ใช้ Claude แปลเป็นภาษาอังกฤษ
        prompt = f"""Translate the following Thai question to English. Keep technical terms and maintain the meaning precisely. Return ONLY the English translation, nothing else.

Thai question: {thai_text}

English translation:"""

        # เรียก Claude ผ่าน Bedrock
        runtime_client = boto3.client(
            'bedrock-runtime',
            aws_access_key_id=st.session_state.get('aws_access_key'),
            aws_secret_access_key=st.session_state.get('aws_secret_key'),
            region_name=st.session_state.get('aws_region', 'us-east-1')
        )
        
        # Extract model ID from ARN
        model_id = model_arn.split('/')[-1]
        
        request_body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 500,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        }
        
        response = runtime_client.invoke_model(
            modelId=model_id,
            body=json.dumps(request_body)
        )
        
        response_body = json.loads(response['body'].read())
        english_question = response_body['content'][0]['text'].strip()
        
        return english_question, True
        
    except Exception as e:
        st.warning(f"⚠️ ไม่สามารถแปลอัตโนมัติได้: {str(e)}")
        return thai_text, False

def generate_query_variations(original_query, english_query=None):
    """สร้าง query variations - รองรับทั้งภาษาไทยและอังกฤษ"""
    variations = [original_query]
    
    # ถ้ามีคำถามภาษาอังกฤษ (แปลมาจากไทย) ให้เพิ่มเข้าไป
    if english_query and english_query != original_query:
        variations.append(english_query)
        # เพิ่ม variations ของภาษาอังกฤษ
        variations.extend([
            f"{english_query} process steps",
            f"{english_query} method procedure",
            f"{english_query} details information"
        ])
    
    # ถ้าเป็นภาษาไทย เพิ่ม variations ภาษาไทย
    has_thai = any('\u0e00' <= char <= '\u0e7f' for char in original_query)
    if has_thai:
        variations.extend([
            f"{original_query} ขั้นตอน กระบวนการ",
            f"{original_query} วิธีการ แนวทาง",
            f"{original_query} รายละเอียด ข้อมูล"
        ])
    
    return variations

def retrieve_from_kb_advanced(client, question, kb_id, max_results=50, use_hybrid=False, english_question=None):
    """ดึงข้อมูลจาก Knowledge Base แบบ Advanced - รองรับไฟล์หลายส่วน + แปลภาษา"""
    all_results = []
    seen_contents = set()  # เก็บ content ที่เจอแล้ว เพื่อไม่ให้ซ้ำ
    
    queries = generate_query_variations(question, english_question) if use_hybrid else [question]
    
    # ถ้ามี english_question และไม่ได้ใช้ hybrid ก็ให้ค้นหาทั้งสองภาษา
    if english_question and not use_hybrid and english_question != question:
        queries = [english_question, question]
    
    for query in queries:
        try:
            response = client.retrieve(
                knowledgeBaseId=kb_id.strip(),
                retrievalQuery={"text": query},
                retrievalConfiguration={
                    "vectorSearchConfiguration": {
                        "numberOfResults": max_results,
                        "overrideSearchType": "HYBRID"
                    }
                }
            )
            
            for result in response.get("retrievalResults", []):
                content = result.get("content", {}).get("text", "")
                
                # เช็คว่าเป็น content ซ้ำหรือไม่
                content_hash = hash(content)
                if content_hash in seen_contents:
                    continue
                
                seen_contents.add(content_hash)
                
                # ดึงชื่อไฟล์
                location = result.get("location", {})
                filename = "Unknown"
                if "s3Location" in location:
                    uri = location["s3Location"].get("uri", "")
                    filename = uri.split("/")[-1] if uri else "Unknown"
                
                all_results.append({
                    "content": content,
                    "score": result.get("score", 0),
                    "location": location,
                    "kb_id": kb_id,
                    "metadata": result.get("metadata", {}),
                    "filename": filename,
                    "query_used": query
                })
                
        except Exception as e:
            st.warning(f"⚠️ ข้อผิดพลาดในการค้นหา: {str(e)}")
            continue
    
    # เรียงตาม score
    all_results.sort(key=lambda x: x["score"], reverse=True)
    
    return all_results

def rerank_with_cohere(client, query, documents, top_n=10, region="us-east-1"):
    """Rerank ด้วย Cohere Rerank 3.5 - ปรับปรุงให้เหมาะกับข้อมูลหลายไฟล์"""
    try:
        model_id = "cohere.rerank-v3-5:0"
        
        # เตรียม documents เป็น array of strings (ตาม AWS Bedrock format)
        docs_for_rerank = []
        for doc in documents:
            if doc["content"]:
                # เพิ่ม context จากชื่อไฟล์
                text_with_context = f"[File: {doc['filename']}]\n{doc['content']}"
                docs_for_rerank.append(text_with_context)
        
        if not docs_for_rerank:
            return documents[:top_n]
        
        # Request body ตาม AWS Bedrock Cohere format
        body = {
            "query": query,
            "documents": docs_for_rerank,
            "top_n": min(top_n, len(docs_for_rerank)),
            "api_version": 2
        }
        
        response = client.invoke_model(
            modelId=model_id,
            body=json.dumps(body)
        )
        
        response_body = json.loads(response["body"].read())
        
        # จัดเรียงผลลัพธ์
        reranked_results = []
        for result in response_body.get("results", []):
            index = result["index"]
            rerank_score = result["relevance_score"]
            
            doc = documents[index].copy()
            doc["rerank_score"] = rerank_score
            doc["original_score"] = doc["score"]
            reranked_results.append(doc)
        
        return reranked_results
        
    except Exception as e:
        st.error(f"❌ Rerank error: {str(e)}")
        # Fallback: ใช้ original scores
        return sorted(documents, key=lambda x: x["score"], reverse=True)[:top_n]

def merge_related_chunks(documents, similarity_threshold=0.7):
    """รวม chunks ที่เกี่ยวข้องกันจากไฟล์เดียวกัน"""
    merged_docs = []
    grouped_by_file = {}
    
    # จัดกลุ่มตามไฟล์
    for doc in documents:
        filename = doc["filename"]
        if filename not in grouped_by_file:
            grouped_by_file[filename] = []
        grouped_by_file[filename].append(doc)
    
    # รวม chunks จากแต่ละไฟล์
    for filename, chunks in grouped_by_file.items():
        if len(chunks) > 1:
            # เรียงตาม rerank_score
            chunks.sort(key=lambda x: x.get("rerank_score", x["score"]), reverse=True)
            
            # รวม content โดยเอา top chunks
            merged_content = "\n\n---\n\n".join([
                f"[ส่วนที่ {i+1}]\n{chunk['content']}" 
                for i, chunk in enumerate(chunks[:3])  # รวมแค่ 3 chunks แรก
            ])
            
            # สร้าง merged document
            merged_doc = chunks[0].copy()
            merged_doc["content"] = merged_content
            merged_doc["merged_chunks_count"] = len(chunks[:3])
            merged_docs.append(merged_doc)
        else:
            merged_docs.append(chunks[0])
    
    return merged_docs

def generate_answer_with_context(client, question, reranked_docs, model_arn, kb_id):
    """สร้างคำตอบด้วย context ที่รวมจากหลายส่วน - รองรับเอกสารภาษาอังกฤษตอบเป็นภาษาไทย"""
    try:
        # รวม context จาก documents
        context_parts = []
        for i, doc in enumerate(reranked_docs[:5], 1):
            context_parts.append(
                f"[เอกสารที่ {i} - ไฟล์: {doc['filename']}]\n{doc['content']}"
            )
        
        context = "\n\n".join(context_parts)
        
        # สร้าง prompt สำหรับเอกสารภาษาอังกฤษ ตอบเป็นภาษาไทย
        enhanced_question = f"""คุณเป็น AI ผู้เชี่ยวชาญที่จะตอบคำถามเป็นภาษาไทยโดยอิงจากเอกสารที่ให้มา (เอกสารอาจเป็นภาษาอังกฤษ)

คำถาม: {question}

เอกสารอ้างอิง (ภาษาอังกฤษ):
{context}

คำแนะนำสำหรับการตอบ:
1. **ตอบเป็นภาษาไทยเท่านั้น** แม้เอกสารจะเป็นภาษาอังกฤษ
2. แปลและอธิบายข้อมูลจากเอกสารให้เข้าใจง่าย ใช้ภาษาไทยที่เป็นธรรมชาติ
3. ถ้ามีศัพท์เทคนิคภาษาอังกฤษ ให้แปลเป็นไทยและใส่คำศัพท์อังกฤษในวงเล็บ เช่น "การบด (milling)"
4. รวบรวมข้อมูลจากทุกเอกสารที่เกี่ยวข้องและนำเสนอเป็นขั้นตอนหรือหัวข้อที่เป็นระบบ
5. ถ้าข้อมูลกระจายอยู่หลายส่วน ให้สรุปและจัดเรียงให้ครบถ้วน
6. ระบุว่าข้อมูลมาจากไฟล์ไหนบ้าง (ถ้ามีหลายไฟล์)
7. ถ้าข้อมูลไม่เพียงพอหรือไม่มีในเอกสาร ให้บอกอย่างชัดเจนเป็นภาษาไทย

โปรดตอบเป็นภาษาไทยที่ชัดเจน เข้าใจง่าย และครบถ้วน"""

        # เรียกใช้ retrieve_and_generate
        response = client.retrieve_and_generate(
            input={"text": enhanced_question},
            retrieveAndGenerateConfiguration={
                "type": "KNOWLEDGE_BASE",
                "knowledgeBaseConfiguration": {
                    "knowledgeBaseId": kb_id,
                    "modelArn": model_arn,
                    "retrievalConfiguration": {
                        "vectorSearchConfiguration": {
                            "numberOfResults": 10
                        }
                    }
                }
            }
        )
        
        return response.get("output", {}).get("text", "ไม่สามารถสร้างคำตอบได้")
        
    except Exception as e:
        return f"เกิดข้อผิดพลาด: {str(e)}"

# ===== UI หลัก =====
st.markdown('<h1 class="main-header">🤖 Advanced KB Q&A with Cohere Rerank 3.5</h1>', unsafe_allow_html=True)
st.caption("🎯 เอกสารภาษาอังกฤษ → ตอบภาษาไทย | รองรับไฟล์ขนาดใหญ่แบ่งเป็นหลายส่วน")

# Sidebar
with st.sidebar:
    st.header("⚙️ การตั้งค่า AWS")
    
    # Use environment variables for AWS credentials (more secure)
    aws_access_key = st.text_input(
        "AWS Access Key",
        value=config.AWS_ACCESS_KEY_ID or "",
        type="password",
        help="ใส่ AWS Access Key ของคุณ หรือตั้งค่าใน environment variable AWS_ACCESS_KEY_ID"
    )
    
    aws_secret_key = st.text_input(
        "AWS Secret Key",
        value=config.AWS_SECRET_ACCESS_KEY or "",
        type="password",
        help="ใส่ AWS Secret Key ของคุณ หรือตั้งค่าใน environment variable AWS_SECRET_ACCESS_KEY"
    )
    
    aws_region = st.text_input(
        "AWS Region",
        value=config.AWS_REGION,
        help="Region ที่ใช้งาน Bedrock หรือตั้งค่าใน environment variable AWS_REGION"
    )
    
    st.divider()
    
    st.subheader("📚 Knowledge Base")
    kb_id = st.text_input(
        "Knowledge Base ID",
        value=config.BEDROCK_KB_ID if config.BEDROCK_KB_ID != "YOUR_KB_ID_HERE" else "",
        help="ใส่ KB ID ที่มีไฟล์หลายส่วน หรือตั้งค่าใน environment variable BEDROCK_KB_ID"
    )
    
    st.divider()
    
    st.subheader("🎯 Advanced Retrieval Settings")
    
    use_auto_translate = st.checkbox(
        "🌐 แปลคำถามไทยเป็นอังกฤษอัตโนมัติ",
        value=True,
        help="แปลคำถามภาษาไทยเป็นอังกฤษก่อนค้นหา เพื่อความแม่นยำสูงสุด"
    )
    
    use_hybrid_search = st.checkbox(
        "เปิดใช้ Hybrid Search",
        value=True,
        help="ค้นหาด้วย query หลายรูปแบบเพื่อครอบคลุมข้อมูลที่กระจาย"
    )
    
    max_retrieve = st.slider(
        "จำนวนเอกสารที่ดึงมา (Chunks)",
        min_value=20,
        max_value=100,
        value=50,
        step=10,
        help="เพิ่มจำนวนเพื่อครอบคลุมข้อมูลจากหลายไฟล์"
    )
    
    use_rerank = st.checkbox(
        "เปิดใช้ Cohere Rerank 3.5",
        value=True,
        help="กรองเอาเฉพาะข้อมูลที่เกี่ยวข้องจริงๆ"
    )
    
    top_n_rerank = st.slider(
        "Top N หลัง Rerank",
        min_value=5,
        max_value=20,
        value=10,
        help="จำนวนเอกสารที่ต้องการหลัง rerank"
    )
    
    merge_chunks = st.checkbox(
        "รวม Chunks จากไฟล์เดียวกัน",
        value=True,
        help="รวมข้อมูลที่เกี่ยวข้องจากไฟล์เดียวกันเข้าด้วยกัน"
    )
    
    st.divider()
    
    model_id = st.selectbox(
        "Claude Model",
        options=config.AVAILABLE_MODELS,
        index=0
    )
    
    st.divider()
    
    if aws_access_key and aws_secret_key and kb_id:
        st.success("✅ พร้อมใช้งาน")
        st.info(f"📁 จำนวนไฟล์ที่รองรับ: 10+ ไฟล์")
    else:
        st.warning("⚠️ กรุณาใส่ข้อมูลให้ครบ")

# พื้นที่หลัก
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("💬 ถามคำถาม")
    
    example_questions = EXAMPLE_QUESTIONS["Thai"] + EXAMPLE_QUESTIONS["English"]
    
    selected_example = st.selectbox(
        "เลือกคำถามตัวอย่าง",
        [""] + example_questions
    )
    
    question = st.text_area(
        "คำถามของคุณ:",
        value=selected_example if selected_example else "",
        height=100,
        placeholder="พิมพ์คำถามภาษาไทยหรืออังกฤษ (AI จะตอบเป็นภาษาไทยเสมอ)..."
    )
    
    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        ask_button = st.button("🚀 ถาม", type="primary", use_container_width=True)
    with col_btn2:
        clear_button = st.button("🗑️ ล้าง", use_container_width=True)

with col2:
    st.subheader("📊 สถิติ")
    if "question_count" not in st.session_state:
        st.session_state.question_count = 0
    if "total_chunks_retrieved" not in st.session_state:
        st.session_state.total_chunks_retrieved = 0
    if "unique_files_found" not in st.session_state:
        st.session_state.unique_files_found = 0
    
    st.metric("คำถามทั้งหมด", st.session_state.question_count)
    st.metric("Chunks ที่ดึงมา", st.session_state.total_chunks_retrieved)
    st.metric("ไฟล์ที่พบ", st.session_state.unique_files_found)
    
    st.info("🇹🇭 AI ตอบภาษาไทย\n🇬🇧 เอกสารภาษาอังกฤษ")

if clear_button:
    st.rerun()

if ask_button and question:
    if not aws_access_key or not aws_secret_key or not kb_id:
        st.error("❌ กรุณาใส่ข้อมูลให้ครบถ้วน")
    else:
        # เก็บ credentials ใน session state สำหรับการแปลภาษา
        st.session_state['aws_access_key'] = aws_access_key
        st.session_state['aws_secret_key'] = aws_secret_key
        st.session_state['aws_region'] = aws_region
        
        model_arn = f"arn:aws:bedrock:{aws_region}::foundation-model/{model_id}"
        
        kb_client, rerank_client, error = init_bedrock_clients(
            aws_access_key, aws_secret_key, aws_region
        )
        
        if error:
            st.error(f"❌ ไม่สามารถเชื่อมต่อ AWS ได้: {error}")
        else:
            # Step 0: แปลคำถามเป็นภาษาอังกฤษ (ถ้าเป็นภาษาไทย)
            english_question = None
            if use_auto_translate:
                with st.spinner("🌐 กำลังแปลคำถามเป็นภาษาอังกฤษ..."):
                    english_question, was_translated = translate_to_english(
                        kb_client, question, model_arn
                    )
                    if was_translated:
                        st.info(f"🔄 คำถามภาษาอังกฤษ: **{english_question}**")
            
            # Step 1: Retrieve
            search_query = english_question if english_question else question
            with st.spinner(f"🔍 กำลังค้นหาจาก Knowledge Base (รองรับ 10+ ไฟล์)..."):
                retrieved_docs = retrieve_from_kb_advanced(
                    kb_client, question, kb_id, max_retrieve, use_hybrid_search, english_question
                )
            
            if not retrieved_docs:
                st.error("❌ ไม่พบเอกสารที่เกี่ยวข้อง")
            else:
                # นับจำนวนไฟล์ที่พบ
                unique_files = set(doc["filename"] for doc in retrieved_docs)
                
                st.success(f"✅ พบ {len(retrieved_docs)} chunks จาก {len(unique_files)} ไฟล์")
                
                st.session_state.total_chunks_retrieved = len(retrieved_docs)
                st.session_state.unique_files_found = len(unique_files)
                
                # แสดงไฟล์ที่พบ
                with st.expander(f"📁 ไฟล์ที่พบ ({len(unique_files)} ไฟล์)"):
                    for i, filename in enumerate(sorted(unique_files), 1):
                        count = sum(1 for doc in retrieved_docs if doc["filename"] == filename)
                        st.text(f"{i}. {filename} ({count} chunks)")
                
                # Step 2: Rerank
                if use_rerank:
                    with st.spinner("🎯 กำลัง Rerank ด้วย Cohere 3.5..."):
                        final_docs = rerank_with_cohere(
                            rerank_client, search_query, retrieved_docs, top_n_rerank, aws_region
                        )
                    st.success(f"✅ Rerank เสร็จสิ้น - เลือก Top {len(final_docs)}")
                else:
                    final_docs = sorted(retrieved_docs, key=lambda x: x["score"], reverse=True)[:top_n_rerank]
                
                # Step 3: Merge chunks (ถ้าเปิดใช้)
                if merge_chunks and len(final_docs) > 1:
                    with st.spinner("🔗 กำลังรวม chunks จากไฟล์เดียวกัน..."):
                        final_docs = merge_related_chunks(final_docs)
                    st.info(f"ℹ️ รวมข้อมูลแล้ว - เหลือ {len(final_docs)} เอกสาร")
                
                # Step 4: Generate Answer
                with st.spinner("💭 กำลังสร้างคำตอบจากทุกไฟล์ที่เกี่ยวข้อง..."):
                    answer = generate_answer_with_context(
                        kb_client, question, final_docs, model_arn, kb_id
                    )
                
                st.session_state.question_count += 1
                
                # แสดงผลลัพธ์
                st.markdown('<div class="question-box">', unsafe_allow_html=True)
                st.markdown(f"**❓ คำถาม:** {question}")
                st.markdown('</div>', unsafe_allow_html=True)
                
                st.markdown('<div class="answer-box">', unsafe_allow_html=True)
                st.markdown("**💡 คำตอบ:**")
                st.markdown(answer)
                st.markdown('</div>', unsafe_allow_html=True)
                
                # แสดงเอกสารอ้างอิง
                st.markdown("---")
                st.subheader("📚 เอกสารอ้างอิง")
                
                badges_html = ""
                if use_rerank:
                    badges_html += '<span class="rerank-badge">✨ RERANKED WITH COHERE 3.5</span> '
                if use_hybrid_search:
                    badges_html += '<span class="rerank-badge" style="background-color: #8b5cf6;">🔍 HYBRID SEARCH</span> '
                if merge_chunks:
                    badges_html += '<span class="rerank-badge" style="background-color: #ec4899;">🔗 MERGED CHUNKS</span>'
                if use_auto_translate and english_question:
                    badges_html += '<span class="rerank-badge" style="background-color: #f59e0b;">🌐 AUTO TRANSLATED</span>'
                
                st.markdown(badges_html, unsafe_allow_html=True)
                st.caption(f"จาก {len(unique_files)} ไฟล์, {len(retrieved_docs)} chunks → {len(final_docs)} เอกสารสุดท้าย")
                
                for idx, doc in enumerate(final_docs, 1):
                    filename = doc["filename"]
                    
                    score_html = ""
                    if use_rerank and "rerank_score" in doc:
                        score_html = f'<span class="score-badge">Rerank: {doc["rerank_score"]:.3f}</span>'
                    score_html += f'<span class="score-badge" style="background-color: #94a3b8;">Original: {doc.get("original_score", doc["score"]):.3f}</span>'
                    
                    if "merged_chunks_count" in doc:
                        score_html += f'<span class="file-badge">Merged: {doc["merged_chunks_count"]} chunks</span>'
                    
                    with st.expander(f"📄 {idx}. {filename} {score_html}", expanded=(idx <= 3)):
                        st.markdown(f"**KB ID:** `{doc['kb_id']}`")
                        
                        uri = "N/A"
                        if "s3Location" in doc.get("location", {}):
                            uri = doc["location"]["s3Location"].get("uri", "N/A")
                        st.markdown(f"**URI:** `{uri}`")
                        
                        if use_rerank and "rerank_score" in doc:
                            col_s1, col_s2 = st.columns(2)
                            with col_s1:
                                st.metric("Rerank Score", f"{doc['rerank_score']:.4f}")
                            with col_s2:
                                st.metric("Original Score", f"{doc.get('original_score', doc['score']):.4f}")
                        
                        st.markdown("**เนื้อหา:**")
                        st.text_area(
                            "Content",
                            value=doc['content'][:1000] + "..." if len(doc['content']) > 1000 else doc['content'],
                            height=200,
                            key=f"content_{idx}",
                            label_visibility="collapsed"
                        )
                
                # Download
                download_content = f"""คำถาม: {question}
{f"คำถามภาษาอังกฤษ: {english_question}" if english_question else ""}

คำตอบ: {answer}

สถิติการค้นหา:
- จำนวน chunks ที่ดึงมา: {len(retrieved_docs)}
- จำนวนไฟล์ที่พบ: {len(unique_files)}
- เอกสารสุดท้าย: {len(final_docs)}
- ใช้ Rerank: {'Yes' if use_rerank else 'No'}
- ใช้ Hybrid Search: {'Yes' if use_hybrid_search else 'No'}
- รวม Chunks: {'Yes' if merge_chunks else 'No'}
- แปลอัตโนมัติ: {'Yes' if use_auto_translate and english_question else 'No'}

ไฟล์ที่พบ:
"""
                for filename in sorted(unique_files):
                    download_content += f"- {filename}\n"
                
                download_content += f"\n\nเวลา: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                
                st.download_button(
                    label="💾 ดาวน์โหลดรายงานฉบับเต็ม",
                    data=download_content,
                    file_name=f"kb_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain"
                )

# Footer
st.markdown("---")
st.caption("🔐 ออกแบบสำหรับ Knowledge Base ที่มีไฟล์ขนาดใหญ่แบ่งเป็น 10+ ส่วน | 🌐 รองรับเอกสารภาษาอังกฤษ ตอบภาษาไทย | Powered by AWS Bedrock + Cohere Rerank 3.5")