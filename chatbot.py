import os
import time
from typing import Dict, List, Tuple
from langchain.vectorstores import Chroma
from langchain.prompts import PromptTemplate
from langchain.embeddings import HuggingFaceEmbeddings
from answer_qwen import sweetlens_answer_qwen
from flask import Flask, request, jsonify, render_template  
from flask_cors import CORS
import requests

app = Flask(__name__, template_folder="templates")
CORS(app)

embeddings = HuggingFaceEmbeddings(
    model_name="VoVanPhuc/sup-SimCSE-VietNamese-phobert-base"
)

#create vector store
vectorstore = Chroma(
    collection_name="sweetlens",
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

SYSTEM_PROMPT  = """
Bạn là trợ lý AI của SweetLens.
Bạn CHỈ được dùng nội dung từ NGỮ CẢNH.
Nếu không có thông tin liên quan, trả lời:
"Thông tin này chưa có trong hệ thống."

Quy tắc:
- TRẢ LỜI NGẮN: chỉ 1–2 câu
- KHÔNG được bịa thêm
- KHÔNG mở rộng hội thoại
- KHÔNG dùng emoji
- KHÔNG quảng cáo
"""

# Gọi llama.cpp server
LLAMACPP_API = "http://localhost:8000/v1/chat/completions"  # Hàm này có được là do chạy server llama.cpp trong terminal

def call_llama(system_prompt: str, user_prompt: str) -> str:
    try:
        response = requests.post(
            LLAMACPP_API,
            json={
                "model": "sweetlens_Q4_K_M",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": 0.1,
                "top_k": 18,
                "top_p": 0.9,
                "repeat_penalty": 1.2,
                "max_tokens": 128,
                # "stop": ["\n\n", "<|im_end|>", "<|im_start|>"]
            },
            timeout=60
        )
        return response.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Lỗi gọi LLM: {str(e)}"


# ===== API endpoint =====
# 👉 UI trang chủ
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    start = time.time()
    question = request.json.get("question", "")
    # ========== gọi RAG ==========
    final_answer = sweetlens_answer_qwen(
        question=question,
        retriever=retriever,
        system_prompt=SYSTEM_PROMPT,
        llm=call_llama   # dùng llama.cpp
    )
    duration = round(time.time() - start, 3)
    return jsonify({
        "answer": final_answer,
        "time": duration
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

# ===== Start server =====
if __name__ == "__main__":
    app.run(port=7000, debug=False, use_reloader=False)