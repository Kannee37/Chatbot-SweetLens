import re

def clean_output(text: str) -> str:
    """Làm sạch câu trả lời từ mô hình để loại bỏ tag, ký tự dư và khoảng trắng."""
    if not text:
        return ""
    # Xóa các tag special token (mô hình hay tự sinh)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<think>.*", "", text)
    tags_to_remove = [
        "<|eot_id|>",
        "<|end_of_text|>",
        "<|im_start|>",
        "<|im_end|>"
    ]
    for tag in tags_to_remove:
        text = text.replace(tag, "")
    # Bỏ toàn bộ dấu ngoặc kép thừa
    text = text.replace('"', "").replace("'", "")
    # Loại bỏ các khoảng trắng đầu/cuối
    text = text.strip()
    # Chuẩn hóa xuống 1 khoảng trắng
    text = re.sub(r"\s+", " ", text)
    return text


def sweetlens_answer_qwen(question, retriever, system_prompt: str, llm):
    # 1. lấy context từ RAG
    docs = retriever.get_relevant_documents(question)

    # gộp context lại ngắn gọn
    context = "\n".join(d.page_content for d in docs) if docs else "Không có thông tin liên quan."
    # print(context)

    # 2. tạo prompt
    user_prompt = f"NGỮ CẢNH:\n{context}\n\nCÂU HỎI:\n{question}".strip()

    # 3. chạy model
    raw = llm(system_prompt, user_prompt)

    # 4. Trả kết quả sạch
    # return result.strip()
    result = clean_output(raw)
    return result