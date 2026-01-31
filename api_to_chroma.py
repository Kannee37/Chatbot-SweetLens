import os
from dotenv import load_dotenv
import requests
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma


# LOAD ENV
load_dotenv()

API_URL = "https://dslr-api.onrender.com/api/content-chat?id_admin=2"
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "sweetlens"


# Load data
def load_data_from_api():
    print("Đang gọi API...")
    response = requests.get(API_URL)
    if response.status_code != 200:
        raise Exception(f"Lỗi tải API: {response.status_code}")
    data = response.json()
    # Trường hợp API trả về dạng {status:..., data:[...]}
    if isinstance(data, dict) and "data" in data:
        records = data["data"]
    else:
        records = data
    # Kiểm tra dữ liệu cuối cùng phải là list
    if not isinstance(records, list):
        raise Exception("API trả về dữ liệu không đúng định dạng list.")
    print(f"Tải {len(records)} bản ghi từ API")
    return records

# BUILD DOCUMENTS
def build_documents(rows):
    docs = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=100
    )

    for row in rows:
        title = row.get("title", "")
        content = row.get("content", "")
        text = f"{title}\n{content}"

        chunks = splitter.split_text(text)

        for chunk in chunks:
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "id": row.get("id"),
                        "title": title
                    }
                )
            )
    return docs


# BUILD CHROMA VECTORSTORE
def build_chroma(docs):

    print("Load embedding model ...")
    emb = HuggingFaceEmbeddings(model_name="VoVanPhuc/sup-SimCSE-VietNamese-phobert-base")

    # Xóa vectorstore cũ
    if os.path.exists(CHROMA_DIR):
        import shutil
        shutil.rmtree(CHROMA_DIR)

    print("Tạo vectorstore Chroma…")
    Chroma.from_documents(
        documents=docs,
        embedding=emb,
        collection_name="sweetlens",
        persist_directory=CHROMA_DIR,
    )

    print("Build ChromaDB hoàn tất!")
    print(f"Lưu tại: {CHROMA_DIR}")


# MAIN
if __name__ == "__main__":
    # print("Đang load dữ liệu từ MySQL…")
    rows = load_data_from_api()
    # print(f"Tải {len(rows)} bản ghi")

    # print("Chunking…")
    docs = build_documents(rows)
    # print(f"Tổng số đoạn (chunks): {len(docs)}")

    # print("Build Chroma vectorstore…")
    build_chroma(docs)