import os
import mysql.connector
from dotenv import load_dotenv

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document

from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma


# LOAD ENV
load_dotenv()

DB_HOST = os.getenv("DB_HOST", "127.0.0.1")
DB_USER = os.getenv("DB_USER", "root")
DB_PASS = os.getenv("DB_PASS", "")
DB_NAME = os.getenv("DB_NAME", "dslr")
DB_PORT = int(os.getenv("DB_PORT", 3306))

TABLE_NAME = "content_chat"

CHROMA_DIR = "./chroma_db"


def connect_mysql():
    return mysql.connector.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASS,
        database=DB_NAME,
        port=DB_PORT
    )


# LOAD DATA FROM MYSQL
def load_data():
    conn = connect_mysql()
    cursor = conn.cursor(dictionary=True)

    cursor.execute(f"SELECT id, title, content FROM {TABLE_NAME}")
    rows = cursor.fetchall()

    cursor.close()
    conn.close()

    return rows


# BUILD DOCUMENTS
def build_documents(rows):
    docs = []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    for row in rows:
        text = f"{row['title']}\n{row['content']}"
        chunks = splitter.split_text(text)

        for chunk in chunks:
            docs.append(
                Document(
                    page_content=chunk,
                    metadata={"id": row["id"], "title": row["title"]}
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
    print("Đang load dữ liệu từ MySQL…")
    rows = load_data()
    print(f"Tải {len(rows)} bản ghi")

    print("Chunking…")
    docs = build_documents(rows)
    print(f"Tổng số đoạn (chunks): {len(docs)}")

    print("Build Chroma vectorstore…")
    build_chroma(docs)
