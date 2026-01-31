import os
import mysql.connector
from dotenv import load_dotenv

# LOAD ENV
load_dotenv()

DB_HOST = os.getenv("DB_HOST", "127.0.0.1")
DB_USER = os.getenv("DB_USER", "root")
DB_PASS = os.getenv("DB_PASS", "")
DB_NAME = os.getenv("DB_NAME", "dslr")
DB_PORT = int(os.getenv("DB_PORT", 3306))

TABLE_NAME = "content_chat"
DATA_DIR = "./rag_data"  # folder chứa file .txt


def connect_mysql():
    return mysql.connector.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASS,
        database=DB_NAME,
        port=DB_PORT
    )


def import_txt_to_mysql():
    db = connect_mysql()
    cursor = db.cursor()

    files = [f for f in os.listdir(DATA_DIR) if f.endswith(".txt")]

    for file in files:
        path = os.path.join(DATA_DIR, file)
        title = file.replace(".txt", "")

        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()

        cursor.execute(
            f"""
            INSERT INTO {TABLE_NAME} (title, content)
            VALUES (%s, %s)
            """,
            (title, content)
        )

        print(f"Đã import `{file}` → MySQL")

    db.commit()
    cursor.close()
    db.close()

    print("\nTẤT CẢ file TXT đã được đưa vào MySQL!")


if __name__ == "__main__":
    import_txt_to_mysql()
