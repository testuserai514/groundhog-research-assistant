import os
import cloudinary
import cloudinary.uploader
from PyPDF2 import PdfReader
import docx
from bs4 import BeautifulSoup
import sys
import uuid
import os
import sys
import uuid
import json
import argparse
import pymysql
import numpy as np
from sentence_transformers import SentenceTransformer
from image_utils import extract_text_and_images, process_images_and_store
# ---------- CLOUDINARY CONFIG ----------
cloudinary.config(
    cloud_name = 'dj0moqisq',
    api_key = '621819582332358',
    api_secret = 'KTlNFLxVGq2VCkAaTZQSLameZ8A'
)

def upload_to_cloudinary(file_path, public_id=None):
    response = cloudinary.uploader.upload(file_path, public_id=public_id, resource_type="auto")
    return response['secure_url']
# ---------- CONFIG ----------
TIDB_HOST = "gateway01.us-west-2.prod.aws.tidbcloud.com"
TIDB_PORT = 4000
TIDB_USER = "4Z3gJxTGYcncJmb.root"
TIDB_PASSWORD = "IQM0Wu2T9Uk4L31o"
TIDB_DB = "ai_agent"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_WORDS = 220
CHUNK_OVERLAP = 40

_model = None

# ---------- FUNCTIONS ----------
def connect_tidb():
    # Try to connect to the database, create it if it doesn't exist
    conn = pymysql.connect(
        host=TIDB_HOST,
        port=TIDB_PORT,
        user=TIDB_USER,
        password=TIDB_PASSWORD,
        ssl={"ssl": None}  # Disable SSL
    )
    with conn.cursor() as cur:
        cur.execute(f"CREATE DATABASE IF NOT EXISTS {TIDB_DB}")
    conn.select_db(TIDB_DB)
    return conn

def extract_text(file_path):
    ext = file_path.lower().split('.')[-1]
    text = ""
    if ext == "pdf":
        reader = PdfReader(file_path)
        text = " ".join(page.extract_text() or "" for page in reader.pages)
    elif ext in ["docx", "doc"]:
        doc = docx.Document(file_path)
        text = " ".join(p.text for p in doc.paragraphs)
    elif ext in ["html", "htm"]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            soup = BeautifulSoup(f, "html.parser")
            text = soup.get_text()
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    return text.strip()

def chunk_text(text, chunk_size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    for i in range(0, len(words), step):
        chunk = ' '.join(words[i:i+chunk_size])
        if chunk:
            chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
    return chunks

def get_model(model_name):
    global _model
    if _model is None:
        _model = SentenceTransformer(model_name)
    return _model

def create_embeddings(chunks):
    model = get_model(EMBED_MODEL)
    vectors = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)
    return vectors.tolist()

def create_table_if_not_exists(conn):
    with conn.cursor() as cur:
        cur.execute("""
        CREATE TABLE IF NOT EXISTS embeddings (
            id VARCHAR(64),
            filename TEXT,
            chunk_index INT,
            chunk TEXT,
            vector JSON,
            PRIMARY KEY (id, chunk_index)
        )
        """)
    conn.commit()

def store_chunks_and_images(conn, doc_id, filename, chunks, vectors, images):
    create_table_if_not_exists(conn)
    with conn.cursor() as cur:
        for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
            cur.execute(
                "INSERT INTO embeddings (id, filename, chunk_index, chunk, vector) VALUES (%s, %s, %s, %s, %s)",
                (doc_id, filename, i, chunk, json.dumps(vec))
            )
    conn.commit()
    process_images_and_store(conn, doc_id, filename, images)
    conn.commit()
    return doc_id

# ---------- SEARCH FUNCTIONS ----------
def full_text_search(conn, keyword, top_k=5):
    with conn.cursor() as cur:
        cur.execute("SELECT id, chunk_index, chunk FROM embeddings WHERE chunk LIKE %s LIMIT %s",
                    ('%' + keyword + '%', top_k))
        return list(cur.fetchall())

def vector_search(conn, query_vec, top_k=5):
    with conn.cursor() as cur:
        cur.execute("SELECT id, chunk_index, chunk, vector FROM embeddings")
        rows = list(cur.fetchall())
    q = np.array(query_vec, dtype=float)
    scores = []
    for r in rows:
        v = np.array(json.loads(r[3]), dtype=float)
        denom = np.linalg.norm(q) * np.linalg.norm(v)
        score = float(np.dot(q, v) / denom) if denom > 0 else 0.0
        scores.append((score, r))
    scores.sort(key=lambda x: x[0], reverse=True)
    return [r for score, r in scores[:top_k]]

def hybrid_search(conn, keyword, query_vec, top_k=5):
    ft_results = full_text_search(conn, keyword, top_k=top_k*2) or []
    vec_results = vector_search(conn, query_vec, top_k=top_k*2) or []
    # Ensure both are lists
    ft_results = list(ft_results)
    vec_results = list(vec_results)
    # Combine and deduplicate by chunk
    combined = {}
    for r in ft_results + vec_results:
        if r and len(r) >= 3:
            key = f"{r[0]}_{r[1]}"
            combined[key] = r
    return list(combined.values())[:top_k]

# ---------- MAIN ----------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TiDB Document Embed & Search")
    parser.add_argument('--input', type=str, help='File path to ingest')
    parser.add_argument('--search', type=str, help='Keyword to search (full-text)')
    args = parser.parse_args()

    conn = connect_tidb()

    if args.input:
        file_path = args.input
        print(f"📄 Reading {file_path}...")
        text, images = extract_text_and_images(file_path)
        chunks = chunk_text(text)
        print("⚙️ Generating embeddings...")
        vectors = create_embeddings(chunks)
        doc_id = store_chunks_and_images(conn, str(uuid.uuid4()), file_path, chunks, vectors, images)
        print(f"✅ Done! Document stored with doc_id={doc_id}")
        print("You can now perform full-text, vector, or image search.")

    elif args.search:
        keyword = args.search
        print(f"🔎 Full-text search for '{keyword}'...")
        results = full_text_search(conn, keyword)
        if results:
            for r in results:
                print(f"[{r[0]} | chunk {r[1]}] {r[2][:150]}...")
        else:
            print("No results found.")
