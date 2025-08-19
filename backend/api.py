import os
import uuid
import glob
import secrets
from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException, status, Cookie
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI  # ✅ new OpenAI client
from fastapi import Request
from pydantic import BaseModel
from passlib.context import CryptContext




# TiDB + embeddings utils
from tidb_embed_ingest import (
    extract_text_and_images,
    chunk_text,
    create_embeddings,
    store_chunks_and_images,
    connect_tidb,
    full_text_search,
    vector_search,
    hybrid_search,
    get_model,
    EMBED_MODEL
)

# --- File upload directory ---
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- FastAPI app setup ---
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

# ======================
# 📌 Document Ingestion
# ======================

@app.post("/upload")
def upload_file(file: UploadFile = File(...)):
    file_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{file_id}_{file.filename}")

    # Save file
    with open(file_path, "wb") as f:
        f.write(file.file.read())

    # Extract + chunk + embed
    text, images = extract_text_and_images(file_path)
    chunks = chunk_text(text)
    vectors = create_embeddings(chunks)

    # Store in TiDB
    conn = connect_tidb()
    doc_id = store_chunks_and_images(conn, file_id, file.filename, chunks, vectors, images)

    return {"doc_id": doc_id, "filename": file.filename, "chunks": len(chunks)}


# ======================
# 📌 Search
# ======================

@app.post("/search")
def search(keyword: str = Form(...), mode: str = Form("fulltext")):
    conn = connect_tidb()
    results = []

    if mode == "fulltext":
        results = full_text_search(conn, keyword)

    elif mode == "vector":
        model = get_model(EMBED_MODEL)
        query_vec = model.encode([keyword])[0].tolist()
        results = vector_search(conn, query_vec)

    elif mode == "hybrid":
        model = get_model(EMBED_MODEL)
        query_vec = model.encode([keyword])[0].tolist()
        results = hybrid_search(conn, keyword, query_vec)

    return {
        "results": [
            {"doc_id": r[0], "chunk_index": r[1], "chunk": r[2]}
            for r in results
        ]
    }


# ======================
# 📌 Document Management
# ======================

@app.get("/documents")
def list_documents():
    try:
        conn = connect_tidb()
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT id, filename FROM embeddings")
            docs = cur.fetchall()
        return {"documents": [{"doc_id": d[0], "filename": d[1]} for d in docs]}
    except Exception as e:
        print(f"Error in /documents: {e}")
        return JSONResponse(content={"error": str(e), "documents": []}, status_code=500)


@app.get("/document/{doc_id}")
def get_document(doc_id: str):
    conn = connect_tidb()
    with conn.cursor() as cur:
        cur.execute(
            "SELECT chunk_index, chunk FROM embeddings WHERE id=%s ORDER BY chunk_index",
            (doc_id,),
        )
        chunks = cur.fetchall()
    return {"doc_id": doc_id, "chunks": [{"index": c[0], "text": c[1]} for c in chunks]}


@app.delete("/document/{doc_id}")
def delete_document(doc_id: str):
    conn = connect_tidb()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM embeddings WHERE id=%s", (doc_id,))
    conn.commit()

    # Remove uploaded file(s)
    pattern = os.path.join(UPLOAD_DIR, f"{doc_id}_*")
    files = glob.glob(pattern)
    for file_path in files:
        try:
            os.remove(file_path)
        except Exception:
            pass

    return JSONResponse(content={"deleted": True, "doc_id": doc_id})


# ======================
# 📌 Moonshot Kimi AI
# ======================

def get_kimi_client():
    """Utility to return an OpenAI client for Moonshot/Kimi API"""
    return OpenAI(
        api_key="sk-kbPSswh6bCSWegFoGsHQFxIcCfFLer2BZWCA0ynyyt4Zr1JN",
        base_url="https://api.moonshot.ai/v1"
    )

# Summarize document

# Unified summarize and Q&A endpoint
from fastapi import Query

@app.get("/summarize/{doc_id}")
def summarize_or_ask(
    doc_id: str,
    question: str = Query(None, description="Optional follow-up question about the summary")
):
    conn = connect_tidb()
    with conn.cursor() as cur:
        cur.execute("SELECT chunk FROM embeddings WHERE id=%s ORDER BY chunk_index", (doc_id,))
        chunks = cur.fetchall()

    if not chunks:
        return JSONResponse(
            content={"answer": f"No research paper found for document ID {doc_id}. Please upload and select a valid document."},
            status_code=404
        )

    text = "\n".join([c[0] for c in chunks])

    # Fetch images/tables for this document
    images = []
    filename = None
    conn2 = connect_tidb()
    with conn2.cursor() as cur:
        try:
            cur.execute("SELECT filename FROM embeddings WHERE id=%s LIMIT 1", (doc_id,))
            row = cur.fetchone()
            filename = row[0] if row else None
            cur.execute("SELECT image_url, ocr_text FROM embeddings WHERE id=%s AND image_url IS NOT NULL", (doc_id,))
            images = cur.fetchall()
        except Exception:
            images = []

    client = get_kimi_client()
    paper_title = filename or f"Document {doc_id}"

    # ✅ Unified system prompt for *all* papers
    system_prompt = (
        f"You are Kimi, an AI research assistant provided by Moonshot AI. The user uploaded a research paper titled '{paper_title}'.\n\n"
        "Your behavior:\n"
        "- generate **structured, readable 7 lines of each section and summary in length and content** with section headings (with emojis), bullet points, and line breaks.\n"
        "- If a follow-up question *is* asked, answer it based only on the research paper content.\n"
        "- Always keep answers grounded in the paper, avoid hallucinations, and clearly state if information is missing.\n"
        "- If there are images/tables mentioned, include them in the response.\n"
    )

    try:
        if question:  # Q&A mode
            response = client.chat.completions.create(
                model="kimi-k2-0711-preview",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Context:\n{text}\n\nQuestion: {question}"},
                ],
                temperature=0.6,
                max_tokens=1024,
            )
            answer = response.choices[0].message.content
            return JSONResponse(content={"answer": answer})

        else:  # Summarization mode
            response = client.chat.completions.create(
                model="kimi-k2-0711-preview",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text},
                ],
                temperature=0.6,
                max_tokens=1024,
            )
            summary = response.choices[0].message.content

            # Append images/tables info
            if images:
                summary += "\n\n---\nImages/Tables from the paper:\n"
                for idx, (url, ocr) in enumerate(images):
                    summary += f"\n[{idx+1}] {url}\nOCR/Text: {ocr}\n"

            return JSONResponse(content={"summary": summary})

    except Exception as e:
        return JSONResponse(content={"error": f"Error from Kimi: {str(e)}"}, status_code=500)

# Follow-up Q&A
# ======================
# 📌 Upload and Summarize Endpoint
# ======================

# This endpoint handles upload and returns summary in one step
0
class ChatRequest(BaseModel):
    question: str
    doc_id: str | None = None

conversation_history = []  # global or per-session store (Redis, DB, etc.)

@app.post("/chat")
def chat(req: ChatRequest):
    client = get_kimi_client()
    conn = connect_tidb()
    model = get_model(EMBED_MODEL)

    # 🔑 Step 1: Encode question
    query_vec = model.encode([req.question])[0].tolist()

    # 🔑 Step 2: Vector search across ALL docs
    results = vector_search(conn, query_vec, top_k=8)

    if not results:
        return {"answer": "I couldn't find relevant content in uploaded papers."}

    # 🔑 Step 3: Group by filename
    context_parts = {}
    for doc_id, chunk_index, chunk, filename in results:
        context_parts.setdefault(filename, []).append(chunk)

    context = "\n\n".join(
        [f"📄 {fname}:\n" + "\n".join(chunks) for fname, chunks in context_parts.items()]
    )

    # 🔑 Step 4: Build prompt with history + context
    system_prompt = (
        "You are Kimi, an AI research assistant. "
        "Ground all answers in uploaded research papers. "
        "If user refers to a paper by name (e.g., 'Tableau', 'COVID paper'), "
        "switch context to that paper automatically. "
        "Always summarize clearly, structured, and cite paper filenames."
    )

    messages = [{"role": "system", "content": system_prompt}] + conversation_history
    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {req.question}"})

    # 🔑 Step 5: Ask Kimi
    response = client.chat.completions.create(
        model="kimi-k2-0711-preview",
        messages=messages,
        temperature=0.6,
        max_tokens=2048,
    )
    answer = response.choices[0].message.content

    # 🔑 Step 6: Save conversation
    conversation_history.append({"role": "user", "content": req.question})
    conversation_history.append({"role": "assistant", "content": answer})

    return {"answer": answer}

# --- TiDB users table creation (run once in DB) ---
# CREATE TABLE users (
#   id VARCHAR(36) PRIMARY KEY,
#   email VARCHAR(255) UNIQUE NOT NULL,
#   password_hash VARCHAR(255) NOT NULL
# );

# --- Signup endpoint ---
from pydantic import BaseModel

class SignupRequest(BaseModel):
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

@app.post("/signup")
def signup(req: SignupRequest):
    conn = connect_tidb()
    password_hash = pwd_context.hash(req.password)
    user_id = str(uuid.uuid4())
    try:
        with conn.cursor() as cur:
            cur.execute("INSERT INTO users (id, email, password_hash) VALUES (%s, %s, %s)", (user_id, req.email, password_hash))
        conn.commit()
        return {"success": True, "user_id": user_id}
    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=400)

@app.post("/login")
def login(req: LoginRequest):
    conn = connect_tidb()
    with conn.cursor() as cur:
        cur.execute("SELECT id, password_hash FROM users WHERE email=%s", (req.email,))
        row = cur.fetchone()
    if not row or not pwd_context.verify(req.password, row[1]):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    # Generate session token
    session_token = secrets.token_urlsafe(32)
    # Store session in memory (for demo; use Redis or DB for production)
    app.state.sessions = getattr(app.state, "sessions", {})
    app.state.sessions[session_token] = row[0]
    return {"success": True, "session_token": session_token, "user_id": row[0]}

# --- Auth dependency ---
def get_current_user(session_token: str = Cookie(None)):
    sessions = getattr(app.state, "sessions", {})
    user_id = sessions.get(session_token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user_id

# --- Logout endpoint ---
@app.post("/logout")
def logout(session_token: str = Cookie(None)):
    sessions = getattr(app.state, "sessions", {})
    if session_token in sessions:
        del sessions[session_token]
    return {"success": True}

def ensure_users_table():
    conn = connect_tidb()
    with conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id VARCHAR(36) PRIMARY KEY,
                email VARCHAR(255) UNIQUE NOT NULL,
                password_hash VARCHAR(255) NOT NULL
            )
        """)
    conn.commit()

# Call this at startup
ensure_users_table()
