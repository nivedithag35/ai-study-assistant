import os
import sqlite3
import uuid

from dotenv import load_dotenv
from flask import Flask, render_template, request, redirect, url_for, session
from werkzeug.utils import secure_filename

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaLLM

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
VECTOR_DIR = os.path.join(DATA_DIR, "vectorstore")
DB_PATH = os.path.join(DATA_DIR, "study_assistant.db")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(VECTOR_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "ai-study-assistant-dev-secret")

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS study_documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)


def extract_pdf_text(path):
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text.strip())
    return "\n\n".join(pages)


def embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def build_store(text, document_id):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
    )
    chunks = splitter.split_text(text)
    if not chunks:
        raise ValueError("No readable text was found in the PDF.")

    store = FAISS.from_texts(chunks, embeddings())
    path = os.path.join(VECTOR_DIR, document_id)
    os.makedirs(path, exist_ok=True)
    store.save_local(path)
    return path


def load_store(document_id):
    path = os.path.join(VECTOR_DIR, document_id)
    if not os.path.isdir(path):
        raise ValueError("The study material is no longer available.")

    return FAISS.load_local(
        path,
        embeddings(),
        allow_dangerous_deserialization=True,
    )


def ask_ollama(prompt):
    llm = OllamaLLM(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2,
    )
    return llm.invoke(prompt).strip()


def generate_response(mode, context, user_text):
    prompts = {
        "ask": f"""
You are a helpful AI study tutor.
Answer the student's question using ONLY the provided study material.
If the material does not contain enough information, say that clearly.
Give a simple, educational answer.

STUDY MATERIAL:
{context}

STUDENT QUESTION:
{user_text}

ANSWER:
""",
        "summary": f"""
You are a study assistant.
Create a concise study summary from ONLY the provided material.
Use headings and short bullet points where useful.
Do not invent information.

STUDY MATERIAL:
{context}

SUMMARY:
""",
        "explain": f"""
You are a patient study tutor.
Explain the requested topic using ONLY the provided study material.
Use simple language and a small example only if the material supports it.

STUDY MATERIAL:
{context}

TOPIC TO EXPLAIN:
{user_text}

EXPLANATION:
""",
        "quiz": f"""
You are a study quiz generator.
Create 5 multiple-choice questions based ONLY on the provided material.
Each question must have four options A, B, C, D and one correct answer.
Return plain text in this format:

1. Question
A. Option
B. Option
C. Option
D. Option
Answer: A

STUDY MATERIAL:
{context}

QUIZ:
""",
    }

    return ask_ollama(prompts[mode])


def save_document(document_id, filename):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO study_documents (id, filename) VALUES (?, ?)",
            (document_id, filename),
        )


@app.route("/", methods=["GET"])
def index():
    return render_template(
        "index.html",
        document_name=session.get("document_name"),
        messages=session.get("messages", []),
        error=None,
        model=OLLAMA_MODEL,
    )


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("document")

    if not file or not file.filename:
        return render_template(
            "index.html",
            error="Please select a PDF.",
            document_name=None,
            messages=[],
            model=OLLAMA_MODEL,
        )

    if not file.filename.lower().endswith(".pdf"):
        return render_template(
            "index.html",
            error="Only PDF files are supported.",
            document_name=None,
            messages=[],
            model=OLLAMA_MODEL,
        )

    filename = secure_filename(file.filename)
    if not filename:
        return render_template(
            "index.html",
            error="Invalid file name.",
            document_name=None,
            messages=[],
            model=OLLAMA_MODEL,
        )

    document_id = str(uuid.uuid4())
    path = os.path.join(UPLOAD_DIR, f"{document_id}_{filename}")

    try:
        file.save(path)
        text = extract_pdf_text(path)

        if not text.strip():
            raise ValueError(
                "The PDF does not contain readable text. "
                "Please use a text-based PDF."
            )

        build_store(text, document_id)
        save_document(document_id, filename)

        session["document_id"] = document_id
        session["document_name"] = filename
        session["messages"] = []

        return redirect(url_for("index"))

    except Exception as exc:
        app.logger.exception("Upload failed")
        return render_template(
            "index.html",
            error=str(exc),
            document_name=None,
            messages=[],
            model=OLLAMA_MODEL,
        )
    finally:
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass


@app.route("/action", methods=["POST"])
def action():
    document_id = session.get("document_id")
    document_name = session.get("document_name")
    mode = request.form.get("mode", "ask")
    text = request.form.get("text", "").strip()

    if not document_id:
        return render_template(
            "index.html",
            error="Upload study material first.",
            document_name=None,
            messages=[],
            model=OLLAMA_MODEL,
        )

    if mode not in {"ask", "summary", "explain", "quiz"}:
        mode = "ask"

    if mode == "summary":
        query = "main topics, concepts, definitions, facts, and important points"
        display_text = "Summarize this study material"
    elif mode == "quiz":
        query = "important concepts, definitions, facts, and key ideas"
        display_text = "Create a practice quiz"
    else:
        if not text:
            return render_template(
                "index.html",
                error="Please enter a question or topic.",
                document_name=document_name,
                messages=session.get("messages", []),
                model=OLLAMA_MODEL,
            )
        query = text
        display_text = text

    try:
        store = load_store(document_id)
        docs = store.similarity_search(query, k=5)

        if not docs:
            answer = "I couldn't find useful information in the study material."
        else:
            context = "\n\n".join(d.page_content for d in docs)
            answer = generate_response(mode, context, text)

        messages = session.get("messages", [])
        messages.append({
            "mode": mode,
            "question": display_text,
            "answer": answer,
        })
        session["messages"] = messages[-12:]

        return redirect(url_for("index"))

    except Exception as exc:
        app.logger.exception("Study action failed")
        return render_template(
            "index.html",
            error=str(exc),
            document_name=document_name,
            messages=session.get("messages", []),
            model=OLLAMA_MODEL,
        )


@app.route("/clear", methods=["POST"])
def clear():
    session.clear()
    return redirect(url_for("index"))


@app.route("/health")
def health():
    return {
        "status": "ok",
        "ollama_model": OLLAMA_MODEL,
        "ollama_url": OLLAMA_BASE_URL,
    }


init_db()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
