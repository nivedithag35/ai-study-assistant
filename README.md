# AI Study Assistant

Simple AI study assistant for PDF study material.

## Features

- Ask questions
- Explain topics
- Create summaries
- Generate 5-question practice quizzes
- Local Ollama AI
- Sentence Transformers + FAISS search
- Flask web UI
- SQLite for document records

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env
ollama pull llama3.2
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Test

```powershell
pytest
```

This is a simple learning project.
