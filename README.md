# SummerTube AI

AI-powered summarizer and Q&A for YouTube videos and website content.

**Live demo:** https://summertube-ai.vercel.app/

> Note: the backend runs on a free tier, so the first request after a period of inactivity may take up to a minute to respond.

SummerTube AI is a full-stack web application that extracts text/transcripts from YouTube videos or webpages and generates a clean summary using modern NLP and LLM models. It also lets you ask questions about the content using a RAG (Retrieval-Augmented Generation) pipeline.

---

## Features
- Summarize **YouTube video transcripts**
- Summarize **website/article content**
- Ask questions about the content (RAG-based Q&A)
- Uses AI / LLM models for high-quality summaries
- Fast & simple user interface
- Full-stack architecture (frontend + backend)
- Easy to extend with more models or data sources

---

## Tech Stack
- **Frontend:** React.js
- **Backend:** FastAPI, REST APIs
- **AI / NLP:** LangChain, Groq LLaMA 3.1, Sentence Transformers, FAISS
- **Deployment:** Vercel (frontend), Render (backend)

---

## Setup Instructions

1. Go to the backend folder and install dependencies:
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

2. Go to the frontend folder and install dependencies:
```bash
cd frontend
npm install
npm start
```

3. Make sure your environment variables are set correctly (backend `.env` and frontend `.env`).

4. Run both frontend and backend simultaneously:
- Frontend: http://localhost:3000
- Backend: http://localhost:5000

5. Open the frontend in the browser and the app will automatically communicate with the backend.
