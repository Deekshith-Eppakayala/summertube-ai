
import os
import re
import urllib.parse

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import UnstructuredURLLoader
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable
)

# ----------------- Configuration -----------------

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------- In-memory Storage -----------------

knowledge_bases = {}
active_chains = {}

# ----------------- Request Models -----------------

class URLRequest(BaseModel):
    url: str
    transcript: str | None = None


class ChatRequest(BaseModel):
    url: str
    prompt: str


# ----------------- Helper Functions -----------------

def extract_video_id(url: str):
    parsed = urllib.parse.urlparse(url)

    if parsed.hostname == "youtu.be":
        return parsed.path.lstrip("/").split("/")[0]

    if parsed.hostname in ["www.youtube.com", "youtube.com"]:
        query = urllib.parse.parse_qs(parsed.query)
        return query.get("v", [None])[0]

    return None


def split_text(text, chunk_size=1000, overlap=150):
    """Split text into small overlapping chunks without ML models."""

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def retrieve_relevant_chunks(chunks, question, top_k=3):
    """Simple keyword-based retrieval."""

    stop_words = {
        "the", "is", "are", "was", "were", "a", "an", "and",
        "or", "of", "to", "in", "on", "for", "with", "what",
        "who", "when", "where", "why", "how", "can", "could",
        "would", "should", "do", "does", "did", "this", "that",
        "it", "about", "tell", "me", "please"
    }

    question_words = set(re.findall(r"\b[a-zA-Z0-9]+\b", question.lower()))
    question_words -= stop_words

    if not question_words:
        return chunks[:top_k]

    scored_chunks = []

    for index, chunk in enumerate(chunks):
        words = set(re.findall(r"\b[a-zA-Z0-9]+\b", chunk.lower()))
        score = len(question_words.intersection(words))

        scored_chunks.append((score, index, chunk))

    scored_chunks.sort(key=lambda item: (-item[0], item[1]))

    relevant = [
        chunk for score, _, chunk in scored_chunks[:top_k]
        if score > 0
    ]

    # Fallback when no matching keywords are found
    return relevant if relevant else chunks[:top_k]


def get_llm():
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY is missing."
        )

    return ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=GROQ_API_KEY,
        temperature=0,
        max_tokens=700,
        timeout=90,
        max_retries=1
    )


# ----------------- API: Create Knowledge Base -----------------

@app.post("/create-knowledge-base")
def create_knowledge_base(request: URLRequest):

    url = request.url

    if not url:
        raise HTTPException(status_code=400, detail="URL is required.")

    if url in knowledge_bases:
        active_chains[url] = knowledge_bases[url]

        return {
            "message": f"Knowledge base for '{url}' loaded from history."
        }

    try:
        print("Starting knowledge base creation...", flush=True)

        llm = get_llm()

        # Extract content
        if "youtube.com" in url or "youtu.be" in url:

            video_id = extract_video_id(url)

            if not video_id:
                raise HTTPException(
                    status_code=400,
                    detail="Could not extract YouTube video ID."
                )

            if request.transcript:
                text = request.transcript.strip()

            else:
                transcript_data = (
                    YouTubeTranscriptApi()
                    .fetch(video_id)
                    .to_raw_data()
                )

                text = " ".join(
                    entry["text"] for entry in transcript_data
                )

        else:
            loader = UnstructuredURLLoader(
                urls=[url],
                ssl_verify=False,
                headers={"User-Agent": "Mozilla/5.0"}
            )

            docs = loader.load()
            text = " ".join(doc.page_content for doc in docs)

        if not text.strip():
            raise ValueError("No content extracted from the URL.")

        # Limit memory usage
        text = text[:30000]

        print("Content extracted successfully.", flush=True)

        # Split text using lightweight Python
        chunks = split_text(text)

        print(f"Created {len(chunks)} chunks.", flush=True)

        # Generate summary
        print("Generating summary with Groq...", flush=True)

        summary_prompt = f"""
Summarize the following content clearly and accurately.

Use headings and bullet points where appropriate.
Aim for approximately 300-500 words.
Do not invent information.

CONTENT:
{text[:8000]}
"""

        summary_response = llm.invoke(summary_prompt)
        summary_text = summary_response.content

        # Save chunks
        knowledge_bases[url] = chunks
        active_chains[url] = chunks

        print("Knowledge base created successfully!", flush=True)

        return {
            "message": f"New knowledge base created for '{url}'.",
            "summary": summary_text.strip()
        }

    except HTTPException:
        raise

    except (
        TranscriptsDisabled,
        NoTranscriptFound,
        VideoUnavailable
    ):
        raise HTTPException(
            status_code=400,
            detail="YouTube transcript is disabled or unavailable."
        )

    except Exception as e:
        print(f"BACKEND ERROR: {str(e)}", flush=True)

        raise HTTPException(
            status_code=500,
            detail=f"An error occurred: {str(e)}"
        )


# ----------------- API: Chat -----------------

@app.post("/chat")
def chat_with_knowledge_base(request: ChatRequest):

    url = request.url
    prompt = request.prompt

    if not url or not prompt:
        raise HTTPException(
            status_code=400,
            detail="URL and prompt are required."
        )

    if url not in active_chains:
        raise HTTPException(
            status_code=404,
            detail="Knowledge base not found or not active. Please create or load it first."
        )

    try:
        print("Retrieving relevant content...", flush=True)

        chunks = active_chains[url]

        relevant_chunks = retrieve_relevant_chunks(
            chunks,
            prompt,
            top_k=3
        )

        context = "\n\n".join(relevant_chunks)

        llm = get_llm()

        chat_prompt = f"""
Answer the user's question using the provided context.

If the answer is not available in the context, say so.
Do not invent information.

CONTEXT:
{context}

QUESTION:
{prompt}

ANSWER:
"""

        response = llm.invoke(chat_prompt)

        return {
            "role": "assistant",
            "content": response.content
        }

    except Exception as e:
        print(f"CHAT ERROR: {str(e)}", flush=True)

        raise HTTPException(
            status_code=500,
            detail=f"Error processing your request: {e}"
        )


# ----------------- API: Knowledge Bases -----------------

@app.get("/knowledge-bases")
def get_knowledge_bases():
    return {
        "knowledge_bases": list(knowledge_bases.keys())
    }


# ----------------- API: Clear History -----------------

@app.post("/clear-history")
def clear_history():
    knowledge_bases.clear()
    active_chains.clear()

    return {
        "message": "History and chats cleared."
    }
