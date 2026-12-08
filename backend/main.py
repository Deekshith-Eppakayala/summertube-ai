import os
import time
from functools import lru_cache
import urllib.parse
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
# from langchain.prompts import PromptTemplate # Not used, can be removed
from langchain_groq import ChatGroq
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_core.documents import Document
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound, VideoUnavailable
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_classic.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings

# ----------------- App Initialization -----------------
app = FastAPI()

# ----------------- CORS Configuration -----------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------- API Key Configuration -----------------

from dotenv import load_dotenv
import os

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# ----------------- In-memory Storage -----------------
knowledge_bases = {}
active_chains = {}

# ----------------- Pydantic Models -----------------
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
        return parsed.path[1:]
    if parsed.hostname in ["www.youtube.com", "youtube.com"]:
        query = urllib.parse.parse_qs(parsed.query)
        return query.get("v", [None])[0]
    return None
    
@lru_cache(maxsize=1)
def get_embeddings():
    print("Downloading/loading embedding model...", flush=True)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
        show_progress=True
    )

    print("Embedding model loaded successfully!", flush=True)
    return embeddings

# ----------------- API Endpoints -----------------

@app.post("/create-knowledge-base")
def create_knowledge_base(request: URLRequest):
    url = request.url

    if not url:
        raise HTTPException(
            status_code=400,
            detail="URL is required."
        )

    if url in knowledge_bases:
        active_chains[url] = knowledge_bases[url]
        return {
            "message": f"Knowledge base for '{url}' loaded from history."
        }

    try:
        print("Starting knowledge base creation...", flush=True)

        # Initialize Groq
        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=GROQ_API_KEY,
            temperature=0,
            max_tokens=700,
            timeout=90,
            max_retries=1
        )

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
                try:
                    transcript_data = (
                        YouTubeTranscriptApi()
                        .fetch(video_id)
                        .to_raw_data()
                    )
                    text = " ".join(
                        entry["text"] for entry in transcript_data
                    )
                except Exception as e:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Transcript unavailable: {e}"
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

        # Limit content to control free-instance memory and processing time
        text = text[:30000]

        print("Content extracted. Creating documents...", flush=True)

        docs_list = [
            Document(
                page_content=text,
                metadata={"source": url}
            )
        ]

        # Split text
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )

        split_docs = text_splitter.split_documents(docs_list)

        print(
            f"Created {len(split_docs)} chunks. Loading embeddings...",
            flush=True
        )

        # Reuse cached embedding model
        embeddings = get_embeddings()

        print("Creating FAISS vector database...", flush=True)

        vectorstore = FAISS.from_documents(
            split_docs,
            embeddings
        )

        print("FAISS database created.", flush=True)

        # Create retrieval chain
        new_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(
                search_kwargs={"k": 3}
            )
        )

        print("Generating summary with Groq...", flush=True)

        # Limit summary input to reduce API processing time
        combined_text = text[:8000]

        summary_prompt = (
            "Summarize the following content clearly and accurately. "
            "Use headings and bullet points where appropriate. "
            "Aim for approximately 300-500 words. "
            "Do not invent information.\n\n"
            f"{combined_text}"
        )

        summary_response = llm.invoke(summary_prompt)

        summary_text = summary_response.content

        # Save knowledge base
        knowledge_bases[url] = new_chain
        active_chains[url] = new_chain

        print("Knowledge base created successfully!", flush=True)

        return {
            "message": f"New knowledge base created for '{url}'.",
            "summary": summary_text.strip()
        }

    except HTTPException:
        raise

    except Exception as e:
        print(f"BACKEND ERROR: {str(e)}", flush=True)

        raise HTTPException(
            status_code=500,
            detail=f"An error occurred: {str(e)}"
        )

@app.post("/chat")
async def chat_with_knowledge_base(request: ChatRequest):
    url = request.url
    prompt = request.prompt

    if not url or not prompt:
        raise HTTPException(status_code=400, detail="URL and prompt are required.")

    if url not in active_chains:
        raise HTTPException(status_code=404, detail="Knowledge base not found or not active. Please create or load it first.")
    
    active_chain = active_chains[url]
    try:
        response = active_chain.invoke({"query": prompt})
        return {"role": "assistant", "content": response['result']}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing your request: {e}")

@app.get("/knowledge-bases")
async def get_knowledge_bases():
    return {"knowledge_bases": list(knowledge_bases.keys())}

@app.post("/clear-history")
async def clear_history():
    global knowledge_bases, active_chains
    knowledge_bases = {}
    active_chains = {}
    return {"message": "History and chats cleared."}
