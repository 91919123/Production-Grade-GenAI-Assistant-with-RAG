import json
import os
import math
from dotenv import load_dotenv
from openai import OpenAI
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    sessionId: str
    message: str


sessions = {}  

load_dotenv("api_key.env")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def chunk_text(text, chunk_size=400, overlap=80):
    words = text.split()
    chunks = []

    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = end - overlap

    return chunks


def generate_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


def cosine_similarity(vec1, vec2):
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot / (norm1 * norm2)


def retrieve_top_chunks(query, vector_store, top_k=3, threshold=0.55):
    query_embedding = generate_embedding(query)
    scored = []

    for item in vector_store:
        score = cosine_similarity(query_embedding, item["embedding"])
        if score >= threshold:
            scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


def build_prompt(retrieved_chunks, question, history):
    context = "\n".join(chunk["text"] for _, chunk in retrieved_chunks)
    history_text = "\n".join(
        f"{msg['role'].capitalize()}: {msg['content']}"
        for msg in history
    )

    return f"""
You are a helpful assistant.
Answer ONLY using the context below.
If the answer is not in the context, say you don't know.

Context:
{context}

Conversation History:
{history_text}

Question:
{question}

Answer:
"""


def generate_answer(prompt):
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    return response.choices[0].message.content


def get_conversation_history(session_id, max_messages=6):
    return sessions.get(session_id, [])[-max_messages:]


def save_message(session_id, role, content):
    sessions.setdefault(session_id, []).append({
        "role": role,
        "content": content
    })


vector_store = []

@app.on_event("startup")
def load_documents():
    global vector_store

    with open("docs.json", "r", encoding="utf-8") as f:
        documents = json.load(f)

    for doc in documents:
        title = doc["title"]
        content = doc["content"]

        chunks = chunk_text(content)
        for i, chunk in enumerate(chunks):
            embedding = generate_embedding(chunk)
            vector_store.append({
                "doc_title": title,
                "chunk_id": f"{title}_chunk_{i}",
                "text": chunk,
                "embedding": embedding
            })

    print("Documents chunked and embedded successfully")
    print("Total chunks stored:", len(vector_store))



@app.post("/api/chat")
def chat_endpoint(req: ChatRequest):
    session_id = req.sessionId
    query = req.message

    if not query.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    history = get_conversation_history(session_id)
    retrieved_chunks = retrieve_top_chunks(query, vector_store)

    if not retrieved_chunks:
        answer = "I don't have enough information to answer that."
        tokens_used = 0
    else:
        prompt = build_prompt(retrieved_chunks, query, history)
        answer = generate_answer(prompt)
        tokens_used = len(prompt.split())  

    save_message(session_id, "user", query)
    save_message(session_id, "assistant", answer)

    return {
        "reply": answer,
        "tokensUsed": tokens_used,
        "retrievedChunks": len(retrieved_chunks)
    }