🧠 Production-Grade GenAI Assistant with RAG
📌 Project Overview

This project implements a production-style GenAI-powered Chat Assistant using Retrieval-Augmented Generation (RAG).
The assistant answers user questions by retrieving relevant information from a custom document knowledge base and generating grounded responses using a Large Language Model (LLM).

Unlike traditional chatbots, this system does not rely on hardcoded answers or keyword search.
All responses are generated only from retrieved document context, ensuring accuracy and preventing hallucinations.

🎯 Key Features

📄 Custom document knowledge base (docs.json)

✂️ Document chunking with overlap

🧮 Embedding-based semantic search

🔍 Cosine similarity retrieval

🧠 Retrieval-Augmented Generation (RAG)

💬 Session-based conversation memory

⚡ FastAPI backend with /api/chat

🌐 Simple frontend chat interface (HTML + JS)

🛡️ Hallucination prevention via prompt grounding

🏗️ Architecture Overview

User (Frontend)
      ↓
POST /api/chat
      ↓
FastAPI Backend
      ↓
Conversation History (Session)
      ↓
Query Embedding
      ↓
Similarity Search (Vector Store)
      ↓
Top-K Relevant Chunks
      ↓
Grounded Prompt
      ↓
LLM Response
      ↓
Answer to User

🧠 RAG Workflow (Step-by-Step)

1) Documents are loaded from docs.json

2) Documents are chunked into smaller segments

3) Each chunk is converted into an embedding

4) User query is converted into an embedding

5) Cosine similarity is used to find relevant chunks

6) Top-K chunks are injected into a grounded prompt

7) LLM generates an answer only from provided context

8) Conversation history is maintained per session

📄 Document Knowledge Base

Documents are stored in docs.json in the following format:

{
  "title": "Reset Password",
  "content": "Users can reset their password from Settings > Security."
}

5–10 meaningful documents

Support / product-style information

Used as the only source of truth

✂️ Document Chunking Strategy

Chunk size: ~400 words

Overlap: ~80 words

Purpose:

Better semantic retrieval

Avoid token overflow

Improve similarity accuracy

Each chunk is embedded independently.

🧮 Embedding Strategy

Model used: text-embedding-3-small

Same embedding model used for:

Document chunks

User queries

Enables meaningful semantic similarity search

🔍 Similarity Search

Algorithm: Cosine Similarity

Retrieval:

Top-K = 3

Similarity threshold = 0.55

If no chunk passes the threshold:

System safely responds with “I don’t have enough information”

This ensures no hallucinated answers.

✍️ Prompt Design (Hallucination Prevention)

The LLM prompt includes:

Strict system instructions

Retrieved document context

Recent conversation history

User question

Example prompt structure:

You are a helpful assistant.
Answer ONLY using the context below.
If the answer is not in the context, say you don't know.

Context:
<retrieved document chunks>

Conversation History:
<last 3–5 messages>

Question:
<user query>

Answer:



💬 Conversation Context Handling

Session-based memory using sessionId

Stores last 3–5 message pairs

History is included in prompt

Document context always takes priority


🔌 API Specification
POST /api/chat
Request:

{
  "sessionId": "abc123",
  "message": "How can I reset my password?"
}

Response:

{
  "reply": "Users can reset their password from Settings > Security.",
  "tokensUsed": 120,
  "retrievedChunks": 1
}

🛠️ Tech Stack

Backend: Python, FastAPI

LLM: OpenAI API

Embeddings: OpenAI Embeddings API

Vector Store: In-memory (Python list)

Frontend: HTML, JavaScript

Session Storage: In-memory dictionary





