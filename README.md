# Conversational RAG Backend

FastAPI backend with two REST APIs. Python 3.11 or newer.

Stack: Qdrant (vectors), SQLite via SQLAlchemy async (metadata and bookings, swap `DATABASE_URL` for Postgres), Redis (chat memory), OpenAI (embeddings and chat model).

## Run

    cp .env.example .env        # set OPENAI_API_KEY
    docker compose up -d        # Redis and Qdrant
    pip install -r requirements.txt
    uvicorn app.main:app --reload

Interactive docs are at http://localhost:8000/docs.

## 1. Document Ingestion API

    curl -X POST http://localhost:8000/api/v1/documents \
      -F "file=@report.pdf" \
      -F "chunking_strategy=paragraph" \
      -F "chunk_size=800"

Chunking strategies: `fixed_size` (sliding window with overlap, snapped to word boundaries) and `paragraph` (packs whole paragraphs, falls back to sentences). Metadata is saved in SQL and can be read with `GET /api/v1/documents/{id}`. If the metadata write fails, the vectors are removed again.

## 2. Conversational RAG API

    curl -X POST http://localhost:8000/api/v1/chat \
      -H "Content-Type: application/json" \
      -d '{"message": "What does the report say about revenue?"}'

The response contains a `session_id`. Send it back on later calls to continue the conversation.

Each turn makes one LLM analysis call (intent, standalone rewrite of follow up questions, booking details), then either retrieves and answers from the top chunks, or advances the booking. Booking details collected so far live in Redis, so a user can supply name, email, date and time across several messages. Once all four are valid, the booking is stored in SQL.

## Layout

    app/api         routes and dependency wiring
    app/services    extraction, chunking, embeddings, vector store, LLM, memory, RAG, booking
    app/db          ORM models and repositories
    app/schemas     request and response models
    tests           pytest suite

Providers sit behind `Protocol` interfaces (`EmbeddingProvider`, `VectorStore`, `ChatLLM`), so another vector database or model vendor means one new class. Type check with `mypy app`, test with `pytest`.
