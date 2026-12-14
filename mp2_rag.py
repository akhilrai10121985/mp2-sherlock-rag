"""
Pipeline:
    corpus/*.txt  →  chunks  →  embeddings  →  Qdrant
                                                  ↓
                              question  →  retrieve  →  answer + citations
Run sequence:
    pip install -r requirements.txt
    source .env                 # exports your OpenAI + Qdrant credentials
    python mp2_rag.py ingest    # builds the collection (run once)
    python mp2_rag.py ask       # interactive Q&A loop
    python mp2_rag.py validate  # runs against data/predefined_questions.jsonl
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# ─── Configuration ──────────────────────────────────────────────────────

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 750   # characters
CHUNK_OVERLAP     = 110    # characters

openai = OpenAI()
qdrant = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ.get("QDRANT_API_KEY"),
)


# ─── Step 1: Load the corpus ────────────────────────────────────────────

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Read every non-empty UTF-8 .txt file in the corpus directory.

    Args:
        corpus_dir: Directory containing the corpus text files.

    Returns:
        A list of dictionaries containing the source filename, title (the first
        non-empty line), and stripped full text.
    """
    corpus_dir = Path(corpus_dir)
    documents: list[dict[str, Any]] = []
    for file_path in sorted(corpus_dir.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8").strip()
        if not text:
            continue

        title = file_path.stem
        for line in text.splitlines():
            stripped = line.strip()
            if stripped:
                title = stripped
                break

        documents.append({
            "source": file_path.name,
            "title": title,
            "text": text,
        })
    return documents


# ─── Step 2: Chunk each document ────────────────────────────────────────

def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a document into section-aware, paragraph-aware chunks.

    Target size: approximately 750 characters.
    Overlap: approximately 110 characters.

    Args:
        doc: Corpus document containing source, title, and text fields.

    Returns:
        Chunk dictionaries containing source, title, section, and text fields.
    """
    chunks: list[dict[str, Any]] = []

    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", doc["text"].strip())
        if p.strip()
    ]

    if paragraphs and paragraphs[0] == doc["title"]:
        paragraphs = paragraphs[1:]

    sections: dict[str, list[str]] = {}
    current_section = "Overview"

    for paragraph in paragraphs:
        is_heading = (
            len(paragraph) <= 80
            and not re.search(r'[.!?]["\']?$', paragraph)
        )
        if is_heading:
            current_section = paragraph
            continue

        sections.setdefault(current_section, []).append(paragraph)

    for section, section_paragraphs in sections.items():
        section_text = "\n\n".join(section_paragraphs)
        start = 0

        while start < len(section_text):
            end = min(start + TARGET_CHUNK_SIZE, len(section_text))

            if end < len(section_text):
                paragraph_boundary = section_text.rfind("\n\n", start, end)
                if paragraph_boundary >= start + TARGET_CHUNK_SIZE // 2:
                    end = paragraph_boundary
                else:
                    word_boundary = section_text.rfind(" ", start, end)
                    if word_boundary > start:
                        end = word_boundary

            chunk_text = section_text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "source": doc["source"],
                    "title": doc["title"],
                    "section": section,
                    "text": chunk_text,
                })

            if end >= len(section_text):
                break

            next_start = max(start + 1, end - CHUNK_OVERLAP)
            while (
                next_start < len(section_text)
                and not section_text[next_start - 1].isspace()
                and not section_text[next_start].isspace()
            ):
                next_start += 1

            while (
                next_start < len(section_text)
                and section_text[next_start].isspace()
            ):
                next_start += 1

            start = next_start

    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed texts with OpenAI and return embeddings in input order.

    Args:
        texts: Text strings to embed.

    Returns:
        A corresponding list of embedding vectors, or an empty list when texts
        is empty.
    """
    if not texts:
        return []

    response = openai.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )

    embeddings = [
        item.embedding
        for item in sorted(response.data, key=lambda item: item.index)
    ]
    return embeddings


def setup_collection() -> None:
    """Create or recreate the Qdrant collection.

    Existing collection data is deleted by recreating the collection.
    """
    qdrant.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE,
        ),
    )
    print(f"Collection '{COLLECTION_NAME}' created successfully.")


def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    """Embed chunks with title and section context and upsert them into Qdrant.

    Args:
        chunks: Chunk dictionaries to embed and ingest.
    """
    if not chunks:
        print("No chunks to ingest.")
        return

    texts_to_embed = [
        f"{chunk['title']} — {chunk['section']}\n{chunk['text']}"
        for chunk in chunks
    ]
    embeddings = embed_texts(texts_to_embed)

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload=chunk,
        )
        for chunk, embedding in zip(chunks, embeddings)
    ]

    qdrant.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )
    print(f"Successfully ingested {len(points)} chunks into Qdrant.")


def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Retrieve up to k chunks for a query.

    Compound questions containing "and" are split into two sub-queries.
    Results are interleaved by rank to provide balanced coverage, and duplicate
    chunks are removed.

    Args:
        query: User question to retrieve context for.
        k: Maximum number of chunks to return.

    Returns:
        Retrieved chunk dictionaries with an added similarity score.
    """
    sub_queries = [query]
    if " and " in query.lower():
        parts = [
            p.strip(" ?.")
            for p in re.split(r"\band\b", query, flags=re.IGNORECASE)
            if len(p.strip(" ?.")) > 8
        ]
        if len(parts) == 2:
            sub_queries.extend(parts)

    per_query_results: list[list[dict[str, Any]]] = []
    for sub_q in sub_queries:
        q_emb = embed_texts([sub_q])[0]
        search_results = qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=q_emb,
            limit=k,
        )
        hits = []
        for point in search_results.points:
            if point.payload:
                chunk = dict(point.payload)
                chunk["score"] = point.score
                hits.append(chunk)
        per_query_results.append(hits)

    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for rank in range(k):
        for hits in per_query_results:
            if rank < len(hits):
                chunk = hits[rank]
                key = (chunk["source"], chunk["section"], chunk["text"])
                if key not in seen:
                    seen.add(key)
                    merged.append(chunk)
                    if len(merged) >= k:
                        return merged
    return merged


SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer and include 
specific details, charges, physical clues, and full names present in the excerpts. 
If the excerpts don't contain the answer, say so plainly. 
Cite the source (story title + section) in your answer."""


def answer(question: str, k: int = 3) -> dict[str, Any]:
    """Retrieve relevant chunks and generate a grounded answer.

    Args:
        question: User question to answer.
        k: Maximum number of chunks to retrieve for context.

    Returns:
        A dictionary containing the original question, generated answer,
        de-duplicated story citations, and generation latency in milliseconds.
    """
    start_time = time.perf_counter()

    retrieved_chunks = retrieve(question, k=k)

    context_parts = [
        f"[Source: {chunk['title']} — {chunk['section']}]\n{chunk['text']}"
        for chunk in retrieved_chunks
    ]
    context = "\n\n".join(context_parts) if context_parts else "No relevant excerpts were retrieved."

    user_prompt = f"""
Answer the following question using the provided context.

Question:
{question}

Retrieved context:
{context}
"""

    response = openai.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )

    generated_answer = response.choices[0].message.content or ""

    seen_citations: set[tuple[str, str, str]] = set()
    citations: list[dict[str, str]] = []
    for chunk in retrieved_chunks:
        key = (chunk["source"], chunk["title"], chunk["section"])
        if key not in seen_citations:
            seen_citations.add(key)
            citations.append({
                "source": chunk["source"],
                "title": chunk["title"],
                "section": chunk["section"],
            })

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return {
        "question": question,
        "answer": generated_answer,
        "citations": citations,
        "latency_ms": latency_ms,
    }


# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=5)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=5)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
