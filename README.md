# mp2-sherlock-rag

A small retrieval-augmented generation (RAG) application that answers questions
about five public-domain Sherlock Holmes stories. It loads text from `corpus/`,
chunks and embeds it with OpenAI, stores the chunks in Qdrant, retrieves
relevant context, and asks an OpenAI chat model to generate grounded answers
with citations.

## Pipeline

```text
corpus/*.txt -> document loading -> chunks -> embeddings -> Qdrant
                                                              |
question -> retrieval (optional sub-query split) -> context -> answer + citations
```

1. `load_corpus()` reads each UTF-8 `.txt` file and uses the first non-empty
   line as the story title.
2. `chunk_document()` splits content by paragraphs and section headings.
   Chunks target 750 characters with 110 characters of overlap.
3. `embed_texts()` creates embeddings with `text-embedding-3-small`.
4. `setup_collection()` creates a 1536-dimensional cosine-similarity collection
   named `mp2_sherlock`.
5. `retrieve()` finds relevant chunks in Qdrant. Compound questions containing
   "and" may be split into sub-queries, with results interleaved and duplicates
   removed.
6. `answer()` sends the question and retrieved excerpts to `gpt-4o-mini`, then
   returns the answer, source citations, and latency.

## Corpus

The `corpus/` directory contains five stories:

- `01_red_headed_league.txt`
- `02_speckled_band.txt`
- `03_blue_carbuncle.txt`
- `04_engineers_thumb.txt`
- `05_scandal_in_bohemia.txt`

## Requirements

- Python 3.10 or newer
- An OpenAI API key
- A Qdrant instance and its URL
- Dependencies from `requirements.txt`

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Configuration

Set the OpenAI API key using the environment variable used by the OpenAI SDK:

```bash
export OPENAI_API_KEY="your-openai-api-key"
```

Set the Qdrant URL and, if required, the Qdrant API key:

```bash
export QDRANT_URL="https://your-qdrant-instance"
export QDRANT_API_KEY="your-qdrant-api-key"
```

Alternatively, place these variables in a `.env` file and export them in the
current shell:

```bash
set -a
source .env
set +a
```

`python-dotenv` is listed as an optional dependency, but `mp2_rag.py` does not
currently load `.env` automatically.

## Usage

Build or replace the Qdrant collection and ingest the corpus:

```bash
python mp2_rag.py ingest
```

Start the interactive question-answer loop:

```bash
python mp2_rag.py ask
```

Enter a question at the `?` prompt. Press Enter on an empty line or press Ctrl-C to exit.

Run predefined and optional learner validation questions:

```bash
python mp2_rag.py validate
```

Running the script without a command prints the usage summary:

```bash
python mp2_rag.py
```

## Validation

The predefined questions are stored in `data/predefined_questions.jsonl`.
Additional learner questions can be added to `data/learner_questions.jsonl`;
they run only when the file exists and the first placeholder has been replaced.

Each question declares:

- `id`: a stable question identifier
- `question`: the text sent to the RAG pipeline
- `expected_source`: the corpus filename that should be cited
- `expected_facts`: facts that the answer should mention
- `guidance`: optional notes describing a strong answer

The harness reports source-match and expected-fact coverage. It uses exact
lowercase substring matching, so small wording differences can affect fact
totals even when an answer is otherwise accurate.

## Notes

- `setup_collection()` recreates `mp2_sherlock`, so it deletes existing vectors
  in that collection.
- Retrieval is currently vector search-only. The optional stretch dependencies
  in `requirements.txt` are for possible BM25 or reranking experiments.
- Citations contain the source filename, story title, and section heading.
- The chat prompt requires the model to answer only from retrieved excerpts and
  to say plainly when the excerpts do not contain the answer.
