# Project Rubrics

## Embedding & Data Pipeline

Criteria:

- The code demonstrates a chunking strategy.

Submission Requirements:

- Uses configurable chunk_size and chunk_overlap parameters at runtime (CLI flags or config).
- Produces chunks that never exceed chunk_size characters/tokens.
- Applies chunk_overlap consistently between consecutive chunks.

Criteria:

- The code demonstrates correct embedding creation with metadata.

Submission Requirements:

- Calls an OpenAI embedding model to vectorize each chunk.
- Stores per-chunk metadata including at least source/filepath and mission (Apollo 11, Apollo 13, Challenger).
- Handles non-new documents according to --update-mode with one of: skip, update, or replace.

Criteria:

- Persist and inspect a ChromaDB collection.

Submission Requirements:

- Writes embeddings to a ChromaDB collection at the configured --chroma-dir and --collection-name. --stats-only (or equivalent) prints collection size and at least one aggregate (e.g., number of documents/chunks).

## Retrieval & LLM Integration

Criteria:

- The code demonstrates semantic retrieval from ChromaDB.

Submission Requirements:

- Connects to the ChromaDB backend and issues similarity queries using the user question embedding.
- Returns top-k results with k configurable at runtime. (If mission filtering is selected) restricts results to the chosen mission via metadata filtering.

Criteria:

- The code demonstrates clean context construction for the LLM.

Submission Requirements:

- Formats retrieved chunks into a single context string with clear separators and source attributions.
- Deduplicates or sorts by score to avoid repeated snippets.

Criteria:

- The code demonstrates a well-scoped system prompt and conversation management.

Submission Requirements:

- Implements a system prompt positioning the assistant as a NASA mission expert who cites retrieved sources.
- Maintains conversation history across turns (role + content per turn) and includes only necessary context for each call.

Criteria:

- Generates LLM answers grounded in retrieved context.

Submission Requirements:

- Passes the constructed context plus user query to the LLM and returns an answer.
- Avoids ungrounded claims by instructing the model to rely on provided context and indicate uncertainty when context is insufficient.

## Real-Time Evaluation

Criteria:

- The code demonstrates integration of RAGAS metrics.

Submission Requirements:

- Computes at least Response Relevancy and Faithfulness for each answer.
- Supports additional metrics (e.g., BLEU, ROUGE, Precision) as documented.

Criteria:

- Evaluates a (question, context, answer) triple.

Submission Requirements:

- Accepts inputs (question, retrieved context, model answer) and returns a structured result with metric names and values.
- Handles empty or malformed inputs with a clear error message (no crashes).

Criteria:

- Batch evaluation using a test set.

Submission Requirements:

- Loads test questions (e.g., test_questions.json or evaluation_dataset.txt) and computes metrics end-to-end.
- Outputs a summary per question and an aggregate (mean or distribution) for each metric.

Criteria:

- Evaluation dataset

Submission Requirements:

- Includes evaluation_dataset.txt or test_questions.json with at least 5 mission-relevant questions spanning multiple categories (overview, emergency, disaster analysis, crew, technical, timeline).
- File loads without errors and is referenced by the evaluation flow or README.
