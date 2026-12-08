#!/usr/bin/env python3
"""Demonstrate reopening a persisted ChromaDB collection for retrieval.

Run this in a *new* process after the ingestion pipeline has created the
collection.  It re-opens the on-disk store with the same OpenAI embedding
function that ingestion used, then runs similarity queries (optionally
mission-filtered) so the document/question embedding compatibility can be
verified end to end.

Example
-------
    python embedding_pipeline.py --openai-key $OPENAI_API_KEY --data-path ./data_text

    python scripts/demo_reopened_query.py \
        --chroma-dir ./chroma_db \
        --collection-name nasa_space_missions \
        --query "What problems did the Apollo 13 crew encounter?" \
        --n-results 7 \
        --mission-filter apollo_13
"""

import argparse
import sys
from pathlib import Path

# Allow running from the repository root or from the scripts/ folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rag_client  # noqa: E402


def _embedding_function_info(collection) -> str:
    """Best-effort description of the embedding function attached to a collection."""
    embedding_function = getattr(collection, "_embedding_function", None)
    if embedding_function is None:
        embedding_function = getattr(collection, "embedding_function", None)
    if embedding_function is None:
        return "unknown"

    model_name = getattr(embedding_function, "model_name", None)
    class_name = type(embedding_function).__name__
    return f"{class_name}(model_name={model_name!r})"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reopen a ChromaDB collection and run a retrieval round trip"
    )
    parser.add_argument("--chroma-dir", default="./chroma_db")
    parser.add_argument("--collection-name", default="nasa_space_missions")
    parser.add_argument(
        "--query",
        default="What problems did the Apollo 13 crew encounter during their mission?",
    )
    parser.add_argument("--n-results", type=int, default=3)
    parser.add_argument(
        "--mission-filter",
        default=None,
        help="Restrict retrieval to one mission (e.g. apollo_13)",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Embedding model used during ingestion (default: text-embedding-3-small)",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("REOPENED COLLECTION RETRIEVAL DEMO")
    print("=" * 80)
    print(f"chroma_dir      : {args.chroma_dir}")
    print(f"collection_name : {args.collection_name}")
    print(f"query           : {args.query}")
    print(f"n_results (top-k): {args.n_results}")
    print(f"mission_filter  : {args.mission_filter}")

    collection, success, error = rag_client.initialize_rag_system(
        args.chroma_dir,
        args.collection_name,
        embedding_model=args.embedding_model,
    )
    if not success:
        print(f"ERROR: {error}")
        return 1

    print(f"collection count: {collection.count()}")
    print(f"embedding fn    : {_embedding_function_info(collection)}")

    results = rag_client.retrieve_documents(
        collection,
        args.query,
        n_results=args.n_results,
        mission_filter=args.mission_filter,
    )
    documents, metadatas = rag_client.unpack_query_results(results)
    context, excerpts = rag_client.build_context(results)

    print(f"\nretrieved documents: {len(documents)}")
    ids = results.get("ids") or []
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    distances = results.get("distances") or []
    if distances and isinstance(distances[0], (list, tuple)):
        distances = distances[0]

    for index, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        print(
            f"  [{index}] id={ids[index - 1] if index - 1 < len(ids) else 'n/a'} "
            f"mission={meta.get('mission')} source={meta.get('source')} "
            f"category={meta.get('document_category')} "
            f"distance={distances[index - 1] if index - 1 < len(distances) else 'n/a'}"
        )
        print(f"      {doc[:120]}...")

    print(f"\ncontext built with {len(excerpts)} excerpt(s):")
    print(context)

    if args.mission_filter:
        missions = {meta.get("mission") for meta in metadatas}
        print(f"\nmission check: {missions} (expected only {args.mission_filter!r})")
        if missions != {args.mission_filter}:
            print("FAILED: mission filter did not restrict every result")
            return 1

    if not excerpts:
        print("FAILED: no documents retrieved")
        return 1

    print("\nOK: reopened collection returned compatible, source-attributed results.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
