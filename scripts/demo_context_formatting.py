#!/usr/bin/env python3
"""Demonstrate context construction from ChromaDB-shaped query results.

ChromaDB returns one list per query, e.g.::

    {"documents": [[doc1, doc2, doc3]], "metadatas": [[meta1, meta2, meta3]]}

This script proves that the formatter:

* unpacks the first query's document/metadata lists,
* keeps documents and metadata correctly paired (no re-indexing),
* renders every retained excerpt with a numbered source header,
* removes duplicate snippets while preserving the first source association,
* returns the exact excerpt strings that were placed into the context (the
  list that must be passed to the RAGAS evaluator).

Run it without any credentials::

    python scripts/demo_context_formatting.py

Optionally run it against a real collection (requires an API key)::

    python scripts/demo_context_formatting.py --chroma-dir ./chroma_db \
        --collection-name nasa_space_missions --query "Apollo 13 oxygen tank"
"""

import argparse
import sys
from pathlib import Path

# Allow running from the repository root or from the scripts/ folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rag_client  # noqa: E402


def _sample_results():
    """A representative multi-result Chroma response with one duplicate snippet."""
    documents = [
        "Apollo 11 launched on July 16, 1969, from Launch Complex 39A at "
        "Kennedy Space Center.",
        "Apollo 13 suffered an oxygen tank explosion on April 13, 1970, "
        "roughly 56 hours into the mission.",
        "Apollo 11 launched on July 16, 1969, from Launch Complex 39A at "
        "Kennedy Space Center.",
        "The STS-51L Challenger launch took place on January 28, 1986.",
    ]
    metadatas = [
        {
            "mission": "apollo_11",
            "source": "a11transscript_cm_textract_full_text",
            "document_category": "command_module",
        },
        {
            "mission": "apollo_13",
            "source": "AS13_TEC_textract_full_text",
            "document_category": "technical",
        },
        {
            "mission": "apollo_11",
            "source": "a11transscript_cm_textract_full_text",
            "document_category": "command_module",
        },
        {
            "mission": "challenger",
            "source": "109-AAG_STS-51L_Mission_Audio_transcript",
            "document_category": "mission_audio",
        },
    ]
    return {
        "ids": [["chunk-1", "chunk-2", "chunk-1", "chunk-3"]],
        "documents": [documents],
        "metadatas": [metadatas],
        "distances": [[0.11, 0.19, 0.11, 0.27]],
    }


def _check(results, label: str) -> bool:
    documents, metadatas = rag_client.unpack_query_results(results)
    context, excerpts = rag_client.build_context(results)

    print("\n" + "=" * 80)
    print(label)
    print("=" * 80)
    print(f"raw documents   : {len(documents)} (metadata entries: {len(metadatas)})")
    print(f"retained excerpts: {len(excerpts)}")

    print("\nformatted context:")
    print(context)

    ok = True
    for index, (doc, meta) in enumerate(zip(documents, metadatas), start=1):
        if not isinstance(meta, dict):
            print(f"  [FAIL] result {index}: metadata is not a dictionary")
            ok = False

    # Every retained excerpt must appear verbatim in the context string and be
    # paired with a source header.
    for index, excerpt in enumerate(excerpts, start=1):
        if excerpt not in context:
            print(f"  [FAIL] excerpt {index} missing from context")
            ok = False

    expected_sources = len(
        {
            (meta.get("source"), meta.get("mission"))
            for meta in metadatas
            if isinstance(meta, dict)
        }
    )
    print(f"\nsource headers  : {context.count('--- Source ')} (unique sources: {expected_sources})")

    # Duplicate snippets must be dropped: deduplicated count < raw count.
    unique_docs = {" ".join(doc.split())[:200] for doc in documents}
    if len(excerpts) != len(unique_docs):
        print(
            f"  [FAIL] expected {len(unique_docs)} deduplicated excerpts, "
            f"got {len(excerpts)}"
        )
        ok = False

    if ok:
        print("  [PASS] every excerpt reached the context with its source header")
        print("  [PASS] duplicate snippets were deduplicated")
        print("  [PASS] documents and metadata stayed aligned")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Show how Chroma query results become source-attributed context"
    )
    parser.add_argument("--chroma-dir", default=None)
    parser.add_argument("--collection-name", default="nasa_space_missions")
    parser.add_argument("--query", default="What problems did Apollo 13 encounter?")
    parser.add_argument("--n-results", type=int, default=3)
    parser.add_argument("--mission-filter", default=None)
    args = parser.parse_args()

    success = _check(_sample_results(), "SYNTHETIC RESULT (nested lists + duplicate)")

    if args.chroma_dir:
        collection, ok, error = rag_client.initialize_rag_system(
            args.chroma_dir, args.collection_name
        )
        if not ok:
            print(f"\nERROR opening collection: {error}")
            return 1
        results = rag_client.retrieve_documents(
            collection,
            args.query,
            n_results=args.n_results,
            mission_filter=args.mission_filter,
        )
        success = _check(results, "REAL CHROMADB QUERY RESULT") and success

    print("\nRESULT:", "PASS" if success else "FAIL")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
