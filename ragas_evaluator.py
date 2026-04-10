"""RAGAS Evaluator for NASA Mission Intelligence RAG System.

This module provides utilities for evaluating Retrieval-Augmented Generation (RAG)
responses in both real-time and batch modes using the :mod:`ragas` library.  It
supports a suite of metrics including **Response Relevancy**, **Faithfulness**,
**BLEU**, and **ROUGE**.  The evaluator is lightweight: it creates an LLM wrapper
(`gpt-3.5-turbo`) and an embeddings model (`text-embedding-3-small`) on demand.
If the :mod:`ragas` package is not available, all public functions return a
dictionary containing an ``"error"`` key with a human-readable message.

Environment variables
--------------------
* ``OPENAI_API_KEY`` - Primary key used for OpenAI API calls. If unset, the
    evaluator falls back to ``CHROMA_OPENAI_API_KEY``.
* ``CHROMA_OPENAI_API_KEY`` - Secondary key used when the primary is missing.

Public entry points
-------------------
* :func:`evaluate_response_quality` - Evaluate a single question/answer pair.
* :func:`evaluate_batch` - Run evaluation over an entire dataset file.

Return format
-------------
Both functions return plain Python dictionaries that can be serialized to JSON
for downstream analysis or reporting.  In normal operation the keys are metric
names (e.g., ``response_relevancy``) mapped to numeric scores; in error cases a
single key ``"error"`` is present.

Notes
-----
* The evaluator uses :class:`ragas.llms.LangchainLLMWrapper` and
    :class:`ragas.embeddings.LangchainEmbeddingsWrapper`.  These wrappers are
    instantiated once per evaluation call to minimize overhead.
* All metric calculations are performed asynchronously; the helper function
    :func:`_run_async` ensures compatibility with both synchronous and asynchronous
    execution contexts (e.g., Streamlit, Jupyter).
* The module is intentionally lightweight: it does not cache embeddings or LLM
    responses across calls.  For large-scale evaluation pipelines consider
    reusing the wrapper instances externally.
"""

import os
import json
import asyncio
import logging
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)

# RAGAS imports
try:
    from ragas import SingleTurnSample
    from ragas.metrics import (
        Faithfulness,  # Measures how factually consistent a response is with the retrieved context
        ResponseRelevancy,  # Measures how relevant a response is to the user input. It ranges from 0 to 1
        BleuScore,  # Measures the similarity between the response and the reference based on n-gram precision and brevity penalty
        RougeScore,  # Measures the overlap between the generated response and the reference text based on n-gram recall
    )
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False


def _run_async(coroutine):
    """Execute an awaitable coroutine in a synchronous context.

    The helper abstracts the differences between running inside an existing
    event loop (e.g., Streamlit, Jupyter) and starting a new one.  If a loop is
    already running it patches the loop with :mod:`nest_asyncio` to allow nested
    ``run_until_complete`` calls; otherwise it creates a fresh event loop.

    Parameters
    ----------
    coroutine : Awaitable[Any]
        The coroutine object returned by an async function that should be
        executed immediately.  Typically this is a call to a RAGAS metric's
        :meth:`single_turn_ascore` method.

    Returns
    -------
    Any
        The result yielded by the awaited coroutine.  If the coroutine raises,
        the exception propagates to the caller and is logged by the calling
        function.

    Notes
    -----
    * This wrapper is used internally by :func:`evaluate_response_quality`
    and :func:`_score_metric` to run asynchronous metric calculations in a
    synchronous workflow.
    * When an event loop is already running (e.g., inside Streamlit), the
    ``nest_asyncio`` patch ensures that nested calls to
    ``loop.run_until_complete`` do not raise ``RuntimeError: This event
    loop is already running``.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # Already in an async context (e.g., Streamlit) -- use nest_asyncio
        import nest_asyncio

        nest_asyncio.apply()
        return loop.run_until_complete(coroutine)
    else:
        return asyncio.run(coroutine)


async def _score_metric(metric, sample):
    """Compute a single RAGAS metric asynchronously.

    Parameters
    ----------
    metric : ragas.metrics.Metric
        An instance of a RAGAS metric (e.g., ``ResponseRelevancy``,
        ``Faithfulness``, ``BleuScore``).  The metric is expected to expose the
        asynchronous method :meth:`single_turn_ascore`.
    sample : ragas.SingleTurnSample
        The sample containing the user query, model response, retrieved contexts,
        and an optional reference answer.  This object is constructed by
        :func:`evaluate_response_quality` before being passed to this helper.

    Returns
    -------
    float | None
        The numeric score produced by the metric.  Some metrics may return
        ``None`` if they cannot compute a value (e.g., due to missing context).
        Callers should treat ``None`` as an absence of a valid score and handle
        it accordingly.

    Notes
    -----
    * This coroutine is awaited inside :func:`evaluate_response_quality` via the
    helper :func:`_run_async`.  It isolates the metric calculation from the
    surrounding synchronous logic.
    * If the underlying metric raises an exception, it propagates to the caller
    and is caught by the calling function, which logs a warning and assigns
    a score of ``0.0`` for that metric.
    """
    return await metric.single_turn_ascore(sample)


def evaluate_response_quality(
    question: str,
    answer: str,
    contexts: List[str],
    reference: Optional[str] = None,
) -> Dict[str, float]:
    """Evaluate the quality of a single RAG response.

    The function computes **Response Relevancy** and **Faithfulness** for every
    call.  If a ``reference`` string is supplied it also calculates **BLEU**
    and **ROUGE** scores against that reference.  All metrics are evaluated
    asynchronously via :func:`_run_async`.

    Parameters
    ----------
    question : str
        The user's original query.
    answer : str
        The model-generated response to be evaluated.
    contexts : list[str]
        A list of context snippets retrieved by the RAG system.  At least one
        non-empty string is required; otherwise an error dictionary is returned.
    reference : str, optional
        An expected or ground-truth answer used for BLEU and ROUGE comparison.
        If omitted or empty, only relevancy and faithfulness are computed.

    Returns
    -------
    dict[str, float] | dict[str, str]
        A mapping from metric names to their numeric scores.  The keys are:
        ``response_relevancy`` and ``faithfulness``; optionally
        ``bleu_score`` and ``rouge_score`` when a reference is provided.
        In error cases the dictionary contains a single key ``"error"``
        with a human-readable message.

    Notes
    -----
    * The function requires the :mod:`ragas` package.  If it is not installed,
    an error dictionary ``{"error": "RAGAS not available"}`` is returned.
    * It looks for an OpenAI API key in the environment variables
    ``OPENAI_API_KEY`` and, as a fallback, ``CHROMA_OPENAI_API_KEY``.  If no
    key is found, evaluation fails with an error message.
    * The LLM wrapper uses ``gpt-3.5-turbo`` for cost efficiency; if the API key
    starts with ``"voc"``, it points to the Vocareum endpoint.
    * Metric failures are logged as warnings and result in a score of ``0.0``
    for that metric.
    * The function is stateless: each call creates fresh LLM and embeddings
    wrappers, which keeps memory usage low but may incur API latency on large
    batches.  For high-throughput pipelines consider reusing the wrapper
    instances externally.
    """
    if not RAGAS_AVAILABLE:
        return {"error": "RAGAS not available"}  # type: ignore
    
    try:
        # Validate inputs
        if not question or not question.strip():
            return {"error": "Question cannot be empty"}  # type: ignore
        if not answer or not answer.strip():
            return {"error": "Answer cannot be empty"}  # type: ignore
        if not contexts or all(not c.strip() for c in contexts):
            return {"error": "Context cannot be empty"}  # type: ignore
    except Exception as e:
        logger.error(f"Function call error: {e}")
        

    try:
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("CHROMA_OPENAI_API_KEY")
        if not api_key:
            return {"error": "No OpenAI API key found in environment variables."}  # type: ignore

        evaluator_llm = LangchainLLMWrapper(  # type: ignore
            ChatOpenAI(  # type: ignore
                model="gpt-3.5-turbo",
                api_key=api_key,  # type: ignore
                base_url=(
                    "https://openai.vocareum.com/v1"
                    if api_key.lower().startswith("voc")
                    else None
                ),
            )
        )
        evaluator_embeddings = LangchainEmbeddingsWrapper(  # type: ignore
            OpenAIEmbeddings(  # type: ignore
                model="text-embedding-3-small",
                api_key=api_key,  # type: ignore
                base_url=(
                    "https://openai.vocareum.com/v1"
                    if api_key.lower().startswith("voc")
                    else None
                ),
            )
        )

        # Response relevancy - focus of the response
        response_relevancy = ResponseRelevancy(  # type: ignore
            llm=evaluator_llm, embeddings=evaluator_embeddings
        )

        # Faithfulness - groundedness of answers
        faithfulness = Faithfulness(llm=evaluator_llm)  # type: ignore

        # Build metrics list - always include groundedness and faithfulness
        metrics_to_run = [
            ("response_relevancy", response_relevancy),
            ("faithfulness", faithfulness),
        ]

        # BLEU (precision) and ROUGE (recall) metrics
        if reference and reference.strip():
            metrics_to_run.append(("bleu_score", BleuScore()))  # type: ignore
            metrics_to_run.append(("rouge_score", RougeScore()))  # type: ignore

        # Build the sample
        sample = SingleTurnSample(  # type: ignore
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
            reference=reference if reference and reference.strip() else None,
        )

        # Evaluate each metric
        results: Dict[str, float] = {}

        for metric_name, metric in metrics_to_run:
            try:
                score = _run_async(_score_metric(metric, sample))
                results[metric_name] = float(score) if score is not None else 0.0
            except Exception as e:
                logger.warning(
                    f"Couldn't calculate the score for metric {metric_name}: {e}"
                )
                results[metric_name] = 0.0

        logger.debug(f"Computed metrics: {list(results.keys())}")
        return results

    except Exception as e:
        logger.error(f"Evaluation error: {e}")
        return {"error": f"Evaluation failed: {str(e)}"}  # type: ignore


def evaluate_batch(
    dataset_path: str,
) -> Dict[str, Any]:
    """Run batch evaluation on a dataset file.

    The function supports two simple formats:
        * **JSON** - a list of objects each containing at least
        ``question``, ``answer`` (or ``expected_answer``), and optionally
        ``contexts``.
        * **Plain-text** - the legacy ``evaluation_dataset.txt`` format where
        questions, answers, and categories are prefixed with ``Q:``,
        ``A:`` or ``Category:``.

    Parameters
    ----------
    dataset_path : str
        Path to the dataset file.  The function will read the file from disk;
        if it does not exist an error dictionary is returned.

    Returns
    -------
    dict[str, Any]
        A dictionary with two keys:
        * ``per_question`` - a list of dictionaries each containing the
        original question and a nested ``scores`` mapping produced by
        :func:`evaluate_response_quality`.  If evaluation fails for an item,
        the ``scores`` entry contains a single key ``"error"``
        with a human-readable message.
        * ``aggregate`` - a summary statistics dictionary per metric with
        keys ``mean``, ``min``, ``max``, and ``count``.  Only numeric scores
        are aggregated; entries containing an ``"error"`` key are ignored.

    Notes
    -----
    * The function delegates to :func:`_load_dataset` for parsing the file.
    Unsupported formats or malformed JSON will raise an exception that is
    caught by this wrapper, resulting in an error dictionary.
    * If a dataset item lacks ``contexts``, the evaluator falls back to using
    the answer itself as the sole context.  This mirrors the behavior of
    :func:`evaluate_response_quality`.
    * The reference for BLEU/ROUGE is taken from the ``reference`` key if
    present; otherwise it defaults to ``expected_answer`` or ``answer``.
    * Metrics are aggregated only when a numeric score is returned; any
    ``"error"`` entries are ignored.  The aggregate dictionary therefore
    reflects the performance of successfully evaluated items only.
    """
    if not os.path.exists(dataset_path):
        return {"error": f"Dataset file not found: {dataset_path}"}

    questions = _load_dataset(dataset_path)
    if not questions:
        return {"error": "No questions loaded from dataset"}

    per_question: List[Dict[str, Any]] = []
    all_scores: Dict[str, List[float]] = {}

    for item in questions:
        q = item.get("question", "")
        a = item.get("answer", item.get("expected_answer", ""))
        ctxs = item.get("contexts", [])
        ref = item.get("reference", item.get("expected_answer", ""))

        if not a:
            per_question.append(
                {
                    "question": q,
                    "scores": {"error": "No answer provided for evaluation"},
                }
            )
            continue

        scores = evaluate_response_quality(q, a, ctxs if ctxs else [a], reference=ref)
        per_question.append({"question": q, "scores": scores})

        for metric, val in scores.items():
            if metric != "error" and isinstance(val, (int, float)):
                all_scores.setdefault(metric, []).append(val)

    # Compute aggregates
    aggregate: Dict[str, Dict[str, float]] = {}
    for metric, vals in all_scores.items():
        aggregate[metric] = {
            "mean": sum(vals) / len(vals) if vals else 0.0,
            "min": min(vals) if vals else 0.0,
            "max": max(vals) if vals else 0.0,
            "count": len(vals),
        }

    return {"per_question": per_question, "aggregate": aggregate}


def _load_dataset(path: str) -> List[Dict[str, Any]]:
    """Load evaluation questions from a JSON or plain-text file.

    Parameters
    ----------
    path : str
        Path to the dataset file.  The function accepts files ending in
        ``.json`` (a list of dictionaries) or any other extension treated as
        the legacy text format used by ``evaluation_dataset.txt``.

    Returns
    -------
    list[dict[str, Any]]
        A list of question objects.  Each object may contain the keys:
        ``question``, ``expected_answer`` (or ``answer``), and optionally
        ``category``.  For JSON files the original dictionary is returned;
        for text files a minimal mapping with those keys is constructed.

    Notes
    -----
    * The text parser treats lines starting with ``#`` or ``=`` as comments.
    Blank lines separate individual questions.
    * Lines beginning with ``Q:``/``Question:``, ``A:``/``Expected Answer:``,
    and ``Category:`` are extracted; the first occurrence of each field
    within a block is used.  Subsequent occurrences in the same block are
    ignored to avoid accidental duplication.
    * If the file cannot be read or parsed, an exception propagates to the
    caller.  The calling functions catch these exceptions and return an
    error dictionary instead.
    * When parsing text files, if a question block lacks an ``A:`` line,
    the evaluator will treat the answer as empty, which will later trigger
    an error in :func:`evaluate_response_quality`.
    """
    if path.endswith(".json"):
        with open(path, "r") as f:
            return json.load(f)

    # Parse plain-text format
    questions: List[Dict[str, Any]] = []
    current: Dict[str, Any] = {}

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("="):
                if current.get("question"):
                    questions.append(current)
                    current = {}
                continue

            if line.lower().startswith("q:") or line.lower().startswith("question:"):
                if current.get("question"):
                    questions.append(current)
                    current = {}
                current["question"] = line.split(":", 1)[1].strip()
            elif line.lower().startswith("a:") or line.lower().startswith(
                "expected answer:"
            ):
                current["expected_answer"] = line.split(":", 1)[1].strip()
            elif line.lower().startswith("category:"):
                current["category"] = line.split(":", 1)[1].strip()

    if current.get("question"):
        questions.append(current)

    return questions
