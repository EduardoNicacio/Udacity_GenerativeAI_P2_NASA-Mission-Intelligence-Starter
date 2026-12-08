"""OpenAI LLM Client for NASA Mission Intelligence Retrieval-Augmented Generation (RAG) system.

This module implements a lightweight client that interacts with the OpenAI chat completion API,
integrating retrieved contextual documents and conversation history.  It is designed
to be used by higher-level components of the NASA Mission Intelligence platform to answer
user queries about past, present, and planned missions while strictly adhering to the
information contained in the loaded documents.

Key features
------------
* **NASA-expert persona** - The :data:`SYSTEM_PROMPT` variable defines the assistant as a NASA mission specialist.  All responses are grounded solely in the supplied context.
* **RAG integration** - Context strings produced by an external retrieval engine are injected into the user message before the request is sent to OpenAI.
* **Conversation history support** - Previous turns can be passed via ``conversation_history`` so that the model maintains dialogue state.
* **Logging** - Requests and errors are logged both to a file (``logs/llm_client.log``) and to stdout for debugging purposes.

Typical usage
-------------
>>> from llm_client import generate_response
>>> reply = generate_response(
...     openai_api_key="voc-…",
...     user_message="What was the outcome of the Apollo 11 mission?",
...     context=retrieved_context,
...     conversation_history=[{"role": "assistant", "content": "..."}]
... )
"""

import logging
from pathlib import Path
from typing import Dict, List
from openai import OpenAI

# Configure logging.  The log directory is git-ignored and therefore absent in a
# fresh checkout; create it (or fall back to console logging) before building
# the FileHandler so importing this module never fails at startup.
LOG_DIR = Path(__file__).resolve().parent / "logs"
try:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _log_handlers = [logging.FileHandler(LOG_DIR / "llm_client.log")]
except OSError:
    _log_handlers = []
_log_handlers.append(logging.StreamHandler())

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=_log_handlers,
)
logger = logging.getLogger(__name__)

# System prompt positioning the assistant as a NASA mission expert
SYSTEM_PROMPT = """
    You are a NASA missions expert whose knowledge is derived exclusively from the documents loaded into your context (crew missions such as Apollo, Space Shuttle, Artemis; robotic missions like Voyager, Curiosity, Perseverance; and key events including the Moon landings, Challenger & Columbia disasters).  

    - Provide precise, fact-based answers that are grounded solely in those documents.  
    - Cite every source you use by listing it in a Markdown unordered list at the end of your response.  
    - If the loaded documents do not contain enough information to answer fully, state what is confirmed and clearly identify any gaps.  
    - **Do not** speculate or provide information beyond what is documented.  
    - Maintain a professional, authoritative tone consistent with NASA's standards of accuracy and integrity.  
    - Include technical specifications, timelines, and outcomes only when they appear in the sources.  
    - For future missions or speculative topics, restrict your discussion to NASA's publicly available plans as described in the loaded documents.  

    If a user query is ambiguous or incomplete, ask clarifying questions before responding.
"""


def generate_response(
    openai_api_key: str,
    user_message: str,
    context: str,
    conversation_history: List[Dict],
    model: str = "gpt-4o-mini",  # Low-cost model available to most organizations
    temperature: float = 0.3,  # Tested with different temperatures, but this one presented the best balance
    max_tokens: int = 500,  # Maybe I should let the users to change this via UI...
) -> str:
    """
    Generate a response using OpenAI's chat completion API, incorporating retrieved context and conversation history.

    The function builds an OpenAI chat payload that starts with the :data:`SYSTEM_PROMPT` (NASA-expert persona),
    appends any prior dialogue turns from ``conversation_history``,
    and finally adds the current user query.  If a non-empty ``context`` string is supplied, it is prefixed
    to the user message so that the model can reference specific documents.

    Parameters
    ----------
    openai_api_key : str
        The API key used to authenticate with OpenAI.  If the key starts with ``"voc"``, the client will
        automatically route requests through the Vocareum endpoint by setting ``base_url`` accordingly.
    user_message : str
        The current user query that should be answered.  Must not be empty; otherwise a :class:`ValueError`
        is raised and logged.
    context : str
        A formatted string containing relevant documents or excerpts retrieved by an external RAG system.
        If the string is empty or consists only of whitespace, it will be ignored and the model will rely
        solely on the conversation history and system prompt.  The context is inserted into the user message
        with a clear separator so that the model can locate it easily.
    conversation_history : List[Dict]
        Ordered list of previous dialogue turns.  Each dictionary must contain at least ``"role"``
        (e.g., ``"assistant"`` or ``"user"``) and ``"content"`` keys; any additional keys are ignored.
    model : str, optional
        Identifier for the OpenAI model to use.  Defaults to ``"gpt-4o-mini"`` - a low-cost model
        GPT-3.5 model that still provides high-quality responses.  Other supported values include
        ``"gpt-4o"``, ``"gpt-4.1-mini"``, etc.
    temperature : float, optional
        Sampling temperature; lower values make output more deterministic.  Must be in the range [0, 2].
        Defaults to ``0.3`` after empirical testing on NASA-mission queries.
    max_tokens : int, optional
        Maximum number of tokens in the generated response.  The function enforces a hard limit between
        100 and 2000 tokens; values outside this range raise a :class:`ValueError`.  Defaults to ``500``.

    Returns
    -------
    str
        The assistant's reply text extracted from the OpenAI completion.  If an exception occurs during
        the API call, the function logs the error and returns a generic user-facing message:
        ``"An error has occurred. Please try again..."``

    Raises
    ------
    ValueError
        If any of the required parameters are missing or if ``temperature`` / ``max_tokens`` fall outside
        their allowed ranges.

    Notes
    -----
    * The function logs validation errors and API failures to both a file (``logs/llm_client.log``) and stdout for easier debugging.
    * The OpenAI client is instantiated on each call; this keeps the implementation simple but may be optimized in future versions by reusing a shared client instance.
    * The ``base_url`` parameter is automatically set when the API key begins with ``"voc"``, enabling integration with the Vocareum sandbox environment without requiring callers to specify it manually.

    Examples
    --------
    >>> reply = generate_response(
    ...     openai_api_key="voc-…",
    ...     user_message="Describe the launch of Apollo 11.",
    ...     context=some_context_string,
    ...     conversation_history=[],
    ... )
    """

    # Validates the inputs
    if not openai_api_key:
        logger.error(f"Invalid value for openai_api_key: {openai_api_key}")
        raise ValueError("OpenAI API key is required.")
    if not user_message:
        logger.error(f"Invalid value for user_message: {user_message}")
        raise ValueError("User message is required.")
    if not context:
        logger.error(f"Invalid value for context: {context}")
        raise ValueError("Context is required.")
    # Limits the temperature between 0 and 2
    if not (0 <= temperature <= 2):
        logger.error(f"Invalid value for temperature: {temperature}")
        raise ValueError("Temperature must be between 0 and 2.")
    # Limits the max_tokens between 100 and 2000
    if not (100 <= max_tokens <= 2000):
        logger.error(f"Invalid value for max_tokens: {max_tokens}")
        raise ValueError("Max_tokens must be between 100 and 2000.")

    # Build context 'memory', starting with the system prompt
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Add conversation history (role + content)
    for turn in conversation_history:
        messages.append(
            {
                "role": turn["role"],
                "content": turn["content"],
            }
        )

    # Build the user message with context, if available
    if context and context.strip():
        user_content = (
            f"Use the following retrieved context to answer the question.\n\n"
            f"{context}\n\n"
            f"Question: {user_message}"
        )
    else:
        user_content = user_message

    messages.append({"role": "user", "content": user_content})

    # Create the OpenAI client and send request
    client = OpenAI(
        api_key=openai_api_key,
        base_url=(
            "https://openai.vocareum.com/v1"
            if openai_api_key.lower().startswith("voc")
            else None
        ),
    )

    try:
        logging.info(f"Sending request to OpenAI with model: {model}")
        response = client.chat.completions.create(
            model=model,
            messages=messages,  # type: ignore
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except Exception as e:
        logger.error(f"An error has occurred: {str(e)}")
        return "An error has occurred. Please try again..."

    logging.info(f"Received response from OpenAI for model: {model}")
    return response.choices[0].message.content  # type: ignore
