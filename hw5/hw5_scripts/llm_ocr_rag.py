"""Answer questions about OCR'd receipts using Chroma retrieval and gpt-oss.

Install dependencies with: pip install chromadb openai

The Nautilus endpoint and model default to the values used in hw4:
    https://ellm.nrp-nautilus.io/v1
    gpt-oss
Set NRP_API_KEY in the environment or ~/.bashrc before running.

Run: python llm_ocr_rag.py --query "What items were purchased?"
"""

import argparse
import os
import subprocess
from pathlib import Path

import chromadb
from openai import OpenAI


SCRIPT_DIR = Path(__file__).resolve().parent
REFERENCE_FILE = SCRIPT_DIR / "true_receipt_contents.txt"
CHROMA_DIR = SCRIPT_DIR / "chroma_receipt_db"
COLLECTION_NAME = "receipt_reference"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
DEFAULT_BASE_URL = "https://ellm.nrp-nautilus.io/v1"
DEFAULT_MODEL = "gpt-oss"
NAUTILUS_SETTINGS = (
    "OPENAI_BASE_URL",
    "NAUTILUS_BASE_URL",
    "OPENAI_API_KEY",
    "NRP_API_KEY",
    "GPT_OSS_MODEL",
)


def split_into_chunks(text: str) -> list[str]:
    """Split reference text into overlapping chunks, preferring line breaks."""
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        if end < len(text):
            line_break = text.rfind("\n", start, end)
            if line_break > start + CHUNK_SIZE // 2:
                end = line_break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks


def load_reference() -> list[str]:
    if not REFERENCE_FILE.is_file():
        raise FileNotFoundError(
            f"Reference file not found: {REFERENCE_FILE}\n"
            "Place true_receipt_contents.txt beside llm_ocr_rag.py."
        )
    chunks = split_into_chunks(REFERENCE_FILE.read_text(encoding="utf-8"))
    if not chunks:
        raise ValueError(f"Reference file is empty: {REFERENCE_FILE}")
    return chunks


def retrieve_context(query: str, chunks: list[str]) -> str:
    """Index reference chunks in local Chroma and retrieve relevant passages."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    # Rebuild this small collection each run so edits to the reference file
    # are reflected immediately and stale chunks are not retained.
    existing = collection.get()
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
    ids = [f"receipt-chunk-{i}" for i in range(len(chunks))]
    collection.add(ids=ids, documents=chunks)

    result = collection.query(query_texts=[query], n_results=min(4, len(chunks)))
    documents = result.get("documents", [[]])[0]
    return "\n\n--- Retrieved passage ---\n\n".join(documents)


def answer_query(query: str, context: str) -> str:
    settings = load_nautilus_settings()
    base_url = (
        settings.get("OPENAI_BASE_URL")
        or settings.get("NAUTILUS_BASE_URL")
        or DEFAULT_BASE_URL
    )
    api_key = settings.get("NRP_API_KEY") or settings.get("OPENAI_API_KEY")
    model = settings.get("GPT_OSS_MODEL") or DEFAULT_MODEL
    missing = [name for name, value in (
        ("NRP_API_KEY or OPENAI_API_KEY", api_key),
    ) if not value]
    if missing:
        raise RuntimeError(
            "Set these environment variables using the values provided for "
            f"your Nautilus deployment: {', '.join(missing)}"
        )

    llm = OpenAI(base_url=base_url, api_key=api_key)
    response = llm.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer using only the supplied reference receipt text. "
                    "The reference may contain transcription errors. Preserve "
                    "uncertainty; do not invent items, prices, or store names. "
                    "If the reference does not contain the answer, say so."
                ),
            },
            {
                "role": "user",
                "content": f"Reference receipt passages:\n{context}\n\nQuestion: {query}",
            },
        ],
        temperature=0,
    )
    return response.choices[0].message.content or "(The model returned no text.)"


def load_nautilus_settings() -> dict[str, str]:
    """Read settings from the environment, falling back to ~/.bashrc.

    bashrc is sourced in a subprocess because it is shell code, not a dotenv
    file. Only the three named variables are returned, and their values are
    never printed by this program.
    """
    settings = {name: os.environ.get(name, "") for name in NAUTILUS_SETTINGS}
    if all(settings.values()):
        return settings

    bashrc = Path.home() / ".bashrc"
    if not bashrc.is_file():
        return settings

    # NUL separators safely preserve spaces and punctuation in credential
    # values. Variable names are fixed here rather than interpolated from input.
    shell_command = (
        'source "$HOME/.bashrc"; '
        'printf "%s\\0%s\\0%s\\0%s\\0%s\\0%s\\0%s\\0%s\\0%s\\0%s\\0" '
        '"${OPENAI_BASE_URL-}" "${NAUTILUS_BASE_URL-}" '
        '"${OPENAI_API_KEY-}" "${NRP_API_KEY-}" "${GPT_OSS_MODEL-}"'
    )
    try:
        result = subprocess.run(
            ["bash", "-c", shell_command],
            check=False,
            capture_output=True,
            text=False,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return settings

    if result.returncode != 0:
        return settings
    values = result.stdout.split(b"\0")
    if len(values) < len(NAUTILUS_SETTINGS) + 1:
        return settings
    for name, value in zip(NAUTILUS_SETTINGS, values):
        if not settings[name] and value:
            settings[name] = value.decode("utf-8", errors="replace")
    return settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", help="Question to ask about the receipts")
    args = parser.parse_args()

    chunks = load_reference()
    print(f"Loaded {len(chunks)} reference chunk(s) from {REFERENCE_FILE.name}.")

    query = args.query or input("Ask a question about the receipts: ").strip()
    if not query:
        raise SystemExit("Please provide a non-empty question.")

    context = retrieve_context(query, chunks)
    if not context:
        raise SystemExit("Chroma did not return any matching reference text.")
    print("\nAnswer:\n" + answer_query(query, context))


if __name__ == "__main__":
    main()
