"""OCR receipts, save their text, then identify purchased items with RAG.

Install dependencies with: pip install chromadb openai

The Nautilus endpoint and model default to the values used in hw4:
    https://ellm.nrp-nautilus.io/v1
    gpt-oss
Set NRP_API_KEY in the environment or ~/.bashrc before running.

Run: python llm_ocr_rag.py
Optional: python llm_ocr_rag.py --receipts-dir /path/to/receipts
"""

import argparse
import os
import subprocess
from pathlib import Path

import chromadb
from openai import OpenAI
import pytesseract
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
REFERENCE_FILE = SCRIPT_DIR / "true_receipt_contents.txt"
EXTRACTED_FILE = SCRIPT_DIR / "extracted_receipt_contents.txt"
DEFAULT_RECEIPTS_DIR = SCRIPT_DIR.parent / "vision_cpsc254" / "datasets" / "receipts"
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


def extract_receipt_text(receipts_dir: Path) -> str:
    """Run Tesseract on each receipt image and save/return all OCR text."""
    if not receipts_dir.is_dir():
        raise FileNotFoundError(
            f"Receipt image directory not found: {receipts_dir}\n"
            "Pass its location with --receipts-dir."
        )

    image_extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    image_paths = sorted(
        path for path in receipts_dir.iterdir()
        if path.is_file() and path.suffix.lower() in image_extensions
    )
    if not image_paths:
        raise FileNotFoundError(f"No receipt images found in {receipts_dir}")

    receipt_sections = []
    for image_path in image_paths:
        print(f"Running OCR: {image_path.name}")
        with Image.open(image_path) as image:
            text = pytesseract.image_to_string(image).strip()
        receipt_sections.append(f"===== {image_path.name} =====\n{text}")

    extracted_text = "\n\n".join(receipt_sections) + "\n"
    EXTRACTED_FILE.write_text(extracted_text, encoding="utf-8")
    print(f"Saved OCR text for {len(image_paths)} receipt(s) to {EXTRACTED_FILE}")
    return extracted_text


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


def answer_query(query: str, context: str, extracted_text: str) -> str:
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
                    "Identify purchased items from the OCR text. Use the reference "
                    "receipt passages to match or correct OCR errors when supported. "
                    "List items by receipt, with prices when available. Include a "
                    "Total for each receipt only when supported by the text. Do not "
                    "invent missing details; mark uncertain readings as uncertain."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"OCR text extracted from receipt images:\n{extracted_text}\n\n"
                    f"Relevant reference receipt passages:\n{context}\n\n"
                    f"Task: {query}"
                ),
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
    parser.add_argument(
        "--receipts-dir",
        type=Path,
        default=DEFAULT_RECEIPTS_DIR,
        help=f"Directory of receipt images (default: {DEFAULT_RECEIPTS_DIR})",
    )
    parser.add_argument(
        "--query",
        default="Identify and list all purchased items from each receipt, including prices when readable.",
        help="Question/task for the LLM (defaults to listing purchased items)",
    )
    args = parser.parse_args()

    extracted_text = extract_receipt_text(args.receipts_dir.resolve())
    chunks = load_reference()
    print(f"Loaded {len(chunks)} reference chunk(s) from {REFERENCE_FILE.name}.")

    query = args.query.strip()
    if not query:
        raise SystemExit("Please provide a non-empty question.")

    context = retrieve_context(f"{query}\n{extracted_text}", chunks)
    if not context:
        raise SystemExit("Chroma did not return any matching reference text.")
    print("\nPurchased items identified with RAG:\n" + answer_query(query, context, extracted_text))


if __name__ == "__main__":
    main()
