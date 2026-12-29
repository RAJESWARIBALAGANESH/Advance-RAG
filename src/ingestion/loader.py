from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_community.document_loaders import PyPDFLoader, TextLoader

SUPPORTED = {".pdf", ".txt"}


def load_uploaded_files(uploaded_files):
    """Load uploaded PDF/TXT files and preserve source/page metadata."""
    documents = []
    for uploaded in uploaded_files:
        suffix = Path(uploaded.name).suffix.lower()
        if suffix not in SUPPORTED:
            raise ValueError(
                f"Unsupported file type {suffix or '(no extension)'}. "
                "Only PDF and TXT files are supported."
            )
        raw = uploaded.getvalue()
        if not raw:
            raise ValueError(f"{uploaded.name} is empty.")

        with TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir) / f"upload{suffix}"
            temp_path.write_bytes(raw)
            if suffix == ".pdf":
                loaded = PyPDFLoader(str(temp_path)).load()
            else:
                loaded = TextLoader(
                    str(temp_path), encoding="utf-8", autodetect_encoding=True
                ).load()

        for doc in loaded:
            doc.metadata["source"] = uploaded.name
            if suffix == ".txt":
                doc.metadata["page"] = 1
            documents.append(doc)

    if not documents:
        raise ValueError("No readable documents were uploaded.")
    return documents
