from pathlib import Path
import hashlib
from .schema import Document
import json, re, pymupdf, unicodedata


def extract_pdf_pages(path: str) -> list[str]:
    with pymupdf.open(path) as pdf:
        return [page.get_text() for page in pdf]


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def load_documents(directory: str) -> list[Document]:

    documents = []
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative_path = path.relative_to(root).as_posix()
        doc_id = hashlib.sha256(relative_path.encode("utf-8")).hexdigest()
        if path.suffix.lower() in [".txt", ".md"]:
            text = path.read_text("utf-8")
            metadata = {}
            documents.append(Document(doc_id, relative_path, text, metadata))
        elif path.suffix.lower() == ".pdf":
            pages = [clean_text(page) for page in extract_pdf_pages(path)]
            for page_num, text in enumerate(pages, start=1):
                metadata = {"page": page_num}
                documents.append(Document(doc_id, relative_path, text, metadata))

    return documents


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        datas = [json.loads(line) for line in f if line.strip()]
    return [
        Document(
            doc_id=data["_id"],
            source=f'{Path(path).name}#{data["_id"]}',
            text="\n".join(
                part for part in [data.get("title", ""), data.get("text", "")] if part
            ),
        )
        for data in datas
    ]
