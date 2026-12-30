from RAG.pipeline.loader import extract_pdf_pages, clean_text
from RAG.pipeline.index_builder import build_index
from sentence_transformers import SentenceTransformer
import torch

pages = extract_pdf_pages(
    r"C:\Users\31059\OneDrive\桌面\文献\A-micro-chip-exploding-foil-initiator-based-on-printed-cir_2022_Defence-Tech.pdf"
)
pages = [clean_text(page) for page in pages]
print("Pages:", len(pages))
print(pages[0])
model = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
).to("cuda" if torch.cuda.is_available() else "cpu")
build_index("documents", "RAG\index", model)
