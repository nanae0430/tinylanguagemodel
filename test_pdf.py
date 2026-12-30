from RAG.pipeline.loader import extract_pdf_pages, clean_text

pages = extract_pdf_pages(
    r"C:\Users\31059\OneDrive\桌面\文献\A-micro-chip-exploding-foil-initiator-based-on-printed-cir_2022_Defence-Tech.pdf"
)
pages = [clean_text(page) for page in pages]
print("Pages:", len(pages))
print(pages[0])
