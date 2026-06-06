from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


def load_and_chunk_pdf(file_path: str, chunk_size=500, overlap=50):
    """Read PDF and split into overlapping text chunks."""
    reader = PdfReader(file_path)
    raw_text = " ".join([page.extract_text() or "" for page in reader.pages])

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap
    )
    return splitter.split_text(raw_text)


# Load model (MiniLM is light + fast, good balance)
model = SentenceTransformer("all-MiniLM-L6-v2")

# Load + embed both PDFs
PHC_DOCS = {
    "progress1": "app/static/hecta_history.pdf",
    "progress2": "app/static/hecta_progress.pdf",
}

all_chunks = []
embeddings = []
doc_map = {}

for name, path in PHC_DOCS.items():
    chunks = load_and_chunk_pdf(path)
    chunk_embeddings = model.encode(chunks, convert_to_numpy=True)

    for i, emb in enumerate(chunk_embeddings):
        all_chunks.append(emb)
        doc_map[len(all_chunks) - 1] = {"doc": name, "text": chunks[i]}
