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


# Lazy model and data initialization
_model = None
_all_chunks = None
_doc_map = None


def get_model():
    """Get or create the SentenceTransformer model."""
    global _model
    if _model is None:
        print("Loading SentenceTransformer model...")
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        print("Model loaded successfully")
    return _model


def load_phc_docs():
    """Load and embed PHC documents on first access."""
    global _all_chunks, _doc_map
    if _all_chunks is None:
        print("Loading PHC documents...")
        model = get_model()
        PHC_DOCS = {
            "progress1": "app/static/hecta_history.pdf",
            "progress2": "app/static/hecta_progress.pdf",
        }

        _all_chunks = []
        _doc_map = {}

        for name, path in PHC_DOCS.items():
            chunks = load_and_chunk_pdf(path)
            chunk_embeddings = model.encode(chunks, convert_to_numpy=True)

            for i, emb in enumerate(chunk_embeddings):
                _all_chunks.append(emb)
                _doc_map[len(_all_chunks) - 1] = {"doc": name, "text": chunks[i]}
        print("PHC documents loaded successfully")

    return _all_chunks, _doc_map


# Provide direct access to lazy loaders
get_model = get_model
load_phc_docs = load_phc_docs


# Module-level variables that trigger lazy loading when accessed
class _LazyChunks:
    def __iter__(self):
        load_phc_docs()
        return iter(_all_chunks)
    def __getitem__(self, key):
        load_phc_docs()
        return _all_chunks[key]
    def __len__(self):
        load_phc_docs()
        return len(_all_chunks)

class _LazyDocMap:
    def __getitem__(self, key):
        load_phc_docs()
        return _doc_map[key]
    def __contains__(self, key):
        load_phc_docs()
        return key in _doc_map
    def keys(self):
        load_phc_docs()
        return _doc_map.keys()

all_chunks = _LazyChunks()
doc_map = _LazyDocMap()
