"""
backend.py - Resume extraction, embedding, and Pinecone vector DB operations
"""

import pdfplumber
import re
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

# --- Embedding model (runs locally, no API key needed) ---
_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model

# --- PDF Extraction ---

def extract_text_from_pdf(file) -> str:
    """Extract all text from an uploaded PDF file object."""
    text_parts = []
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text_parts.append(t)
    return "\n\n".join(text_parts)

def parse_candidate_name(text: str, filename: str) -> str:
    """Try to extract candidate name from resume text, fall back to filename."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    # Heuristic: first non-empty line that looks like a name (2-4 words, no digits)
    for line in lines[:5]:
        words = line.split()
        if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words if w) and not any(c.isdigit() for c in line):
            return line
    # Fall back to filename without extension
    return filename.replace(".pdf", "").replace("_", " ").replace("-", " ").title()

# --- Pinecone Operations ---

INDEX_NAME = "resume-screener"
DIMENSION = 384  # all-MiniLM-L6-v2 output size

def get_index(api_key: str):
    """Connect to Pinecone and return the index, creating it if needed."""
    pc = Pinecone(api_key=api_key)
    existing = [i.name for i in pc.list_indexes()]
    if INDEX_NAME not in existing:
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
    return pc.Index(INDEX_NAME)

def embed_text(text: str) -> list[float]:
    """Convert text to an embedding vector."""
    model = get_model()
    return model.encode(text, normalize_embeddings=True).tolist()

def upload_resume(index, filename: str, text: str) -> str:
    """Embed and upsert a resume into Pinecone. Returns the candidate name."""
    name = parse_candidate_name(text, filename)
    vector = embed_text(text)
    # Use filename as ID (sanitized)
    doc_id = re.sub(r"[^a-zA-Z0-9_-]", "_", filename)
    index.upsert(vectors=[{
        "id": doc_id,
        "values": vector,
        "metadata": {
            "filename": filename,
            "name": name,
            "preview": text[:500]  # store snippet for display
        }
    }])
    return name

def search_resumes(index, query: str, top_k: int = 5) -> list[dict]:
    """Search for resumes matching a query. Returns list of results."""
    query_vector = embed_text(query)
    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True
    )
    matches = []
    for match in results.matches:
        matches.append({
            "name": match.metadata.get("name", "Unknown"),
            "filename": match.metadata.get("filename", ""),
            "score": round(match.score * 100, 1),  # convert to percentage
            "preview": match.metadata.get("preview", "")
        })
    return matches

def delete_resume(index, filename: str):
    """Delete a resume from Pinecone by filename."""
    doc_id = re.sub(r"[^a-zA-Z0-9_-]", "_", filename)
    index.delete(ids=[doc_id])

def list_resumes(index) -> list[dict]:
    """List all resumes stored in Pinecone."""
    try:
        stats = index.describe_index_stats()
        total = stats.total_vector_count
        if total == 0:
            return []
        # Fetch all by querying with a zero vector
        results = index.query(
            vector=[0.0] * DIMENSION,
            top_k=min(total, 100),
            include_metadata=True
        )
        return [
            {
                "name": m.metadata.get("name", "Unknown"),
                "filename": m.metadata.get("filename", ""),
                "preview": m.metadata.get("preview", "")
            }
            for m in results.matches
        ]
    except Exception:
        return []
