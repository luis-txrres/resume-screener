"""
backend.py - Resume extraction, embedding, and Pinecone vector DB operations
"""

import pdfplumber       # read and extract text from files 
import re               # to clean and format text 
from pinecone import Pinecone, ServerlessSpec       # to connect to pinecone 
from sentence_transformers import SentenceTransformer   # convert text to vector embeddings 

# Embedding model
_model = None
def get_model():
    global _model
    if _model is None:      
        _model = SentenceTransformer("all-MiniLM-L6-v2")        # load the embedding model 
    return _model

# pdf extraction 
# returns a long string 
def extract_text_from_pdf(file) -> str:
    """Extract all text from an uploaded PDF file object."""
    text_parts = []
    with pdfplumber.open(file) as pdf:      # for every page in the pdf, extract text
                                            # and append it to text_parts
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text_parts.append(t)
    return "\n\n".join(text_parts)

# function that attempts to find the person's name 
def parse_candidate_name(text: str, filename: str) -> str:
    """Try to extract candidate name from resume text, fall back to filename."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    # want to find the first non empty line that looks like a name 
    # checks the first 5 lines because names are usually at the top 
    for line in lines[:5]:
        words = line.split()    # split every line into a list of words 

        # if the list is between 2-4 words, and each words starts with a capital
        # and none of the words are digits, then return the list (name)
        if 2 <= len(words) <= 4 and all(w[0].isupper() for w in words if w) and not any(c.isdigit() for c in line):
            return line
    # Fall back to filename without extension
    return filename.replace(".pdf", "").replace("_", " ").replace("-", " ").title()

# Pinecone connection operations
INDEX_NAME = "resume-screener"          # name of the pinecone (db) name 
DIMENSION = 384  # all-MiniLM-L6-v2 output size

def get_index(api_key: str):
    """Connect to Pinecone and return the index, creating it if needed."""
    pc = Pinecone(api_key=api_key)
    existing = [i.name for i in pc.list_indexes()]
    if INDEX_NAME not in existing:      # if our index is not in the list of pinecone 
                                        # indices, then create one 
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
    return pc.Index(INDEX_NAME)         # return the index 

# convert a piece of text to a numerical vector --> embedding!!
def embed_text(text: str) -> list[float]:
    """Convert text to an embedding vector."""
    model = get_model()
    return model.encode(text, normalize_embeddings=True).tolist()

# convert text pdf to vector embedding and store in pinecone
def upload_resume(index, filename: str, text: str) -> str:
    """Embed and upsert a resume into Pinecone. Returns the candidate name."""
    name = parse_candidate_name(text, filename)         # extract name 
    vector = embed_text(text)                           # convert resume to embedding 

    # Use filename as ID 
    doc_id = re.sub(r"[^a-zA-Z0-9_-]", "_", filename)
    index.upsert(vectors=[{         # insert if new, update if exists 
        "id": doc_id,
        "values": vector,
        "metadata": {
            "filename": filename,
            "name": name,
            "preview": text[:500]  # store snippet for display
        }
    }])
    return name

# search for resumes and return them 
def search_resumes(index, query: str, top_k: int = 5) -> list[dict]:
    """Search for resumes matching a query. Returns list of results."""
    query_vector = embed_text(query)        # convert query to vector 
    results = index.query(                  # compare query vector with stored vectors 
        vector=query_vector,
        top_k=top_k,
        include_metadata=True
    )
    matches = []
    for match in results.matches:           # format matches from results 
        matches.append({
            "name": match.metadata.get("name", "Unknown"),
            "filename": match.metadata.get("filename", ""),
            "score": round(match.score * 100, 1),  # convert to percentage
            "preview": match.metadata.get("preview", "")
        })
    return matches      # returns a list of dictionaries 

def delete_resume(index, filename: str):
    """Delete a resume from Pinecone by filename."""
    doc_id = re.sub(r"[^a-zA-Z0-9_-]", "_", filename)       # find a unique id 
    index.delete(ids=[doc_id])                              # remove vector with that id 

def list_resumes(index) -> list[dict]:
    """List all resumes stored in Pinecone."""
    try:
        # find total number of vectors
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
        # return formated dictionaries of each resume 
        return [
            {
                "name": m.metadata.get("name", "Unknown"),
                "filename": m.metadata.get("filename", ""),
                "preview": m.metadata.get("preview", "")
            }
            for m in results.matches
        ]
    except Exception:
        return []   # if anything crashes, return nothing 
