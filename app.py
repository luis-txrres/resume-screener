"""
app.py - Resume Screening System Frontend (Streamlit)
"""

import os
import streamlit as st
from backend import (
    extract_text_from_pdf,
    get_index,
    upload_resume,
    search_resumes,
    delete_resume,
    list_resumes,
)

# --- Page Config ---
st.set_page_config(
    page_title="Resume Screener",
    page_icon="🧑‍💼",
    layout="wide"
)

st.markdown("""
<style>
    .score-high  { color: #0f6e56; font-weight: 600; font-size: 1.1rem; }
    .score-mid   { color: #ba7517; font-weight: 600; font-size: 1.1rem; }
    .score-low   { color: #a32d2d; font-weight: 600; font-size: 1.1rem; }
    .candidate-card {
        border: 0.5px solid #ddd;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
        background: #fafafa;
    }
    .rank-badge {
        display: inline-block;
        background: #e8f0fe;
        color: #1a56db;
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 8px;
    }
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.title("🧑‍💼 Resume Screening System")
st.caption("Upload resumes, then search for the best candidates using natural language.")

# --- Sidebar: API Keys ---
with st.sidebar:
    st.header("⚙️ Configuration")
    # Auto-load from environment (Hugging Face secret), fall back to manual input
    pinecone_key = os.getenv("PINECONE_API_KEY", "")
    if not pinecone_key:
        pinecone_key = st.text_input("Pinecone API Key", type="password", help="From app.pinecone.io")
    else:
        st.success("✅ API key loaded automatically")
    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. Upload resumes in the **Upload** tab")
    st.markdown("2. Search candidates in the **Search** tab")
    st.markdown("3. View all stored resumes in the **Database** tab")
    st.markdown("---")
    st.caption("Embeddings run locally using `all-MiniLM-L6-v2`. No OpenAI key needed.")

# --- Connect to Pinecone ---
index = None
if pinecone_key:
    try:
        with st.spinner("Connecting to Pinecone..."):
            index = get_index(pinecone_key)
        st.sidebar.success("✅ Connected to Pinecone")
    except Exception as e:
        st.sidebar.error(f"❌ Connection failed: {e}")
else:
    st.info("👈 Enter your Pinecone API key in the sidebar to get started.")
    st.stop()

# --- Tabs ---
tab_upload, tab_search, tab_db = st.tabs(["📤 Upload Resumes", "🔍 Search Candidates", "🗄️ Resume Database"])

# =====================
# TAB 1: UPLOAD
# =====================
with tab_upload:
    st.subheader("Upload Resumes")
    st.caption("Upload one or more PDF resumes. They'll be embedded and stored in Pinecone.")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("⬆️ Upload to Database", type="primary", use_container_width=True):
            progress = st.progress(0)
            results = []
            for i, f in enumerate(uploaded_files):
                with st.spinner(f"Processing {f.name}..."):
                    try:
                        text = extract_text_from_pdf(f)
                        if not text.strip():
                            results.append(("⚠️", f.name, "No text found — may be a scanned PDF"))
                            continue
                        name = upload_resume(index, f.name, text)
                        results.append(("✅", f.name, f"Uploaded as **{name}**"))
                    except Exception as e:
                        results.append(("❌", f.name, str(e)))
                progress.progress((i + 1) / len(uploaded_files))

            st.markdown("---")
            st.subheader("Upload Results")
            for icon, fname, msg in results:
                st.markdown(f"{icon} **{fname}** — {msg}")

# =====================
# TAB 2: SEARCH
# =====================
with tab_search:
    st.subheader("Search for Candidates")
    st.caption("Describe the ideal candidate in plain English. The system will rank resumes by relevance.")

    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input(
            "Search query",
            placeholder="e.g. Python developer with machine learning experience and 3+ years in data science"
        )
    with col2:
        top_k = st.selectbox("Top results", [3, 5, 10], index=1)

    example_queries = [
        "Python and machine learning",
        "Project management and Agile",
        "Frontend developer with React",
        "Data analyst with SQL and Excel",
        "Recent graduate in Computer Science",
    ]
    st.caption("Examples: " + " · ".join(f"`{q}`" for q in example_queries))

    if st.button("🔍 Search", type="primary", use_container_width=True) and query:
        with st.spinner("Searching resumes..."):
            try:
                matches = search_resumes(index, query, top_k=top_k)
                if not matches:
                    st.warning("No resumes found. Upload some resumes first!")
                else:
                    st.success(f"Found {len(matches)} candidate(s) matching your query.")
                    st.markdown("---")
                    for i, m in enumerate(matches):
                        score = m["score"]
                        if score >= 70:
                            score_class = "score-high"
                            score_label = "Strong match"
                        elif score >= 50:
                            score_class = "score-mid"
                            score_label = "Moderate match"
                        else:
                            score_class = "score-low"
                            score_label = "Weak match"

                        with st.container():
                            st.markdown(f"""
                            <div class="candidate-card">
                                <span class="rank-badge">#{i+1}</span>
                                <strong style="font-size:1.05rem">{m['name']}</strong>
                                &nbsp;&nbsp;
                                <span class="{score_class}">{score}% — {score_label}</span>
                                <br/><small style="color:#666">{m['filename']}</small>
                            </div>
                            """, unsafe_allow_html=True)
                        with st.expander(f"Preview — {m['name']}"):
                            st.text(m["preview"])
            except Exception as e:
                st.error(f"Search failed: {e}")

# =====================
# TAB 3: DATABASE
# =====================
with tab_db:
    st.subheader("Stored Resumes")
    st.caption("All resumes currently stored in your Pinecone database.")

    if st.button("🔄 Refresh List"):
        st.rerun()

    try:
        resumes = list_resumes(index)
        if not resumes:
            st.info("No resumes in the database yet. Upload some in the Upload tab!")
        else:
            st.success(f"{len(resumes)} resume(s) in database")
            for r in resumes:
                with st.expander(f"👤 {r['name']} — {r['filename']}"):
                    st.text(r["preview"])
                    if st.button(f"🗑️ Delete {r['name']}", key=f"del_{r['filename']}"):
                        delete_resume(index, r["filename"])
                        st.success(f"Deleted {r['name']}")
                        st.rerun()
    except Exception as e:
        st.error(f"Could not load resumes: {e}")
