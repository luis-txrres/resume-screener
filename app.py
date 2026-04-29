"""
app.py - Resume Screening System Frontend (Streamlit)
"""

import streamlit as st      # for the frontend

# import functions from the backend 
from backend import (
    extract_text_from_pdf,
    get_index,
    upload_resume,
    search_resumes,
    delete_resume,
    list_resumes,
)

# page configuration 
st.set_page_config(
    page_title="Resume Screener",
    page_icon="🧑‍💼",
    layout="wide"
)

# css for the UI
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

# Header 
st.title("🧑‍💼 Resume Screening System")
st.caption("Upload resumes, then search for the best candidates using natural language.")

# Sidebar (optional but included anyway)
with st.sidebar:
    st.header("⚙️ Configuration")
    pinecone_key = st.text_input("Pinecone API Key", type="password", help="From app.pinecone.io")
    st.markdown("---")
    st.markdown("**How it works:**")
    st.markdown("1. Enter your Pinecone key above")
    st.markdown("2. Upload resumes in the **Upload** tab")
    st.markdown("3. Search candidates in the **Search** tab")
    st.markdown("4. View all stored resumes in the **Database** tab")
    st.markdown("---")
    st.caption("Embeddings run locally using `all-MiniLM-L6-v2`. No OpenAI key needed.")

# connect to the index (db) in pinecone 
index = None
if pinecone_key:
    try:
        with st.spinner("Connecting to Pinecone..."):
            index = get_index(pinecone_key)
        st.sidebar.success(" Connected to Pinecone")
    except Exception as e:
        st.sidebar.error(f" Connection failed: {e}")
else:
    st.info("Enter your Pinecone API key in the sidebar to get started.")
    st.stop()

# Tabs
tab_upload, tab_search, tab_db = st.tabs(["Upload Resumes", " Search Candidates", " Resume Database"])

# Tab  1: Upload
with tab_upload:            # while tab is active 
    st.subheader("Upload Resumes")
    st.caption("Upload one or more PDF resumes. They'll be embedded and stored in Pinecone.")

    # let user upload multiple files
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type="pdf",
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("Upload to Database", type="primary", use_container_width=True):
            progress = st.progress(0)
            results = []
            # i is the index
            # f is the actual file object 
            for i, f in enumerate(uploaded_files):
                with st.spinner(f"Processing {f.name}..."):
                    try:
                        text = extract_text_from_pdf(f)
                        # if text is empty 
                        if not text.strip():
                            results.append(("⚠️", f.name, "No text found — may be a scanned PDF"))
                            continue
                        name = upload_resume(index, f.name, text)   # upload resume
                        results.append(("✅", f.name, f"Uploaded as **{name}**"))
                    except Exception as e:
                        results.append(("❌", f.name, str(e)))
                progress.progress((i + 1) / len(uploaded_files))
            # show results sectioon and display results 
            st.markdown("---")
            st.subheader("Upload Results")
            for icon, fname, msg in results:
                st.markdown(f"{icon} **{fname}** — {msg}")


# Tab 2: Search 
with tab_search:        # while the tab is active 

    # UI layout 
    st.subheader("Search for Candidates")
    st.caption("Describe the ideal candidate in plain English. The system will rank resumes by relevance.")

    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input(
            "Search query",
            placeholder="e.g. Python developer with machine learning experience and 3+ years in data science"
        )
    with col2:
        # choose the number of results to return 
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
        with st.spinner("Searching resumes..."):    # display loading spinner while searching
            try:
                # search and return matches based on the query 
                matches = search_resumes(index, query, top_k=top_k)     
                if not matches:
                    st.warning("No resumes found. Upload some resumes first!")
                else:
                    st.success(f"Found {len(matches)} candidate(s) matching your query.")
                    st.markdown("---")

                    # loop through results 
                    # i is the index
                    # m is the match (each one is a dictionary)
                    for i, m in enumerate(matches):
                        score = m["score"]

                        # converts the numeric score and classifies it 
                        if score >= 70:
                            score_class = "score-high"
                            score_label = "Strong match"
                        elif score >= 50:
                            score_class = "score-mid"
                            score_label = "Moderate match"
                        else:
                            score_class = "score-low"
                            score_label = "Weak match"

                        # display each candidate 
                        # insert html with some css 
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

                        # let user see the preview if they want 
                        with st.expander(f"Preview — {m['name']}"):
                            st.text(m["preview"])

            # if anything happens return error                 
            except Exception as e:
                st.error(f"Search failed: {e}")
