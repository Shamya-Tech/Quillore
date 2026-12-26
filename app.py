
import streamlit as st
import hashlib
import html
from pathlib import Path

import pymupdf

from answer import answer_question
from ingestion import (
    ingest_pdf,
    remove_pdf,
    get_indexed_documents
)
from pdf_highlighter import show_highlighted_pdf
from topology import extract_topology, render_topology


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Quillore | Research Workspace",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploaded_pdfs"
UPLOAD_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# UI THEME
# --------------------------------------------------

st.markdown("""
<style>
:root {
    --bg: #0B1020;
    --surface: #111A2E;
    --border: #293B54;
    --text: #F0F4FC;
    --muted: #9BAAC3;
    --teal: #62E6CF;
    --lavender: #B9A5FF;
}

.stApp {
    background:
        radial-gradient(ellipse at 85% 0%,
            rgba(98,230,207,.09), transparent 32%),
        radial-gradient(ellipse at 15% 20%,
            rgba(185,165,255,.08), transparent 30%),
        var(--bg);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #0D1527;
    border-right: 1px solid var(--border);
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: var(--text) !important;
    letter-spacing: -.5px;
}

p, label, li {
    color: var(--text);
}

.ql-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 28px;
}

.ql-logo {
    width: 46px;
    height: 46px;
    border-radius: 15px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #08151C;
    font-size: 25px;
    font-weight: 800;
    background: linear-gradient(135deg, #62E6CF, #B9A5FF);
}

.ql-brand-name {
    font-size: 24px;
    font-weight: 800;
    color: #F0F4FC;
}

.ql-brand-caption {
    font-size: 11px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #8FA3BF;
}

.ql-hero {
    padding: 32px;
    border: 1px solid #2B4057;
    border-radius: 24px;
    background:
        radial-gradient(circle at 88% 10%,
            rgba(98,230,207,.14), transparent 32%),
        linear-gradient(120deg, #15223A, #121B31 58%, #19213A);
    margin-bottom: 25px;
}

.ql-eyebrow {
    color: var(--teal);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.ql-hero-title {
    font-size: clamp(30px, 4vw, 44px);
    font-weight: 800;
    line-height: 1.2;
    margin: 15px 0;
    color: #F4F7FF;
}

.ql-gradient {
    background: linear-gradient(90deg, #62E6CF, #B9A5FF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.ql-description {
    max-width: 650px;
    color: #AAB8D0;
    font-size: 15px;
    line-height: 1.8;
}

.ql-stat {
    display: inline-block;
    padding: 15px 20px;
    min-width: 220px;
    border: 1px solid #2A4055;
    border-radius: 16px;
    background: #142238;
    margin: 0 0 28px;
}

.ql-stat-label {
    color: var(--muted);
    font-size: 12px;
}

.ql-stat-value {
    font-size: 25px;
    font-weight: 800;
}

.ql-section-title {
    font-size: 21px;
    font-weight: 800;
    margin-bottom: 5px;
}

.ql-section-subtitle {
    color: #91A2BD;
    font-size: 13px;
    line-height: 1.7;
    margin-bottom: 18px;
}

.ql-document {
    background: linear-gradient(135deg, #142238, #111A2C);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 13px;
    margin: 9px 0;
}

.ql-document-label {
    color: #8FA3BF;
    font-size: 10px;
    letter-spacing: 1px;
    margin-bottom: 6px;
}

.ql-document-name {
    color: #E8EEF9;
    font-size: 13px;
    font-weight: 600;
    overflow-wrap: anywhere;
}

.ql-empty {
    padding: 22px 14px;
    border: 1px dashed #34445E;
    border-radius: 14px;
    text-align: center;
    color: var(--muted);
    line-height: 1.8;
}

.stButton > button {
    border: 1px solid #344760;
    border-radius: 10px;
    color: #DDE7F6;
    background: #17243A;
    font-weight: 600;
}

.stButton > button:hover {
    border-color: var(--teal);
    color: var(--teal);
    background: #1A2B40;
}

.stTextInput input,
.stTextArea textarea {
    background: #111B2E !important;
    color: #F0F4FC !important;
    border-color: #344760 !important;
}

[data-testid="stChatMessage"] {
    background: rgba(23,35,58,.7);
    border: 1px solid var(--border);
    border-radius: 15px;
    margin-bottom: 12px;
}

[data-testid="stChatInput"] {
    border: 1px solid #344760;
    border-radius: 14px;
    background: #111B2E;
}

[data-testid="stChatInput"] textarea {
    color: #F0F4FC !important;
}

[data-testid="stFileUploader"] {
    border: 1px dashed #40516C;
    border-radius: 14px;
    padding: 8px;
    background: rgba(19,30,49,.65);
}

.ql-footer {
    text-align: center;
    color: #71839F;
    font-size: 11px;
    letter-spacing: .5px;
    margin-top: 40px;
    padding-top: 20px;
    border-top: 1px solid #22314A;
}

#MainMenu, footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "messages": [],
    "documents": [],
    "processed_uploads": set(),
    "selected_source": None,
    "topology_html": None,
    "topology_source": None,
    "topology_error": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# DOCUMENT LIBRARY
# --------------------------------------------------

def load_documents():
    documents = []

    try:
        indexed = get_indexed_documents()

        if isinstance(indexed, dict):
            for document_id, name in indexed.items():
                matching_file = None

                for file in UPLOAD_DIR.iterdir():
                    if (
                        file.is_file()
                        and file.name.startswith(
                            str(document_id)[:12] + "_"
                        )
                    ):
                        matching_file = str(file)
                        break

                documents.append({
                    "name": name,
                    "hash": str(document_id),
                    "path": matching_file
                })

    except Exception as error:
        st.sidebar.warning(
            f"Could not load documents: {error}"
        )

    return documents


if not st.session_state.documents:
    st.session_state.documents = load_documents()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("""
    <div class="ql-brand">
        <div class="ql-logo">Q</div>
        <div>
            <div class="ql-brand-name">Quillore</div>
            <div class="ql-brand-caption">Research workspace</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="ql-section-title">Your library</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="ql-section-subtitle">'
        'Upload academic PDFs to explore their content.'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded_files = st.file_uploader(
        "Add PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            file_bytes = uploaded_file.getvalue()
            file_hash = hashlib.sha256(file_bytes).hexdigest()
            safe_name = Path(uploaded_file.name).name

            already_indexed = any(
                str(doc.get("hash")) == file_hash
                for doc in st.session_state.documents
            )

            if (
                already_indexed
                or file_hash in st.session_state.processed_uploads
            ):
                continue

            save_path = UPLOAD_DIR / (
                f"{file_hash[:12]}_{safe_name}"
            )

            try:
                with st.spinner(f"Processing {safe_name}..."):
                    save_path.write_bytes(file_bytes)

                    ingest_pdf(
                        str(save_path),
                        source_name=safe_name
                    )

                st.session_state.documents.append({
                    "name": safe_name,
                    "hash": file_hash,
                    "path": str(save_path)
                })

                st.session_state.processed_uploads.add(file_hash)
                st.success(f"Added: {safe_name}")

            except Exception as error:
                st.error(
                    f"Could not process {safe_name}: {error}"
                )

    st.divider()

    st.markdown(
        '<div class="ql-section-title">Saved documents</div>',
        unsafe_allow_html=True
    )

    if st.session_state.documents:
        for index, doc in enumerate(
            st.session_state.documents
        ):
            name = html.escape(
                str(doc.get("name", "Untitled PDF"))
            )

            st.markdown(
                f"""
                <div class="ql-document">
                    <div class="ql-document-label">PDF DOCUMENT</div>
                    <div class="ql-document-name">▤ &nbsp; {name}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            if st.button(
                "Remove document",
                key=f"remove_{doc.get('hash', index)}",
                use_container_width=True
            ):
                try:
                    remove_pdf(doc["name"])

                    path = doc.get("path")

                    if path and Path(path).is_file():
                        Path(path).unlink()

                    st.session_state.documents.pop(index)
                    st.session_state.processed_uploads.discard(
                        str(doc.get("hash", ""))
                    )

                    st.session_state.selected_source = None

                    # Clear a topology belonging to the removed PDF.
                    if (
                        st.session_state.topology_source
                        == doc.get("name")
                    ):
                        st.session_state.topology_html = None
                        st.session_state.topology_source = None
                        st.session_state.topology_error = None

                    st.success("Document removed.")
                    st.rerun()

                except Exception as error:
                    st.error(
                        f"Could not remove document: {error}"
                    )

    else:
        st.markdown("""
        <div class="ql-empty">
            <div style="font-size:28px;">▤</div>
            No documents yet.<br>
            Upload a PDF to begin.
        </div>
        """, unsafe_allow_html=True)

    # --------------------------------------------------
    # GENERATE TOPOLOGY
    # --------------------------------------------------

    st.divider()

    st.markdown(
        '<div class="ql-section-title">Mapping topology</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="ql-section-subtitle">'
        'Generate an interactive concept network from one PDF.'
        '</div>',
        unsafe_allow_html=True
    )

    available_documents = [
        doc for doc in st.session_state.documents
        if doc.get("path") and Path(doc["path"]).is_file()
    ]

    if available_documents:

        selected_topology_name = st.selectbox(
            "Choose a PDF",
            options=[
                doc["name"] for doc in available_documents
            ],
            key="topology_pdf_selector"
        )

        if st.button(
            "Generate Topology",
            key="generate_topology_button",
            use_container_width=True
        ):
            selected_doc = next(
                (
                    doc for doc in available_documents
                    if doc["name"] == selected_topology_name
                ),
                None
            )

            st.session_state.topology_html = None
            st.session_state.topology_source = None
            st.session_state.topology_error = None

            if selected_doc:
                try:
                    with st.spinner(
                        "Reading PDF and mapping its concepts..."
                    ):
                        # Extract text from the selected PDF only.
                        with pymupdf.open(
                            selected_doc["path"]
                        ) as pdf:
                            pdf_text = "\n".join(
                                page.get_text()
                                for page in pdf
                            )

                        if not pdf_text.strip():
                            raise ValueError(
                                "No selectable text was found. "
                                "This PDF may be scanned or image-only."
                            )

                        topology_data = extract_topology(pdf_text)

                        topology_html = render_topology(
                            topology_data
                        )

                    st.session_state.topology_html = topology_html
                    st.session_state.topology_source = (
                        selected_doc["name"]
                    )

                except Exception as error:
                    st.session_state.topology_error = str(error)

    else:
        st.info(
            "Upload a PDF first to generate its topology."
        )

    if st.session_state.topology_error:
        st.error("Could not generate topology.")
        with st.expander("Technical details"):
            st.code(st.session_state.topology_error)

    st.divider()

    st.caption("Your personal research space")
    st.caption("Ask questions. Explore ideas. Learn faster.")


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown("""
<div class="ql-hero">
    <div class="ql-eyebrow">✦ &nbsp; YOUR PERSONAL RESEARCH SPACE</div>
    <div class="ql-hero-title">
        Research, with<br>
        <span class="ql-gradient">clarity.</span>
    </div>
    <div class="ql-description">
        Your academic PDFs hold the answers. Quillore helps you
        explore them, understand concepts, and find evidence in
        your own research material.
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown(
    f"""
    <div class="ql-stat">
        <div class="ql-stat-label">Documents in library</div>
        <div class="ql-stat-value">
            {len(st.session_state.documents)}
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# TOPOLOGY DISPLAY
# --------------------------------------------------

if st.session_state.topology_html:
    st.markdown("## Generated Mapping Topology")

    st.markdown(
        f"**Selected PDF:** "
        f"`{st.session_state.topology_source}`"
    )

    st.caption(
        "Hover over a node to inspect its description. "
        "Follow the labelled arrows to explore concept relationships."
    )

    st.components.v1.html(
        st.session_state.topology_html,
        height=600,
        scrolling=True
    )

    if st.button("Close Topology", key="close_topology"):
        st.session_state.topology_html = None
        st.session_state.topology_source = None
        st.session_state.topology_error = None
        st.rerun()


# --------------------------------------------------
# CHAT SECTION
# --------------------------------------------------

st.markdown(
    '<div class="ql-section-title">Explore your documents</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="ql-section-subtitle">'
    'Ask a question and inspect the PDF evidence behind the answer.'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# CHAT HISTORY AND CITATION BUTTONS
# --------------------------------------------------

def render_message(message, index):
    role = message.get("role", "assistant")

    with st.chat_message(role):
        content = message.get("content", "")

        if isinstance(content, dict):
            answer_text = content.get("answer", "")
            citations = content.get("citations", [])
        else:
            answer_text = str(content)
            citations = message.get("citations", [])

        st.markdown(answer_text)

        if role == "assistant" and citations:
            st.markdown("**Sources and supporting evidence**")

            for citation_index, citation in enumerate(citations):
                source = citation.get("source", "Unknown PDF")
                page = citation.get("page", "?")
                passage = citation.get("text", "")
                pdf_path = citation.get("pdf_path")

                st.markdown(
                    f"**{citation_index + 1}.** "
                    f"`{source}` · Page {page}"
                )

                with st.expander("Read supporting passage"):
                    st.write(
                        passage or "No passage text available."
                    )

                if pdf_path and Path(pdf_path).is_file():
                    if st.button(
                        "View source PDF page",
                        key=f"view_{index}_{citation_index}"
                    ):
                        st.session_state.selected_source = {
                            "source": source,
                            "page": page,
                            "text": passage,
                            "pdf_path": pdf_path
                        }
                        st.rerun()
                else:
                    st.caption(
                        "PDF file path unavailable. "
                        "The source text is shown above."
                    )


for message_index, message in enumerate(
    st.session_state.messages
):
    render_message(message, message_index)


# --------------------------------------------------
# QUESTION INPUT AND ANSWER GENERATION
# --------------------------------------------------

question = st.chat_input("Ask something about your PDFs...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your documents..."):
            try:
                result = answer_question(question)

                if not isinstance(result, dict):
                    result = {
                        "answer": str(result),
                        "citations": []
                    }

                answer_text = result.get(
                    "answer",
                    "I couldn't generate an answer."
                )

                citations = result.get("citations", [])

                st.markdown(answer_text)

                if citations:
                    st.markdown("**Sources and supporting evidence**")

                    for citation_index, citation in enumerate(citations):
                        source = citation.get(
                            "source", "Unknown PDF"
                        )
                        page = citation.get("page", "?")
                        passage = citation.get("text", "")
                        pdf_path = citation.get("pdf_path")

                        st.markdown(
                            f"**{citation_index + 1}.** "
                            f"`{source}` · Page {page}"
                        )

                        with st.expander("Read supporting passage"):
                            st.write(
                                passage or "No passage text available."
                            )

                        if (
                            pdf_path
                            and Path(pdf_path).is_file()
                        ):
                            if st.button(
                                "View source PDF page",
                                key=f"new_view_{citation_index}"
                            ):
                                st.session_state.selected_source = {
                                    "source": source,
                                    "page": page,
                                    "text": passage,
                                    "pdf_path": pdf_path
                                }
                                st.rerun()
                        else:
                            st.caption(
                                "PDF path unavailable for this citation."
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer_text,
                    "citations": citations
                })

            except Exception as error:
                error_message = (
                    "I couldn't process that question. "
                    "Check that your PDFs are indexed and "
                    "your local Ollama service is running."
                )

                st.error(error_message)

                with st.expander("Technical details"):
                    st.code(str(error))

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "citations": []
                })


# --------------------------------------------------
# SOURCE PDF VIEWER
# --------------------------------------------------

selected = st.session_state.selected_source

if selected:
    st.divider()

    st.markdown("## Source evidence")

    st.markdown(
        f"**Document:** {selected['source']}  \n"
        f"**Page:** {selected['page']}"
    )

    if st.button("Close source viewer"):
        st.session_state.selected_source = None
        st.rerun()

    pdf_path = selected.get("pdf_path")

    if pdf_path and Path(pdf_path).is_file():
        try:
            pdf_bytes = Path(pdf_path).read_bytes()

            show_highlighted_pdf(
                pdf_bytes=pdf_bytes,
                page_number=selected["page"],
                passage=selected["text"]
            )

        except Exception as error:
            st.error(f"Could not read the source PDF: {error}")
    else:
        st.error(
            "The original PDF file could not be found. "
            "Please upload the document again."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="ql-footer">
    QUILLORE &nbsp;·&nbsp; THINK CLEARLY. LEARN DEEPLY.
</div>
""", unsafe_allow_html=True)