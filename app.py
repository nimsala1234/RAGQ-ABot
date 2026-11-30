import os
from pathlib import Path
import streamlit as st
from ingest import extract_chunks
from retriever import Retriever
from generator import generate, evidence_only, eligible_hits, CITATION

st.set_page_config(page_title='UniGuide AI', page_icon='📘', layout='centered')
st.title('UniGuide AI')
st.caption('University handbook • Retrieval-Augmented Generation')

@st.cache_resource(show_spinner='Indexing handbook…')
def build_index(pdf: bytes, backend: str):
    return Retriever(extract_chunks(pdf), backend)

with st.sidebar:
    st.header('Configuration')
    uploaded = st.file_uploader('University handbook (PDF)', type=['pdf'])
    backend = st.selectbox('Retrieval backend', ['tfidf', 'dense'], help='Dense requires optional dependencies and model download.')
    k = st.slider('Top-K chunks', 1, 10, 5)
    mode = st.radio('Answer mode', ['LLM (Ollama)', 'Evidence only (no LLM)'])
    model = st.text_input('Ollama model', value=os.getenv('OLLAMA_MODEL', 'llama3.2'))
    threshold = st.slider('Minimum similarity (heuristic)', 0.0, 0.9, 0.10 if backend == 'tfidf' else 0.25, 0.05, key=f'threshold_{backend}')
    st.caption('Page citations refer to physical PDF page numbers, not printed page labels.')

path = Path(__file__).parent / 'data' / 'handbook.pdf'
if uploaded is None and not path.exists():
    st.info('Upload your university handbook using the sidebar, or add data/handbook.pdf.')
    st.stop()
name = uploaded.name if uploaded else path.name
try:
    pdf = uploaded.getvalue() if uploaded else path.read_bytes()
    index = build_index(pdf, backend)
except Exception as exc:
    st.error(f'Could not index the handbook: {exc}')
    st.stop()
st.success(f'{name} indexed: {len(index.chunks)} chunks')
with st.form('question'):
    question = st.text_input('Ask a question about your university handbook')
    submit = st.form_submit_button('Ask', type='primary')
if submit and question.strip():
    with st.spinner('Retrieving relevant evidence…'):
        retrieved = index.search(question, k)
        hits = eligible_hits(retrieved, threshold)
        try:
            if mode.startswith('LLM'):
                answer = generate(question, hits, model, os.getenv('OLLAMA_HOST', 'http://localhost:11434'))
            else:
                answer = evidence_only(question, hits)
        except Exception as exc:
            st.error(f'LLM unavailable: {exc}. Start Ollama and pull the selected model, or choose evidence-only mode.')
            st.stop()
    st.subheader('Answer' if mode.startswith('LLM') else 'Retrieved evidence (not an LLM answer)')
    st.markdown(answer, unsafe_allow_html=False)
    cited = set(CITATION.findall(answer))
    if cited:
        st.subheader('Cited sources')
        for hit in hits:
            c = hit.chunk
            if c.id in cited:
                with st.expander(f'[{c.id}] {name} — PDF page {c.page} (score {hit.score:.3f})'):
                    st.write(c.text)
    st.subheader('Retrieval diagnostics')
    for hit in retrieved:
        st.write(f'{hit.chunk.id} | PDF page {hit.chunk.page} | cosine {hit.score:.3f}')
    if not hits:
        st.caption('No retrieved chunk passed the minimum similarity threshold.')
    st.caption('Verify important academic policies against the official handbook.')
