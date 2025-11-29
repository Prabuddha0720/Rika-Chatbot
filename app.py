import streamlit as st
st.set_page_config(page_title="Rika", page_icon="✨")
from ingestion import load_pdf
from rag_pipeline import build_vector_store, get_answer

st.title("Rika – Your Personal AI Assistant")
st.write("Hello Sonu, I’m Rika—your personal AI assistant, always here to help you.")

pdf_text = load_pdf("data/syllabus.pdf")
index, chunks = build_vector_store(pdf_text)

query = st.text_input("Ask Me Everything:")
if query:
    answer = get_answer(query, index, chunks)
    st.write("### Answer:")
    st.write(answer)


