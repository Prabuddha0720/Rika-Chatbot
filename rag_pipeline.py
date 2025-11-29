from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# 1️⃣ Embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2️⃣ Simple text-generation LLM (GPT-2)
qa_model = pipeline("text-generation", model="gpt2")

# 3️⃣ Build vector store
def build_vector_store(text):
    # Split text into chunks (sentences)
    chunks = text.split(".")
    vectors = model.encode(chunks)
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(np.array(vectors))
    return index, chunks

# 4️⃣ Query function
def get_answer(query, index, chunks):
    query_vec = model.encode([query])
    D, I = index.search(query_vec, 3)  # top 3 similar chunks
    context = " ".join([chunks[i] for i in I[0]])
    prompt = f"Context: {context}\nQuestion: {query}\nAnswer:"
    response = qa_model(prompt, max_length=80)[0]["generated_text"]
    return response
