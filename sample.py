import os
import httpx
from langchain_openai import ChatOpenAI
import streamlit as st
import PyPDF2
import faiss
import docx
import numpy as np
from langchain_openai import OpenAIEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
client = httpx.Client(verify=False)
# llm = ChatOpenAI(
#     base_url="https://genailab.tcs.in",
#     model="azure_ai/genailab-maas-DeepSeek-R1",
#     api_key="sk-dC_aF1TlgZl7WTvucu3cjw",
#     http_client = client
# )
# embeddings= OpenAIEmbeddings(
#     base_url= "https://genailab.tcs.in",
#     model="azure/genailab-maas-text-embedding-3-large",
#     api_key="sk-dC_aF1TlgZl7WTvucu3cjw",
#     http_client=client
# )
def chunk_text(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50,length_function=len)

    chunks = text_splitter.split_text(text)
    return chunks

def rag_invoke(text,input,top_k=3):
    chunks = chunk_text(text)

    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"   
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    relevant_docs = retriever.invoke(input)

    # question_embedding = embeddings.embed_query(input)
    # question_embedding = np.array([question_embedding]).astype("float32")
    # distances, indices = index.search(question_embedding, top_k)
    # relevant_chunks = [chunks[i] for i in indices[0]]
    context = "\n\n".join([doc.page_content for doc in relevant_docs])
    response = llm.invoke([
        SystemMessage(content="Answer based only on the provided context."),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion: {input}")
    ])
    return response.content
st.title("BASS Analyzer \n(Business Analysis Stakeholder Sentiment)")

if "messages" not in st.session_state:
    st.session_state.messages = []


def file_content(uploaded_file,prompt):
    # st.button(uploaded_file.type)
    file_content = None
    if uploaded_file.type == "text/plain":
        file_content = uploaded_file.read().decode("utf-8")
    elif uploaded_file.type == "application/pdf":
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        file_content = "\n".join(page.extract_text() or '' for page in pdf_reader.pages)
    elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        doc = docx.Document(uploaded_file)
        file_content = "\n".join([para.text for para in doc.paragraphs])
    elif uploaded_file.type == "audio/x-m4a":
        file_content = transcribe_audio(uploaded_file)
    else :
        st.button("nothing")
    if file_content:
        res = rag_invoke(file_content,prompt) 
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "assistant", "content": res})
        with st.chat_message("assistant"):
            st.markdown(res)
           

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
prompt = st.chat_input("Ask something...")
uploaded_file = st.file_uploader("Upload a file", type=["txt", "pdf", "docx","m4a"])
if uploaded_file is not None and prompt:
    st.success(f"Uploaded file: {uploaded_file.name}")
    file_content(uploaded_file,prompt)
elif prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    response = llm.invoke(prompt)

    reply = response.content

    st.session_state.messages.append({"role": "assistant", "content": reply})

    with st.chat_message("assistant"):
        st.markdown(reply)

