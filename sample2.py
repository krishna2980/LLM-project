import streamlit as st
import pandas as pd
import os
import httpx
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.messages import SystemMessage, HumanMessage

st.set_page_config(
    page_title="Customer Feedback AI Insights",
    page_icon="📊",
    layout="wide"
)

# Sidebar Navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    ["Welcome", "Feedback Analyzer", "Insights Dashboard"]
)

# Product Categories
product_categories = [
    "Shampoo",
    "Soap",
    "Toothpaste",
    "Face Wash",
    "Body Lotion",
    "Other"
]

# -------------------------
# Welcome Page
# -------------------------

if page == "Welcome":

    st.title("📊 Customer Feedback AI Insights")
    st.subheader("AI-powered analysis for CPG customer feedback")

    st.markdown("""
    Welcome to the **Customer Feedback AI Insights Platform**.

    This tool helps product and marketing teams analyze large volumes of
    customer feedback from multiple sources including:

    - Social media
    - Customer surveys
    - Product reviews
    - Support tickets

    The AI system automatically extracts:

    - Key complaint categories
    - Sentiment trends
    - Product improvement insights
    """)

    st.info("Use the sidebar to navigate to the Feedback Analyzer.")

    st.image("https://images.unsplash.com/photo-1551288049-bebda4e38f71")

# -------------------------
# Feedback Analyzer
# -------------------------

elif page == "Feedback Analyzer":

    st.title("🧠 Feedback Analyzer")

    col1, col2 = st.columns(2)

    with col1:
        category = st.selectbox(
            "Select Product Category",
            product_categories
        )

    with col2:
        uploaded_file = st.file_uploader(
            "Upload Feedback File",
            type=["txt"]
        )

    st.divider()

    if uploaded_file:
        st.success("File uploaded successfully")

        # Read feedback data (TXT only)
        feedback_text = uploaded_file.read().decode("utf-8")
        feedback_list = [line.strip() for line in feedback_text.splitlines() if line.strip()]
        df = pd.DataFrame({"feedback": feedback_list})

        # Store feedback in session_state
        st.session_state['feedback_list'] = feedback_list
        st.session_state['feedback_df'] = df

        st.subheader("Preview of Feedback Data")
        st.dataframe(df.head())

    # Show preview if feedback was previously uploaded
    elif 'feedback_df' in st.session_state:
        st.subheader("Preview of Feedback Data")
        st.dataframe(st.session_state['feedback_df'].head())

    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    client = httpx.Client(verify=False)
    # llm = ChatOpenAI(
    #     base_url="https://genailab.tcs.in",
    #     model="azure_ai/genailab-maas-DeepSeek-R1",
    #     api_key="sk-dC_aF1TlgZl7WTvucu3cjw",
    #     http_client=client
    # )
    # embeddings = OpenAIEmbeddings(
    #     base_url="https://genailab.tcs.in",
    #     model="azure/genailab-maas-text-embedding-3-large",
    #     api_key="sk-dC_aF1TlgZl7WTvucu3cjw",
    #     http_client=client
    # )
    def chunk_text(text):
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50, length_function=len)
        return text_splitter.split_text(text)
    def rag_invoke(text, input, top_k=3):
        chunks = chunk_text(text)
        vectorstore = Chroma.from_texts(
            texts=chunks,
            embedding=embeddings,
            persist_directory="./chroma_db"
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
        relevant_docs = retriever.invoke(input)
        context = "\n\n".join([doc.page_content for doc in relevant_docs])
        response = llm.invoke([
            SystemMessage(content="Answer based only on the provided context."),
            HumanMessage(content=f"Context:\n{context}\n\nQuestion: {input}")
        ])
        return response.content

    if st.button("Run AI Analysis"):
        if 'feedback_list' in st.session_state:
            st.info("Analyzing feedback using AI...")

            feedback_text = "\n".join(st.session_state['feedback_list'])
            ai_prompt = "Summarize customer sentiment, key complaint categories, and actionable insights."
            ai_insights = rag_invoke(feedback_text, ai_prompt)

            # Store results in session_state for dashboard
            st.session_state['ai_insights'] = ai_insights
            st.session_state['total_feedback'] = len(st.session_state['feedback_list'])

            # Automatically switch to Insights Dashboard
            st.session_state['page'] = 'Insights Dashboard'

# -------------------------
# Insights Dashboard
# -------------------------

elif page == "Insights Dashboard":

    st.title("📈 Customer Insights Dashboard")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Feedback", st.session_state.get('total_feedback', 0))

    with col2:
        st.metric("Positive Sentiment", st.session_state.get('positive_sentiment', 0))

    with col3:
        st.metric("Negative Sentiment", st.session_state.get('negative_sentiment', 0))

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Sentiment Distribution")
        st.bar_chart({
            "Positive": [st.session_state.get('positive_sentiment', 0)],
            "Neutral": [st.session_state.get('neutral_sentiment', 0)],
            "Negative": [st.session_state.get('negative_sentiment', 0)]
        })

    with col2:
        st.subheader("Top Complaint Categories")
        st.bar_chart(st.session_state.get('complaint_counts', {}))

    st.divider()

    st.subheader("AI Generated Insights")

    st.success(st.session_state.get('ai_insights', "Upload and analyze feedback to see insights."))

page = st.session_state.get('page', page)
