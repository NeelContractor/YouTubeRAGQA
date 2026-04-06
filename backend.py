import os
import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

try:
    for key, value in st.secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)
except Exception:
    pass

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.3,
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def load_transcript(video_id):
    transcript = YouTubeTranscriptApi().fetch(video_id)
    text = " ".join([t.text for t in transcript])
    return text


def create_vector_store(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
    )
    docs = splitter.create_documents([text])
    db = Chroma.from_documents(docs, embeddings)
    return db


def get_relevant_chunks(vector_store, query):
    docs = vector_store.similarity_search(query, k=4)
    return " ".join([d.page_content for d in docs])


def generate_answer(context, question):
    prompt = f"""
You are a helpful assistant.
Answer ONLY from the provided transcript context.
If the context is insufficient, just say you don't know.

Context:
{context}

Question:
{question}
"""
    return llm.invoke(prompt).content


def answer_question(video_id, question):
    transcript = load_transcript(video_id)
    vector_store = create_vector_store(transcript)
    context = get_relevant_chunks(vector_store, question)
    answer = generate_answer(context, question)
    return answer