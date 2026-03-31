from youtube_transcript_api import YouTubeTranscriptApi
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

llm = ChatOllama(model="qwen3:0.6b")

def load_transacript(video_id):
    transacript = YouTubeTranscriptApi().fetch(video_id)
    text = " ".join([t.text for t in transacript])
    return text

def create_vector_store(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    docs = splitter.create_documents([text])
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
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
    transcript = load_transacript(video_id)
    vector_store = create_vector_store(transcript)
    context = get_relevant_chunks(vector_store, question)
    answer = generate_answer(context, question)
    return answer