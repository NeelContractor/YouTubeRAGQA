# YouTube RAG QA

A Retrieval-Augmented Generation (RAG) application that allows users to ask questions about a YouTube video. The app extracts the video transcript, converts it into embeddings, stores them in a vector database, retrieves relevant context, and generates answers using an LLM.

The interface is built with Streamlit, and the RAG pipeline uses LangChain, Ollama, and Chroma.

RAG app (YouTube → transcript → embeddings → vector DB → answer)

```
Flow:

User Query
↓
YouTube Transcript
↓
Text Splitter
↓
Embeddings
↓
Vector Store (Chroma)
↓
Retriever
↓
Prompt + LLM
↓
Answer
```

```
rag_youtube_app/
│
├── backend.py                # Backend Logic
├── frontend.py               # Streamlit UI
│
├── requirements.txt
```

## Installation
Clone the repository
```
git clone repo_url
cd youtube-rag-app
```
Create a virtual environment
```
python -m venv venv
source venv/bin/activate
```
Install dependencies
```
pip install -r requirements.txt
```
## Example Usage
Input
```
YouTube Video ID: dQw4w9WgXcQ
Question: What is the main topic of the video?
```
Output
```
The video discusses...
```