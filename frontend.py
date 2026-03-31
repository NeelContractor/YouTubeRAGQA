import streamlit as st
from backend import answer_question

st.title("YouTube RAG QA")

video_id = st.text_input("Enter YouTube Video ID")
question = st.text_input("Ask a question")

if st.button("Ask"):
    response = answer_question(video_id, question)
    st.write(response)