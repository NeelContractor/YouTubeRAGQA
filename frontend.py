import streamlit as st
from backend import answer_question

st.title("YouTube RAG QA")

video_id = st.text_input("Enter YouTube Video ID")
question = st.text_input("Ask a question")

if st.button("Ask"):
    if not video_id.strip() or not question.strip():
        st.warning("Please enter both a video ID and a question.")
    else:
        with st.spinner("Fetching transcript and generating answer…"):
            try:
                response = answer_question(video_id.strip(), question.strip())
                st.write(response)
            except Exception as e:
                st.error(f"Error: {e}")