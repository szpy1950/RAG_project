# streamlit interface that talks to the fastapi server

import requests
import streamlit as st


API_URL = "http://localhost:8000/ask"


st.set_page_config(page_title="RAG QA")
st.title("RAG Question Answering")
st.write("Ask a question about the documents indexed in the data folder.")

question = st.text_input("Your question")

if st.button("Ask") and question:
    with st.spinner("thinking..."):
        try:
            response = requests.post(
                API_URL,
                json={"question": question},
                timeout=120,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as e:
            st.error(f"could not reach the api: {e}")
        else:
            st.subheader("Answer")
            st.write(data["answer"])

            st.subheader("Sources")
            for s in data["sources"]:
                st.write(s)
