"""
app/streamlit_app.py -- Streamlit UI for the model service.

A small front end over the FastAPI service: type a sentence, get the
sentiment prediction; run a document search against the MCP tool endpoint.
Streamlit turns a Python script into an interactive web app without any
frontend code, which makes it a fast way to demo an ML service.

Run:  streamlit run app/streamlit_app.py     (service must be running)
"""

import os

import requests
import streamlit as st

API_BASE = os.environ.get("API_BASE", "http://localhost:8000")

st.set_page_config(page_title="Portfolio Model Service", layout="centered")
st.title("Portfolio Model Service")
st.caption("FastAPI + MCP tools demo")

st.header("Sentiment prediction")
text = st.text_input("Sentence", "The new deployment is fast and great")
if st.button("Predict"):
    try:
        resp = requests.post(f"{API_BASE}/predict", json={"text": text}, timeout=5)
        result = resp.json()
        st.success(f"Label: **{result['label']}** "
                   f"(positive hits: {result['positive_hits']}, "
                   f"negative hits: {result['negative_hits']})")
    except requests.RequestException as exc:
        st.error(f"Service unreachable: {exc}")

st.header("Document search (MCP tool)")
query = st.text_input("Query", "How does LoRA work?")
if st.button("Search"):
    try:
        resp = requests.post(f"{API_BASE}/tools/search",
                             json={"query": query, "top_k": 2}, timeout=5)
        for hit in resp.json()["results"]:
            st.subheader(hit["title"])
            st.write(hit["text"])
    except requests.RequestException as exc:
        st.error(f"Service unreachable: {exc}")
