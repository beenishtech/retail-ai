"""Live demo: streamlit run app.py"""
import glob, re
import pandas as pd
import streamlit as st
import llm, rag
from agents import ManagerAgent, EXAMPLES

st.set_page_config(page_title="Retail AI Agents", layout="wide")
st.title("Retail Multi-Agent AI System")

manager = st.cache_resource(ManagerAgent)()
chat, dash = st.tabs(["Ask the agents", "Dashboard"])

with chat:
    pick = st.selectbox("Example questions", [""] + EXAMPLES)
    with st.form("ask"):
        typed = st.text_input("Or type your own")
        go = st.form_submit_button("Ask")
    q = typed or pick
    if go and q:
        with st.spinner("Agents working..."):
            steps = manager.handle(q)
        st.info("Manager delegated to: " + ", ".join(n for n, _ in steps))
        for name, out in steps:
            st.subheader(name)
            if name.startswith("Knowledge"):
                st.markdown(out)
            elif name == "Recommendation":
                table, _, advice = out.partition("\n\n")
                st.text(table)
                st.markdown(advice)
            else:
                st.text(out)
        if llm.last_error:
            st.warning("LLM unavailable, showing basic answer. " + llm.last_error[:300])
    st.caption(f"Embeddings: {rag.index()[2]} in ChromaDB")

with dash:
    cols = st.columns(2)
    for i, path in enumerate(sorted(glob.glob("outputs/charts/*.png"), key=lambda f: int(re.split(r"[\\/]", f)[-1].split("_")[0]))):
        cols[i % 2].image(path)
    st.subheader("Product metrics")
    st.dataframe(pd.read_csv("outputs/product_metrics.csv"))
    st.subheader("Classified reviews")
    st.dataframe(pd.read_csv("outputs/classified_reviews.csv"))