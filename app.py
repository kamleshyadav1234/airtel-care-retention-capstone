import json
import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import SYSTEM_PROMPT, answer_question, build_chunks


@st.cache_resource
def load_rag_resources():
    with open("outputs/rag_choice.json", "r", encoding="utf-8") as f:
        choice = json.load(f)
    kb_df = pd.read_csv("data/kb_articles.csv")
    chunks = build_chunks(kb_df, strategy=choice["strategy"])
    return choice, chunks


def main():
    st.title("Airtel Care Assistant Console")

    if "history" not in st.session_state:
        st.session_state.history = []

    choice, chunks = load_rag_resources()

    question = st.text_input("Ask the care desk", key="question")
    if st.button("Ask", key="ask"):
        decision = guard(question)
        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)
        else:
            ans = answer_question(
                question,
                chunks,
                k=choice["k"],
                threshold=choice["threshold"],
                system_prompt=SYSTEM_PROMPT,
            )
            outcome = ans
            if ans in (FALLBACK, REFUSAL):
                st.error(ans)
            else:
                st.success(ans)

        st.session_state.history.append({"question": question, "outcome": outcome})

    st.sidebar.markdown("### Session History")
    for item in st.session_state.history:
        st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
        st.sidebar.divider()


if __name__ == "__main__":
    main()
