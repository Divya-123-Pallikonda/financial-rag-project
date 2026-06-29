import streamlit as st
from rag import ask_question

st.set_page_config(page_title="Financial Intelligence Assistant")

st.title("💰 Enterprise Financial Intelligence Assistant")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input (ChatGPT style)
user_question = st.chat_input("Ask a financial question...")

if user_question:
    # Show user message
    st.chat_message("user").markdown(user_question)

    # Get AI response
    with st.spinner("Generating answer..."):
        answer = ask_question(user_question)

    # Show assistant message
    st.chat_message("assistant").markdown(answer)

    # Save to history
    st.session_state.messages.append({"role": "user", "content": user_question})
    st.session_state.messages.append({"role": "assistant", "content": answer})