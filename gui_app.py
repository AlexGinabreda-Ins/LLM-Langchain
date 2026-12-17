import streamlit as st

from app import process_study_turn
from common import MODEL_NAME, TokenTracker, create_model

st.set_page_config(page_title="Study Assistant", page_icon="📚")
st.title("Study Assistant")
st.caption(f"Model: {MODEL_NAME} | Patterns: Routing + Prompt Chaining")

# Initialize session state to preserve chat history and global token usage
if "history" not in st.session_state:
    st.session_state.history = []
    st.session_state.session_tracker = TokenTracker()
    st.session_state.last_turn = TokenTracker()
    st.session_state.model = None

with st.sidebar:
    st.header("Token Usage")
    if st.button("Clear history"):
        st.session_state.history.clear()
        st.rerun()

    st.subheader("Session Total")
    st.write(f"- Input tokens: {st.session_state.session_tracker.input_tokens}")
    st.write(f"- Output tokens: {st.session_state.session_tracker.output_tokens}")
    st.write(f"- Reasoning tokens: {st.session_state.session_tracker.reasoning_tokens}")
    st.write(f"- **Total:** {st.session_state.session_tracker.total_tokens}")
    st.caption(f"Model calls: {st.session_state.session_tracker.calls}")

    st.divider()
    st.caption(f"Last turn: {st.session_state.last_turn}")

# Render previous conversation messages
for message in st.session_state.history:
    role = "user" if message.type == "human" else "assistant"
    with st.chat_message(role):
        st.markdown(message.content)

user_input = st.chat_input("Ask a study question...")
if user_input:
    with st.chat_message("user"):
        st.markdown(user_input)

    turn_tracker = TokenTracker()
    try:
        if st.session_state.model is None:
            st.session_state.model = create_model()

        with st.spinner("Generating explanation and practice exercise..."):
            process_study_turn(
                st.session_state.model,
                user_input,
                st.session_state.history,
                turn_tracker,
            )

        st.session_state.last_turn = turn_tracker
        st.session_state.session_tracker.merge(turn_tracker)
        st.rerun()
    except Exception as e:
        st.session_state.last_turn = turn_tracker
        st.session_state.session_tracker.merge(turn_tracker)
        st.error(f"Error processing query: {e}")
