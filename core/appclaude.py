"""Streamlit Chatbot for Financial Stocks Forecasting App"""

import finclaude as fin

import re
import uuid
import streamlit as st


st.set_page_config(
    page_title="CU Financial Stocks AI Agent",
    layout="centered",
)

st.title("CU Financial Stocks AI Agent")
st.caption("Disclaimer: This is a personal project and should not be taken as financial advice.\n (Only covers the previous month)")

# Ticker symbols such as NVDA, BRK-B, VOD.L, ^GSPC
TICKER_PATTERN = re.compile(r"^[A-Z0-9^][A-Z0-9.\-=^]{0,11}$")


def to_markdown(text: str) -> str:
    """Escape '$' so Streamlit doesn't render dollar amounts as LaTeX maths."""
    return re.sub(r"(?<!\\)\$", r"\\$", text)


def new_session() -> None:
    st.session_state.messages = []
    st.session_state.runtime_session_id = str(uuid.uuid4())
    # One team per browser session (not st.cache_resource, which is shared by all visitors)
    st.session_state.team = fin.build_team()


# Session state
if "team" not in st.session_state:
    try:
        new_session()
    except Exception as e:
        st.error(f"Could not start the AI agent: {e}")
        st.stop()

# Sidebar configuration
with st.sidebar:
    st.header("Configuration")

    if st.button("New conversation", use_container_width=True):
        new_session()
        st.rerun()

    st.caption("Enter the ticker symbol for the stock you want to analyze (e.g. NVDA for NVIDIA).")

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(to_markdown(message["content"]))

# Customer input
prompt = st.chat_input("Enter a ticker symbol, e.g. NVDA")

if prompt:
    # Display and save the customer's message
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(to_markdown(prompt))

    # Invoke the agent team and display its streamed response
    with st.chat_message("assistant"):
        ticker = prompt.strip().upper()

        if not TICKER_PATTERN.match(ticker):
            answer = (
                "Please enter a single ticker symbol only, e.g. **NVDA** (NVIDIA), "
                "**AAPL** (Apple) or **MSFT** (Microsoft)."
            )
            st.markdown(answer)
        else:
            output = st.empty()
            output.markdown("\U0001F4AD" + " Thinking... (a full analysis can take a minute or two)")
            answer = ""

            try:
                for piece in fin.stream_analysis(
                    st.session_state.team, ticker,
                    session_id=st.session_state.runtime_session_id,
                ):
                    answer += piece
                    output.markdown(to_markdown(answer) + " ▌")
                if not answer.strip():
                    answer = "Sorry, no analysis was returned. Please try again."
                output.markdown(to_markdown(answer))
            except Exception as e:
                answer = f"Sorry, the analysis failed: {e}"
                output.error(answer)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
