# app_ui.py

import streamlit as st
import requests
import json
import re

# --- Configuration ---
FASTAPI_URL = "http://localhost:8000/ask"

# --- Page Configuration ---
st.set_page_config(
    page_title="Multimodal RAG Assistant",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# --- Custom CSS ---
st.markdown("""
<style>
    /* App background */
    .stApp {
        background-color: #f0f2f5;
    }

    /* --- CUSTOM TITLE CARD (FIXED) --- */
    .custom-title {
        background-color: #ffffff;
        color: #1a1a1a;
        text-align: center;
        font-size: 2rem;
        font-weight: 600;
        padding: 0.75rem 1rem;
        border-radius: 10px;
        border: 1px solid #e0e0e0;
        margin-bottom: 1.2rem;
    }

    /* Chat message container */
    [data-testid="stChatMessage"] {
        background-color: #ffffff;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 1rem;
        border: 1px solid #e0e0e0;
    }

    /* Force chat text color */
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] .stMarkdown {
        color: #262626 !important;
        font-size: 1rem !important;
        line-height: 1.6;
    }

    /* LaTeX block styling */
    .stKatex {
        background-color: #f9f9f9;
        padding: 1rem;
        border-radius: 5px;
        border: 1px solid #ddd;
        overflow-x: auto;
    }
</style>
""", unsafe_allow_html=True)

# --- Custom Title (DO NOT USE st.title) ---
st.markdown(
    '<div class="custom-title">🤖 Multimodal RAG Assistant</div>',
    unsafe_allow_html=True
)

# --- Helper: LaTeX formatting ---
def _format_latex_for_streamlit(text_response: str) -> str:
    latex_pattern = re.compile(r'\[(.*\\.*)\]', re.DOTALL)

    def replace(match):
        return f"\n$$\n{match.group(1).strip()}\n$$\n"

    return latex_pattern.sub(replace, text_response)

# --- Chat State ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"], unsafe_allow_html=True)

# --- Chat Input ---
if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("▌")

        try:
            response = requests.post(
                FASTAPI_URL,
                json={"question": prompt},
                timeout=60
            )

            if response.status_code == 200:
                formatted = _format_latex_for_streamlit(response.json())
                placeholder.markdown(formatted, unsafe_allow_html=True)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": formatted
                })
            else:
                err = f"**Backend Error:** `{response.status_code}`"
                placeholder.error(err)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": err
                })

        except requests.exceptions.ConnectionError:
            err = f"**Connection Error:** Cannot reach `{FASTAPI_URL}`"
            placeholder.error(err)
            st.session_state.messages.append({
                "role": "assistant",
                "content": err
            })

        except Exception as e:
            err = f"**Unexpected Error:** {e}"
            placeholder.error(err)
            st.session_state.messages.append({
                "role": "assistant",
                "content": err
            })
