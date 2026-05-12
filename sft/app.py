import streamlit as st
from openai import OpenAI
import asyncio

# ── Page config ──
st.set_page_config(page_title="LLM Chat", page_icon="💬", layout="wide")

# ── Custom CSS ──
st.markdown(
    """
<style>
    .stApp { max-width: 900px; margin: 0 auto; }
    .chat-message { padding: 12px 16px; border-radius: 12px; margin-bottom: 8px; line-height: 1.6; }
    .user-msg { background: #2b6cb0; color: #fff; margin-left: 20%; }
    .assistant-msg { background: #2d3748; color: #e2e8f0; margin-right: 20%; }
    .chat-header { font-size: 1.1rem; font-weight: 600; color: #a0aec0; margin-bottom: 4px; }
    textarea[data-testid="stChatMessageTextArea"] { border: none; }
    .stChatInputContainer { border-top: 1px solid #4a5568; padding-top: 12px; }
    [data-testid="stSidebar"] { border-right: 1px solid #4a5568; }
    .stTextInput input { background: #2d3748; color: #e2e8f0; border: 1px solid #4a5568; border-radius: 6px; }
    .stButton > button { background: #2b6cb0; color: white; border: none; border-radius: 6px; width: 100%; }
    .stButton > button:hover { background: #3182ce; }
</style>
""",
    unsafe_allow_html=True,
)

# ── State initialization ──
if "messages" not in st.session_state:
    st.session_state.messages = []
if "client" not in st.session_state:
    st.session_state.client = None
if "model" not in st.session_state:
    st.session_state.model = ""


def init_session(api_key: str, base_url: str, model: str):
    """Initialize OpenAI client and reset chat history."""
    st.session_state.client = OpenAI(api_key=api_key, base_url=base_url)
    st.session_state.model = model
    st.session_state.messages = []


# ── Sidebar ──
with st.sidebar:
    st.title("⚙️ Settings")
    api_key = st.text_input("API Key", type="password", value=st.session_state.get("_api_key", ""))
    base_url = st.text_input("Base URL", value=st.session_state.get("_base_url", "https://api.openai.com/v1"))
    model = st.text_input("Model", value=st.session_state.get("_model", "gpt-4o"))

    if st.button("🆕 新建会话", type="primary"):
        if api_key and base_url and model:
            # persist raw values so sidebar inputs survive rerun
            st.session_state["_api_key"] = api_key
            st.session_state["_base_url"] = base_url
            st.session_state["_model"] = model
            init_session(api_key, base_url, model)
            st.success("会话已创建")
        else:
            st.error("请填写所有配置")

    if st.session_state.client:
        st.success(f"模型: {st.session_state.model}")


# ── Main chat area ──
if st.session_state.client:
    # Display header
    st.markdown(f'<div class="chat-header">模型: {st.session_state.model}</div>', unsafe_allow_html=True)

    # Render message history
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="chat-message user-msg"><strong>You:</strong><br>{msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="chat-message assistant-msg"><strong>AI:</strong><br>{msg["content"]}</div>',
                unsafe_allow_html=True,
            )

    # Chat input
    if prompt := st.chat_input("输入消息..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.rerun()

    # Streaming response
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        with st.spinner("Thinking..."):
            try:
                response = st.session_state.client.chat.completions.create(
                    model=st.session_state.model,
                    messages=st.session_state.messages,
                    stream=True,
                    max_tokens=4096,
                    stop=["<｜end▁of▁sentence｜>"],
                )

                full_response = ""
                # placeholder for streaming text
                message_placeholder = st.empty()

                for chunk in response:
                    if chunk.choices[0].delta.content is not None:
                        full_response += chunk.choices[0].delta.content
                        message_placeholder.markdown(
                            f'<div class="chat-message assistant-msg"><strong>AI:</strong><br>{full_response}</div>',
                            unsafe_allow_html=True,
                        )

                st.session_state.messages.append({"role": "assistant", "content": full_response})
                st.rerun()
            except Exception as e:
                st.error(f"请求失败: {e}")
else:
    st.info("👈 请在侧边栏填写 API 配置，然后点击「新建会话」")
