from __future__ import annotations

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="AI Assistant", page_icon="🤖", layout="wide")
st.title("🤖 Production AI Assistant")

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    import uuid
    st.session_state.session_id = str(uuid.uuid4())
if "total_cost" not in st.session_state:
    st.session_state.total_cost = 0.0

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Session Info")
    st.text(f"Session: {st.session_state.session_id[:8]}...")
    st.metric("Total Cost", f"${st.session_state.total_cost:.6f}")
    if st.button("Clear History"):
        st.session_state.messages = []
        st.rerun()

# ── Chat history ──────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📚 {len(msg['sources'])} sources"):
                for i, src in enumerate(msg["sources"]):
                    st.markdown(f"**[{i+1}]** {src.get('content', '')[:300]}...")
                    if src.get("metadata", {}).get("url"):
                        st.markdown(f"🔗 {src['metadata']['url']}")

# ── Input ─────────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = httpx.post(
                    f"{API_URL}/query",
                    json={"query": prompt, "session_id": st.session_state.session_id},
                    timeout=60.0,
                )
                resp.raise_for_status()
                data = resp.json()

                answer = data["answer"]
                sources = data.get("sources", [])
                cached = data.get("cached", False)
                latency = data.get("latency_ms", 0)
                token_usage = data.get("token_usage")

                st.markdown(answer)

                cols = st.columns(3)
                cols[0].caption(f"⚡ {latency:.0f}ms")
                cols[1].caption(f"📦 {'cached' if cached else 'live'}")
                if token_usage:
                    cost = token_usage.get("estimated_cost_usd", 0)
                    st.session_state.total_cost += cost
                    cols[2].caption(f"💰 ${cost:.6f}")

                if sources:
                    with st.expander(f"📚 {len(sources)} sources"):
                        for i, src in enumerate(sources):
                            st.markdown(f"**[{i+1}]** {src.get('content', '')[:300]}...")

                # Feedback
                col1, col2 = st.columns(2)
                query_id = data.get("query_id", "")
                if col1.button("👍", key=f"up_{query_id}"):
                    httpx.post(f"{API_URL}/feedback", json={
                        "query_id": query_id,
                        "session_id": st.session_state.session_id,
                        "feedback_type": "thumbs_up",
                    })
                if col2.button("👎", key=f"dn_{query_id}"):
                    httpx.post(f"{API_URL}/feedback", json={
                        "query_id": query_id,
                        "session_id": st.session_state.session_id,
                        "feedback_type": "thumbs_down",
                    })

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

            except httpx.HTTPError as exc:
                st.error(f"API error: {exc}")
