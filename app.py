"""
app.py — Streamlit UI with 3 pages: Builder, Live Stream, Version History.
Run: streamlit run app.py
"""

import uuid
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage
from src.graph import build_graph

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Dev Buddy", page_icon="🤖", layout="wide")

# ── Session state init ────────────────────────────────────────────────────────
# Concept 21: Build graph once and store in session — avoids rebuilding on rerun
if "app" not in st.session_state:
    st.session_state.app = build_graph()
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "config" not in st.session_state:
    st.session_state.config = {"configurable": {"thread_id": st.session_state.thread_id}}

app = st.session_state.app
config = st.session_state.config

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🤖 Dev Buddy")
    st.caption("AI Coding Assistant")
    st.divider()
    st.caption(f"Thread: {st.session_state.thread_id[:8]}...")

    if st.button("🔄 New Session"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.config = {"configurable": {"thread_id": st.session_state.thread_id}}
        st.rerun()

# ── Page navigation ───────────────────────────────────────────────────────────
page = st.radio("", ["🔨 Builder", "📡 Live Stream", "🕒 Version History"],
                horizontal=True, label_visibility="collapsed")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: BUILDER
# Handles the full human-in-the-loop flow: prompt → plan → spec → code → save
# ══════════════════════════════════════════════════════════════════════════════

if page == "🔨 Builder":
    st.header("Project Builder")

    # Check where the graph is currently paused
    try:
        current_state = app.get_state(config)
        paused_at = current_state.next
    except:
        paused_at = []

    # ── STEP 1: Initial prompt (graph not started yet) ────────────────────────
    if not paused_at:
        with st.form("prompt_form"):
            prompt = st.text_area(
                "Describe the project to build:",
                height=100,
                placeholder='e.g. "build a todo app in FastAPI with SQLite"'
            )
            submitted = st.form_submit_button("🚀 Generate", type="primary")

        if submitted and prompt:
            with st.spinner("🧠 Planner is thinking..."):
                app.invoke({
                    "messages": [HumanMessage(content=prompt)],
                    "user_prompt": prompt,
                    "iteration": 0,
                    "file_plan": [],
                    "file_specs": [],
                    "critique": "",
                    "human_feedback": None,
                    "generated_files": {},
                    "task_type": "build",
                }, config)
            st.rerun()

    # ── STEP 2: Review file plan (paused before architect_node) ───────────────
    if "architect_node" in (paused_at or []):
        st.subheader("📋 Review the File Plan")
        st.caption("Planner decided which files to create. Approve or give feedback.")

        plan = current_state.values.get("file_plan", [])
        for f in plan:
            st.markdown(f"**{f.get('filename')}** — {f.get('purpose')}")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Approve Plan", type="primary"):
                app.invoke(None, config)
                st.rerun()
        with col2:
            feedback = st.text_input("Or give feedback to revise:")
            if st.button("🔁 Revise Plan") and feedback:
                # Concept 24: State Editing — inject feedback before resuming
                app.update_state(config, {"human_feedback": feedback, "file_plan": []})
                app.invoke(None, config)
                st.rerun()

    # ── STEP 3: Review spec (paused before coder_node) ────────────────────────
    if "coder_node" in (paused_at or []):
        st.subheader("📐 Review the Architecture Spec")

        specs = current_state.values.get("file_specs", [])
        critique = current_state.values.get("critique", "")
        iteration = current_state.values.get("iteration", 0)
        st.caption(f"Critic result after {iteration} loop(s): `{critique}`")

        with st.expander("View full spec", expanded=False):
            for s in specs:
                st.markdown(f"**{s.get('filename')}**")
                st.text(s.get("spec_text", ""))

        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Approve & Generate Code", type="primary"):
                app.invoke(None, config)
                st.rerun()
        with col2:
            feedback = st.text_input("Or give architecture feedback:")
            if st.button("🔁 Revise Spec") and feedback:
                app.update_state(config, {"human_feedback": feedback, "iteration": 0})
                app.invoke(None, config)
                st.rerun()

    # ── STEP 4: Final code review (paused before save_node) ───────────────────
    if "save_node" in (paused_at or []):
        st.subheader("💾 Final Code Review")
        st.caption("Review all generated files. Approve to save or request changes.")

        files = current_state.values.get("generated_files", {})
        if files:
            tabs = st.tabs(list(files.keys()))
            for tab, (fname, fcode) in zip(tabs, files.items()):
                with tab:
                    lang = "python" if fname.endswith(".py") else "text"
                    st.code(fcode, language=lang)

        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Save Files to Disk", type="primary"):
                app.invoke(None, config)
                st.success("✅ Files saved to /generated folder!")
                st.rerun()
        with col2:
            revision = st.text_input("Or request changes:")
            if st.button("🔁 Revise Code") and revision:
                app.update_state(config, {"human_feedback": revision, "iteration": 0})
                app.invoke(None, config)
                st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: LIVE STREAM
# Streams node updates in real time — watch agents think token by token
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📡 Live Stream":
    st.header("Live Code Generation")
    st.caption("Watch each agent emit updates in real time.")

    prompt = st.text_area("Project prompt:", height=80)

    if st.button("▶️ Stream Generate", type="primary"):
        placeholders = {}

        # Concept 19: Streaming Values — app.stream() yields one chunk per node
        for chunk in app.stream({
            "messages": [HumanMessage(content=prompt)],
            "user_prompt": prompt,
            "iteration": 0,
            "file_plan": [],
            "file_specs": [],
            "critique": "",
            "human_feedback": None,
            "generated_files": {},
            "task_type": "build",
        }, config):
            for node_name, update in chunk.items():
                msgs = update.get("messages", [])
                for msg in msgs:
                    if node_name not in placeholders:
                        st.markdown(f"**{node_name}**")
                        placeholders[node_name] = st.empty()
                    placeholders[node_name].markdown(msg.content)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: VERSION HISTORY
# Lists all checkpoints — rewind to any past state with one click
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🕒 Version History":
    st.header("Version History")
    st.caption("Every agent step is checkpointed. Rewind to any point.")

    try:
        # Concept 25: Time Travel — get_state_history lists all snapshots
        history = list(app.get_state_history(config))
    except:
        history = []

    if not history:
        st.info("No history yet. Run a build first.")
    else:
        for i, snap in enumerate(history):
            col1, col2, col3 = st.columns([1, 4, 1])
            with col1:
                st.caption(f"v{len(history) - i}")
            with col2:
                next_nodes = snap.next or ["END"]
                st.markdown(f"Next: **{', '.join(next_nodes)}**")
            with col3:
                # Concept 25: Rewind — invoke from a past config to branch timeline
                if st.button("⏪ Rewind", key=f"rewind-{i}"):
                    past_config = snap.config
                    app.invoke(None, past_config)
                    st.session_state.config = past_config
                    st.success(f"Rewound to v{len(history) - i}")
                    st.rerun()